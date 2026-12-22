"""Capture a pre-actor full native state and check two short factual restarts."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from pathlib import Path
import sys
import copy
import random
import time
import traceback
import shutil
import json
import argparse
import ast
import inspect
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'third_party/VMAS')]
from research.causal_model_mission_v1.run import history, source_gate
from research.mission_external_reference_v1 import run_job as external
from research.mppi_execution_reference_v1.adapter import MppiProposal
from research.gradient_mpc_reference_v1.controller import Controller
from research.mppi_transfer_reference_v1.common import selected_config
from research.causal_model_adapter_v1.adapter import ControllerProxy, EPISODES
from research.decision_regression_gate_v1.warm import snapshot, restored
from research.mppi_execution_reference_v1.finite_horizon import cap_branch


class RestartComplete(BaseException):
    pass


def load(path):
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state().clone(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['cpu']); torch.cuda.set_rng_state_all(state['cuda'])


def physical_state(env):
    sc, ch = env.scenario, env.scenario.heterogeneous_channel
    result = dict(positions=torch.stack([a.state.pos for a in env.agents], 1).numpy().copy(),
                  velocities=torch.stack([a.state.vel for a in env.agents], 1).numpy().copy(),
                  stage=sc.stage.numpy().copy(), completed=sc.episode_completed.numpy().copy(),
                  delivered=ch.previous_delivered.numpy().copy(), step=np.array(ch.step_index))
    for i, value in enumerate(ch.command_history):
        result[f'queue_{i}'] = value.numpy().copy()
    return result


def clone_root(env, wrapper, policy_wrapper):
    channel = env.scenario.heterogeneous_channel
    assert wrapper.delegate is env.scenario.joint_adapter
    chain, node = [], channel.apply
    while node is not wrapper:
        if not hasattr(node, 'original') or len(chain) >= 4:
            raise ValueError('Unrecognized root execution-wrapper chain')
        chain.append(node)
        node = node.original
    # Root snapshots must bypass the diagnostic-fork __deepcopy__ of BOTH
    # the outer adapter and MPC; preserve their state and rebind graph edges.
    owned = type(wrapper).__new__(type(wrapper))
    memo = {id(wrapper): owned}
    for adapter in chain:
        memo[id(adapter)] = type(adapter).__new__(type(adapter))
    env_wrappers = []
    for root in [env]+[getattr(adapter, 'env', env) for adapter in chain]:
        while '_base_env' in vars(root):
            if not any(root is seen for seen in env_wrappers):
                env_wrappers.append(root)
            root = vars(root)['_base_env']
    for container in env_wrappers:
        memo[id(container)] = type(container).__new__(type(container))
    raw = env
    while '_base_env' in vars(raw):
        raw = vars(raw)['_base_env']
    raw_child = copy.deepcopy(raw, memo)
    for container in reversed(env_wrappers):
        memo[id(container)].__dict__.update({k: copy.deepcopy(v, memo) for k, v in vars(container).items()})
    child = memo.get(id(env), raw_child)
    sc = child.scenario
    assert sc.world is child.world
    for adapter in reversed(chain):
        memo[id(adapter)].__dict__.update({k: copy.deepcopy(v, memo) for k, v in adapter.__dict__.items()})
    owned.__dict__.update(MppiProposal(sc, sc.joint_adapter, False, child.world).__dict__)
    owned.enabled = True
    for key in ('healthy_possible', 'previous_velocity', 'previous_sent', 'previous_free', 'sent', 'calls', 'records'):
        setattr(owned, key, copy.deepcopy(getattr(wrapper, key)))
    owned.controller = ControllerProxy(owned, restored(snapshot(wrapper.controller.delegate)), list(wrapper.controller.episodes))
    owned.controller.engine = copy.deepcopy(wrapper.controller.engine)
    node = sc.heterogeneous_channel.apply
    for adapter in chain:
        assert node is memo[id(adapter)] and node is not adapter
        if hasattr(node, 'env'):
            bound = node.env
            while '_base_env' in vars(bound):
                bound = vars(bound)['_base_env']
            assert bound is raw_child
        node = node.original
    assert node is owned
    policy_copy = copy.deepcopy(policy_wrapper, memo)
    assert owned.controller.owner is owned and owned.scenario is sc
    assert owned.delegate is sc.joint_adapter
    for a, b in zip(env.agents, child.agents):
        for key in ('pos', 'vel'):
            x, y = getattr(a.state, key), getattr(b.state, key)
            assert torch.equal(x, y) and x.data_ptr() != y.data_ptr()
    for key in ('previous_delivered', 'gains', 'delays', 'force_noise', 'hold_table'):
        x, y = getattr(channel, key), getattr(sc.heterogeneous_channel, key)
        assert torch.equal(x, y) and x.data_ptr() != y.data_ptr(), key
    for a, b in zip(channel.command_history, sc.heterogeneous_channel.command_history):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()
    assert owned.controller.delegate.optimizer.U.data_ptr() != wrapper.controller.delegate.optimizer.U.data_ptr()
    assert torch.equal(owned.controller.delegate.rng, wrapper.controller.delegate.rng)
    assert owned.controller.engine.evidence.valid.data_ptr() != wrapper.controller.engine.evidence.valid.data_ptr()
    assert torch.equal(owned.controller.engine.evidence.valid, wrapper.controller.engine.evidence.valid)
    return child, owned, policy_copy, memo


def continuation_code(function, start, stop):
    tree = ast.parse(inspect.getsource(function))
    loops = [node for node in ast.walk(tree) if isinstance(node, ast.For)
             and isinstance(node.target, ast.Name) and node.target.id == 'step']
    assert len(loops) == 1
    body = loops[0].body
    actor_indices = [i for i, node in enumerate(body) if isinstance(node, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'actor' for t in node.targets)]
    assert len(actor_indices) == 1
    branch = ast.If(test=ast.Compare(left=ast.Name(id='step', ctx=ast.Load()),
                                   ops=[ast.Eq()], comparators=[ast.Constant(start)]),
                    body=copy.deepcopy(body[actor_indices[0]:]), orelse=copy.deepcopy(body))
    callback = ast.Expr(value=ast.Call(func=ast.Name(id='_snapshot_callback', ctx=ast.Load()),
        args=[ast.Name(id='env', ctx=ast.Load()), ast.Name(id='actor', ctx=ast.Load()),
              ast.Name(id='step', ctx=ast.Load())], keywords=[]))
    loop = ast.For(target=ast.Name(id='step', ctx=ast.Store()),
                   iter=ast.Call(func=ast.Name(id='range', ctx=ast.Load()),
                                 args=[ast.Constant(start), ast.Constant(stop)], keywords=[]),
                   body=[branch, callback], orelse=[])
    module = ast.fix_missing_locations(ast.Module(body=[loop], type_ignores=[]))
    return compile(module, inspect.getsourcefile(function)+':factual_restart', 'exec'), ast.unparse(module)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', type=int, default=3)
    args = parser.parse_args()
    out = HERE/f'run_attempt{args.attempt}'
    out.mkdir(exist_ok=False)
    history(); approved, _ = source_gate()
    assert torch.cuda.is_available(); torch.set_num_threads(1)
    (out/'preflight').mkdir()
    shutil.copy2(approved, out/'preflight/results.json')
    shutil.copy2(HERE/'PROTOCOL.md', out/'PROTOCOL.md')
    frozen = ROOT/'research/causal_model_mission_v1/runs/repair6'
    recorded = load(frozen/'runs/mppi/mpc_records_0.npz')
    refinement = load(frozen/'refinement.npz')
    task_path = next((frozen/'runs/mppi/native_run/strongest_arm').glob('task_preserving*.npz'))
    task = load(task_path)
    velocities = load(frozen/'runs/mppi/native_run/native_velocity.npz')['after']
    parent = external.parent
    pilot = parent.base.run_pilot
    original_scenario, original_maker = parent.BufferedScenario, pilot.pilot.vmas.make_env
    old_branch = pilot.instance.branch_rollout_by_code
    wrappers, environments, branch_records = [], [], []
    result = dict(passed=False, failures=[], prefix_frames=0, restarted_branches=[],
                  original_theory=False, independent_confirmation=False,
                  new_complete_mission_jobs=0, valid_Q80_forecast=False,
                  trusted_true_future_tables_in_test_only=True)
    started = time.perf_counter()

    class Scenario(original_scenario):
        def make_world(self, *args, **kwargs):
            world = super().make_world(*args, **kwargs)
            wrapper = MppiProposal(self, self.joint_adapter, False, world)
            wrapper.enabled = True
            wrapper.controller = ControllerProxy(wrapper, Controller(48, selected_config(), known_healthy=False), EPISODES)
            self.heterogeneous_channel.apply = wrapper
            wrappers.append(wrapper)
            return world

    def maker(*args, **kwargs):
        env = original_maker(*args, **kwargs)
        if isinstance(env.scenario, Scenario):
            environments.append(env)
        return env

    def compare_step(env, wrapper, action, t):
        sc = env.scenario
        for key in ('nominal', 'proposed', 'final'):
            assert same(wrapper.records[-1][key], recorded[key][t]), (t, key)
        assert all(same(value, refinement[key][t]) for key, value in wrapper.controller.refinements[-1].items()), (t, 'refinement')
        assert same(action.numpy(), task['actor_action'][:, t]), (t, 'actor')
        values = dict(positions=torch.stack([a.state.pos for a in env.agents], 1).numpy(),
                      velocities=torch.stack([a.state.vel for a in env.agents], 1).numpy())
        assert same(values['positions'], task['positions'][:, t+1]), (t, 'positions')
        assert same(values['velocities'], velocities[:, t]), (t, 'velocities')
        for key, value in (('stage', sc.stage), ('stage_before', sc.stage_before),
                           ('complete', sc.episode_completed), ('distance', sc.center_distance),
                           ('exact_error', sc.exact_task_error), ('contact', sc.collision_count)):
            assert same(value.numpy(), task[key][:, t]), (t, key)
        return {**values, 'stage': sc.stage.numpy().copy(), 'complete': sc.episode_completed.numpy().copy(),
                'final': wrapper.records[-1]['final'].copy(), 'actor': action.numpy().copy()}

    class CapturePolicy:
        def __init__(self, delegate):
            self.delegate, self.calls = delegate, 0

        def __call__(self, network, observations, sc):
            if self.calls != 80:
                action = self.delegate(network, observations, sc)
                self.calls += 1
                return action
            assert len(environments) == len(wrappers) == 1
            caller = inspect.currentframe().f_back
            assert caller.f_locals['step'] == 80 and caller.f_locals['scenario'] is sc
            loop_locals = caller.f_locals.copy()
            env, original = loop_locals['env'], wrappers[0]
            assert env.scenario is sc and original.calls == 80
            for t in range(80):
                assert all(same(original.records[t][key], recorded[key][t]) for key in ('nominal', 'proposed', 'final')), ('prefix', t)
            assert same(physical_state(env)['positions'], task['positions'][:, 80])
            result['prefix_frames'] = 80
            chain, node = [], sc.heterogeneous_channel.apply
            while node is not original:
                chain.append(type(node).__module__+'.'+type(node).__name__)
                node = node.original
            result['outer_wrapper_chain'] = chain
            before, random_before = physical_state(env), rng_state()
            warm = snapshot(original.controller.delegate)
            reference = load(ROOT/'research/solver_innovation_native_gate_v1/warm_080.npz')
            assert all(same(np.asarray(warm[key]), np.asarray(reference[key])) for key in warm)
            np.savez_compressed(out/'warm_080.npz', **warm)
            code, source = continuation_code(pilot.pilot.evaluate, 80, 83)
            (out/'factual_continuation.py').write_text(source, encoding='utf-8')
            for branch in range(2):
                restore_rng(random_before)
                child, owned, policy_copy, memo = clone_root(env, original, self.delegate)
                memo[id(network)] = network
                scope = copy.deepcopy(loop_locals, memo)
                assert scope['env'] is child and scope['scenario'] is child.scenario
                restore_rng(random_before)
                rows = []
                def callback(e, action, t):
                    assert e is child
                    rows.append(compare_step(child, owned, action, t))
                    for key, values in scope['records'].items():
                        assert same(values[-1].numpy(), task[key][:, t]), ('outer_loop', t, key)
                scope['_snapshot_callback'] = callback
                globals_copy = dict(pilot.pilot.evaluate.__globals__, policy_action=policy_copy)
                exec(code, globals_copy, scope)
                np.savez_compressed(out/f'branch_{branch}.npz', **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
                assert all(same(value, physical_state(env)[key]) for key, value in before.items()), 'root mutated'
                result['restarted_branches'].append(dict(branch=branch, frames=[80, 81, 82],
                                                          exact_native_feedback=True, root_unmodified=True,
                                                          original_outer_loop_and_CMR_reused=True))
                print(result['restarted_branches'][-1], flush=True)
            restore_rng(random_before)
            result['passed'] = True
            raise RestartComplete()

    job = dict(id='snapshot_gate', actor='actor_seed22', scene_seed=10429173,
               fault_seed=20429173, episodes=48, horizon=600, DASR_enabled=False)
    try:
        parent.BufferedScenario = Scenario
        pilot.pilot.vmas.make_env = maker
        pilot.instance.branch_rollout_by_code = cap_branch(old_branch, branch_records, 600)
        try:
            with external.installed(parent, out, external.project_with_restoration, job):
                factory = pilot.ResidualPolicyAction
                pilot.ResidualPolicyAction = lambda *args: CapturePolicy(factory(*args))
                try:
                    parent.main()
                finally:
                    pilot.ResidualPolicyAction = factory
        except RestartComplete:
            assert result['passed']
    except Exception:
        result['failures'].append(traceback.format_exc())
        result['passed'] = False
    finally:
        parent.BufferedScenario = original_scenario
        pilot.pilot.vmas.make_env = original_maker
        pilot.instance.branch_rollout_by_code = old_branch
        result['elapsed_seconds'] = time.perf_counter()-started
        (HERE/'results.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    history(); source_gate(); print(result, flush=True)
    if not result['passed']:
        raise RuntimeError('Complete-state snapshot gate failed; retain evidence')


if __name__ == '__main__':
    main()
