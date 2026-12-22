"""One GPU-owned frozen-root shard or direct-source clone validation."""
import argparse
import os
from time import perf_counter
START = perf_counter()
from unittest.mock import patch


def main(args):
    import copy
    from contextlib import contextmanager
    import inspect
    import shutil
    import traceback
    import numpy as np
    import torch
    from research.current_policy_pair_pilot_v1.common import HERE, ROOT, REFERENCE, case, job, hashes, verify, read, write
    from research.current_policy_pair_pilot_v1.streams import refresh, array_hash
    from research.current_policy_restart_v1.clone import fork, signature
    from research.B_native_restoration_baseline_v1 import native_run as base
    from research.public_model_validation_native_v1 import controller as public
    from research.mission_external_reference_v1 import run_job as external
    from research.feedback_snapshot_gate_v1.run import rng_state, restore_rng, continuation_code
    from research.native_substep_contact_v1.physics import ContactRecorder
    from vmas.simulator.core import World

    def load(path):
        with np.load(path) as z:
            return {k: z[k] for k in z.files}

    verify()
    assert torch.cuda.device_count() == 1
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    output = job(args.root, args.part, args.mode, args.sample, args.dose)
    output.mkdir(parents=True, exist_ok=False)
    (output/'source_reproduced').mkdir()
    shutil.copy2(REFERENCE.parent.parent/'tests.xml', output/'source_reproduced/tests.xml')
    source_native = output/'source_reproduced/runs/neither'
    task_path = next((REFERENCE/'native_run/strongest_arm').glob('task_preserving*.npz'))
    task = load(task_path)
    archived = {k: load(REFERENCE/(k+'.npz')) for k in ('mpc_records', 'model_signals')}
    samples = list(range(args.part*4, args.part*4+4)) if args.mode == 'pilot' else [args.sample]
    direct_sample = samples[0]
    direct_dose = 8 if args.mode == 'pilot' else args.dose
    result = dict(complete=False, mode=args.mode, root=args.root, samples=samples,
        direct_sample=direct_sample, direct_dose=direct_dose, cases=[],
        physical_gpu=args.gpu, logical_gpu=0, GPU=torch.cuda.get_device_name(0),
        GPU_properties=str(torch.cuda.get_device_properties(0)),
        true_state_law_diagnostic=True, online_conditional_sampler=False,
        original_theory=False, independently_superior=False, new_independent_scenes=0)
    pilot = external.parent.base.run_pilot
    installed = external.installed
    physical_work = dict(attempt_calls=0, completed_calls=0, attempted_world_frames=0,
                         completed_world_frames=0, step_seconds=0.)
    original_step = World.step

    def charged_step(world):
        started = perf_counter()
        physical_work['attempt_calls'] += 1
        physical_work['attempted_world_frames'] += world.batch_dim
        try:
            answer = original_step(world)
            physical_work['completed_calls'] += 1
            physical_work['completed_world_frames'] += world.batch_dim
            return answer
        finally:
            physical_work['step_seconds'] += perf_counter()-started

    def save_rows(folder, name, rows, root):
        assert len(rows) == 600
        values = {k: np.stack([r[k] for r in rows[root:]]) for k in rows[root]}
        np.savez_compressed(folder/(name+'.npz'), **values)

    def run_case(scope, owner, policy, network, root, sample, dose, random_before):
        target = case(root, sample, dose)
        target.mkdir(parents=True, exist_ok=False)
        started = perf_counter()
        state = dict(complete=False, root=root, sample=sample, dose=dose,
            physical_gpu=args.gpu, frames=0, true_law_diagnostic=True,
            original_theory=False, independent_superiority=False)
        rows = []
        monitor = None
        prior_work = dict(physical_work)
        try:
            restore_rng(random_before)
            before = signature(scope['env'], owner)
            child, owned, policy_copy, memo, checked = fork(scope['env'], owner, policy)
            memo[id(network)] = network
            local = copy.deepcopy(scope, memo)
            assert local['env'] is child and owned.controller.steps == 8
            owned.controller.steps = dose
            original_rng_hash = array_hash(owned.controller.rng)
            law = refresh(child.scenario.heterogeneous_channel, root, sample)
            state.update(law=law, root_solver_rng_sha256=original_rng_hash,
                root_plan_sha256=array_hash(owner.controller.optimizer.U),
                source_root_signature=before,
                mutable_arrays_disjoint=checked, setup_copy_refresh_seconds=perf_counter()-started)
            monitor = ContactRecorder(child.world, 600-root)
            continuation_started = perf_counter()
            with monitor:
                def observe(env, actor, frame):
                    sc, ch = env.scenario, env.scenario.heterogeneous_channel
                    assert env is child and owned.calls == frame+1 and ch.step_index == frame+1
                    reached = ((sc.center_distance <= .16) & (sc.exact_task_error <= .16)).numpy()
                    np.testing.assert_array_equal(reached, sc.just_reached_waypoint.numpy())
                    np.testing.assert_array_equal(reached & (sc.stage_before.numpy() == 2), sc.episode_completed.numpy())
                    np.testing.assert_array_equal(np.minimum(sc.stage_before.numpy()+reached, 2), sc.stage.numpy())
                    rows.append(dict(frame=frame,
                        positions=torch.stack([a.state.pos for a in env.agents], 1).numpy().copy(),
                        velocities=torch.stack([a.state.vel for a in env.agents], 1).numpy().copy(),
                        actor_action=actor.numpy().copy(), final=owned.records[-1]['final'].copy(),
                        delivered=ch.previous_delivered.numpy().copy(),
                        stage=sc.stage.numpy().copy(), stage_before=sc.stage_before.numpy().copy(),
                        reached=reached.copy(), complete=sc.episode_completed.numpy().copy(),
                        distance=sc.center_distance.numpy().copy(), exact_error=sc.exact_task_error.numpy().copy(),
                        endpoint_contact=sc.collision_count.numpy().copy(),
                        query=local['query'].numpy().copy(), recovering=local['recovering'].numpy().copy(),
                        selected_code=local['selected_code'].numpy().copy()))
                    state['frames'] = len(rows)
                    monitor.frame += 1
                    monitor.substep = -1
                    if (frame+1) % 100 == 0:
                        write(output/'progress.json', dict(root=root, sample=sample, dose=dose,
                            frame=frame+1, finished_cases=len(result['cases']),
                            elapsed_seconds=perf_counter()-START))
                        print(dict(root=root, sample=sample, dose=dose, frame=frame+1,
                            elapsed=perf_counter()-START), flush=True)
                local['_snapshot_callback'] = observe
                code, text = continuation_code(pilot.pilot.evaluate, root, 600)
                (target/'executed_loop.py').write_text(text, encoding='utf-8')
                restore_rng(random_before)
                exec(code, dict(pilot.pilot.evaluate.__globals__, policy_action=policy_copy), local)
            state['continuation_seconds'] = perf_counter()-continuation_started
            assert len(rows) == 600-root and monitor.frame == 600-root
            assert signature(scope['env'], owner) == before
            assert owned.controller.steps == dose and owned.calls == 600
            assert owned.controller.engine.audit()['gradient_calls'] == dose*(600-root)
            for name, values in (
                ('mpc_records', owned.records), ('model_signals', owned.signal.records),
                ('actual_qp_parameters', owned.delegate.rows), ('refinement', owned.controller.refinements),
                ('validation', owned.controller.validation_rows), ('bridge', owned.bridge.rows)):
                save_rows(target, name, values, root)
            first = np.full((6, 3), 600, dtype=int)
            accepted = np.zeros((6, 3), dtype=bool)
            for scene in range(6):
                for stage in range(3):
                    prefix = np.flatnonzero(task['reached'][scene, :root] & (task['stage_before'][scene, :root] == stage))
                    suffix = [r['frame'] for r in rows if r['reached'][scene] and r['stage_before'][scene] == stage]
                    hits = prefix.tolist()+suffix
                    if hits:
                        first[scene, stage], accepted[scene, stage] = min(hits)+1, True
            active = np.arange(root, 600)[None] < first[:, 2, None]
            force = (monitor.magnitudes > 0).any((2, 3))
            endpoint = np.stack([r['endpoint_contact'] for r in rows], 1) > 0
            queries = np.stack([r['query'] for r in rows], 1)
            state.update(complete=True, actual_root_unchanged=True,
                first_A_B_C=first.tolist(), completed=accepted[:, 2].tolist(),
                force_contact_frames=(force & active).sum(1).tolist(),
                endpoint_contact_frames=(endpoint & active).sum(1).tolist(),
                all_horizon_force_frames=force.sum(1).tolist(), query_frames=queries.sum(1).tolist(),
                engine=owned.controller.engine.audit(), sampling_plans_per_call=992,
                source_frame_count=600-root, batch_world_frames=6*(600-root))
        except BaseException:
            state['failure'] = traceback.format_exc()
            raise
        finally:
            if rows:
                arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
                if monitor is not None:
                    arrays.update(substep_positions=monitor.positions[:, :len(rows)],
                                  force_magnitude=monitor.magnitudes[:, :len(rows)])
                np.savez_compressed(target/'trajectory.npz', **arrays)
            state['total_case_seconds'] = perf_counter()-started
            state['physical_work'] = {k: physical_work[k]-prior_work[k] for k in physical_work}
            write(target/'result.json', state)
            restore_rng(random_before)
        return dict(path=str(target), root=root, sample=sample, dose=dose,
            total_case_seconds=state['total_case_seconds'], first_C=[x[2] for x in state['first_A_B_C']],
            completed=state['completed'], query_frames=state['query_frames'])

    class CapturePolicy:
        def __init__(self, delegate):
            self.delegate, self.calls = delegate, 0

        def __call__(self, network, observations, sc):
            t = self.calls
            if t == args.root:
                caller = inspect.currentframe().f_back
                assert caller.f_locals['step'] == t
                scope, owner = caller.f_locals.copy(), public.CREATED[0]
                assert owner.scenario is sc and owner.calls == t
                np.testing.assert_array_equal(torch.stack([a.state.pos for a in sc.world.agents], 1).numpy(), task['positions'][:, t])
                for name, values in (('mpc_records', owner.records), ('model_signals', owner.signal.records)):
                    for key, expected in archived[name].items():
                        if key != 'elapsed_seconds':
                            np.testing.assert_array_equal(np.stack([r[key] for r in values]), expected[:t], err_msg=name+':'+key)
                result['prefix_exact'] = True
                random_before = rng_state()
                if args.mode == 'pilot':
                    for sample in samples:
                        for dose in ((4, 8) if sample % 2 == 0 else (8, 4)):
                            row = run_case(scope, owner, self.delegate, network, t, sample, dose, random_before)
                            result['cases'].append(row)
                            write(output/'partial.json', result)
                            print(dict(case_complete=row), flush=True)
                restore_rng(random_before)
                result['direct_root_solver_rng_sha256'] = array_hash(owner.controller.rng)
                result['direct_root_plan_sha256'] = array_hash(owner.controller.optimizer.U)
                result['direct_law'] = refresh(sc.heterogeneous_channel, t, direct_sample)
                owner.controller.steps = direct_dose
                write(output/'direct_started.json', dict(sample=direct_sample, dose=direct_dose,
                    root=t, actual_source_not_clone=True))
            answer = self.delegate(network, observations, sc)
            self.calls += 1
            return answer

    @contextmanager
    def with_capture(parent, where, projection, specification):
        with installed(parent, where, projection, specification) as state:
            factory = pilot.ResidualPolicyAction
            with patch.object(pilot, 'ResidualPolicyAction', lambda *a: CapturePolicy(factory(*a))):
                yield state

    def native(mode=None):
        return source_native

    try:
        with patch.object(base, 'HERE', output), patch.object(base, 'native', native), \
             patch.object(base, 'verify', verify), patch.object(base, 'hashes', hashes), \
             patch.object(base, 'PROCESS_STARTED', START), patch.object(external, 'installed', with_capture), \
             patch.object(World, 'step', charged_step):
            base.main('source_reproduced')
        assert result.get('prefix_exact') and (len(result['cases']) == 8 if args.mode == 'pilot' else not result['cases'])
        verify()
        result.update(complete=True, direct_source_native=str(source_native),
            source_root_calls=600, source_engine=public.CREATED[0].controller.engine.audit())
    except BaseException:
        result['failure'] = traceback.format_exc()
        raise
    finally:
        result['total_process_seconds'] = perf_counter()-START
        result['physical_work'] = physical_work
        write(output/'result.json', result)
        print({k: v for k, v in result.items() if k not in ('failure', 'cases')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=int, choices=(49, 204), required=True)
    parser.add_argument('--part', type=int, choices=(0, 1), default=0)
    parser.add_argument('--gpu', type=int, choices=(0, 1), required=True)
    parser.add_argument('--mode', choices=('pilot', 'direct'), default='pilot')
    parser.add_argument('--sample', type=int, choices=range(8), default=0)
    parser.add_argument('--dose', type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    target = str(args.gpu)
    setter = type(os.environ).__setitem__
    def enforce_gpu(environ, key, value):
        return setter(environ, key, target if key == 'CUDA_VISIBLE_DEVICES' else value)
    with patch.object(type(os.environ), '__setitem__', enforce_gpu):
        os.environ['CUDA_VISIBLE_DEVICES'] = target
        main(args)
