"""Two prespecified full-feedback development arms under one numerical physics."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from collections import Counter
import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read, write, load, digest
from research.pulse_actor_feedback_v1 import run as base
from research.joint_queue_reference_v1.run_reference import BASE_SCENARIO
from research.full_pair_physics_reference_v1.eligibility import installed as full_pairs
from research.canonical_contact_reference_v1.kernel import installed as promoted_kernel
from research.physical_clearance_audit_v1.geometry import gaps
from research.canonical_contact_reference_v1.walls import snapshot as wall_snapshot
from vmas.simulator.core import World


class FrozenScenario(BASE_SCENARIO):
    pass


def metrics(folder):
    data = load(next(folder.glob('task_preserving*.npz')))
    native, walls = load(folder/'native_substeps.npz'), load(folder/'actual_walls.npz')
    active = native['active']
    positions = np.concatenate((native['positions'], data['positions'][:, 1:, None]), axis=2)
    literal = gaps(positions, walls['centers'][:, :, None], walls['angles'][:, :, None])
    raw = (literal < 0).any((-1, -2)) & active
    contact = ((native['contact'] > 0).any(-1) | (native['endpoint'] > 0)) & active
    done = data['complete'].any(1)
    rows = [dict(episode=e, completed=bool(done[e]), steps=int(active[e].sum()),
        native_contact_frames=int(contact[e].sum()), literal_overlap_frames=int(raw[e].sum()),
        initial_contacts=int(data['initial_contacts'][e]),
        minimum_literal_gap_m=float(literal[e, active[e]].min()),
        mean_reference_error=float(data['reference_error'][e, active[e]].mean())) for e in range(len(done))]
    return dict(completed=int(done.sum()), native_contact_frames=int(contact.sum()),
        native_contact_episodes=int(contact.any(1).sum()),
        native_contact_free_completions=int((done & ~contact.any(1) & (data['initial_contacts'] == 0)).sum()),
        literal_overlap_frames=int(raw.sum()), literal_overlap_episodes=int(raw.any(1).sum()),
        literal_overlap_free_completions=int((done & ~raw.any(1)).sum()),
        minimum_literal_gap_m=float(literal[active].min()),
        mean_steps=float(active.sum(1).mean()), per_episode=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='runs_retry2')
    args = parser.parse_args()
    assert read(HERE/'preflight_result.json')['strict_raw_gate_passed']
    assert torch.cuda.is_available(), 'GPU actor required'
    out = (HERE/args.output).resolve()
    assert out.parent == HERE
    out.mkdir(exist_ok=False)
    files = list(HERE.glob('*.py')) + list(HERE.glob('*.md'))
    files += [ROOT/'third_party/VMAS/vmas/simulator/core.py',
              ROOT/'research/full_pair_physics_reference_v1/eligibility.py']
    write(out/'source_lock.json', {str(p.relative_to(ROOT)): digest(p) for p in files})
    primary = read(ROOT/'results/c3mr_contact_mitigation_final_protocol_v1/protocol.json')
    base.run_pilot.verify_protocol(primary)
    gains = read(ROOT/'results/stronger_controls_test_v1/protocol.json')['frozen_selection']['selected']['gains']
    recovery = replace(base.run_pilot.RECOVERY, position_gain=float(gains[0]),
        slot_gain=float(gains[1]), damping=float(gains[2]))
    write(out/'config.json', dict(actor='actor_seed22', episodes=48, frames=600,
        scene_seed=8421004, fault_seed=9421004,
        arms=['frozen_DASR_CMR', 'DASR_CMR_substep_joint_QP'],
        full_pair_scope_both_arms=True, promoted_logaddexp_both_arms=True,
        original_actors_and_controls_unchanged=True, fresh_independent_scenes=0,
        complete_PSF=False, terminal_backup=False))
    saved = (base.run_pilot.DelayTubeSafetyScenario, base.execution.project_joint_queue_command,
        base.run_pilot.pilot.vmas.make_env, base.run_pilot.instance.branch_rollout_by_code,
        base.run_pilot.commitment.fork_env, base.run_pilot.ResidualPolicyAction, World.step)
    captured, policies, monitor_slot, wall_slot = [], [], [None], [None]

    def step(world):
        monitor = monitor_slot[0]
        if monitor is not None and world is monitor.world:
            monitor.frame += 1
            monitor.substep = -1
            centers, angles = wall_slot[0]
            centers[:, monitor.frame], angles[:, monitor.frame] = wall_snapshot(captured[0].scenario)
            if (monitor.frame+1) % 100 == 0:
                print(dict(root_frame=monitor.frame+1, elapsed_seconds=time.perf_counter()-arm_started[0]), flush=True)
        return saved[6](world)

    def maker(*args, **kwargs):
        env = saved[2](*args, **kwargs)
        if isinstance(env.scenario, (FrozenScenario, base.FullScenario)):
            captured.append(env)
            assert monitor_slot[0] is None
            monitor = base.ContactRecorder(env.scenario.world, 600)
            monitor.frame = -1
            monitor.__enter__()
            monitor_slot[0] = monitor
            wall_slot[0] = (np.empty((48, 600, 4, 2), np.float32), np.empty((48, 600, 4), np.float32))
        return env

    def eligible(policy, env, codes, mask, *args, **kwargs):
        if hasattr(env.scenario, 'joint_adapter'):
            env.scenario.joint_adapter.episodes = mask.nonzero().flatten().tolist()
        return saved[3](policy, env, codes, mask, *args, **kwargs)

    def factory(*args):
        policy = saved[5](*args)
        policies.append(policy)
        return policy

    base.execution.project_joint_queue_command = base.project_substep_jump
    base.run_pilot.pilot.vmas.make_env = maker
    base.run_pilot.instance.branch_rollout_by_code = eligible
    base.run_pilot.commitment.fork_env = base.thin_diagnostic_fork
    base.run_pilot.ResidualPolicyAction = factory
    World.step = step
    arm_started = [0.]
    records = []
    torch.set_num_threads(1)
    try:
        for arm, scenario_type in [('frozen_DASR_CMR', FrozenScenario),
                                   ('DASR_CMR_substep_joint_QP', base.FullScenario)]:
            base.run_pilot.DelayTubeSafetyScenario = scenario_type
            captured.clear()
            folder = out/arm
            arm_started[0] = time.perf_counter()
            print(dict(start_arm=arm), flush=True)
            spec = dict(actor='actor_seed22', scene_seed=8421004, fault_seed=9421004,
                episodes=48, horizon=600, gate={'horizon': 8},
                planner={'maximum_rounds': 6, 'soft_wall_seconds': 20.})
            with full_pairs(), promoted_kernel():
                summary = base.run_pilot.run('frozen_dasr', spec, primary, recovery, folder)
                assert len(captured) == 1
                monitor = monitor_slot[0]
                assert monitor.frame == 599 and monitor.substep == 2
                base.save_substeps(folder, monitor)
                monitor.__exit__()
                monitor_slot[0] = None
            centers, angles = wall_slot[0]
            np.savez_compressed(folder/'actual_walls.npz', centers=centers, angles=angles)
            scenario = captured[0].scenario
            calls = len(policies[-1].traces[id(scenario)])
            assert calls == 600
            adapter = getattr(scenario, 'joint_adapter', None)
            qp = None
            if adapter is not None:
                assert len(adapter.trace) == 48*600 and len(adapter.command_rows) == 600
                write(folder/'joint_projection.json', adapter.trace)
                arrays = {key: np.stack([v[key] for v in adapter.command_rows], 1) for key in ('before', 'after')}
                np.testing.assert_array_equal(arrays['after'], load(folder/'execution.npz')['intended'])
                np.savez_compressed(folder/'joint_command_trace.npz', **arrays)
                edits = np.max(np.abs(arrays['before']-arrays['after']), axis=(-1, -2))
                qp = dict(statuses=dict(Counter(row.get('reason', 'missing') for row in adapter.trace)),
                    changed_commands=int((edits > 0).sum()), maximum_command_change=float(edits.max()),
                    projection_calls=len(adapter.trace),
                    measured_projection_seconds=sum(row['elapsed_seconds'] for row in adapter.trace))
            evaluated = metrics(folder)
            record = dict(arm=arm, folder=str(folder.relative_to(ROOT)), summary=summary,
                metrics=evaluated, qp=qp, root_actor_calls=calls,
                seconds_including_load_and_export=time.perf_counter()-arm_started[0])
            write(folder/'evaluated.json', record)
            records.append(record)
            write(out/'partial.json', dict(complete=False, records=records))
            print(dict(finished_arm=arm, **{key: value for key, value in evaluated.items() if key != 'per_episode'}), flush=True)
        left, right = [ROOT/row['folder'] for row in records]
        base.check_pairing(left, right)
        a, b = load(left/'actual_walls.npz'), load(right/'actual_walls.npz')
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        write(out/'results.json', dict(complete=True, records=records, physical_pairing_verified=True,
            actual_walls_pairing_exact=True, full_feedback_runs=96, shared_old_scenes=48,
            fresh_independent_scenes=0, actors=1, numerical_physics_changed=True,
            original_failed_gate_still_failed=True, complete_PSF=False,
            original_theory_established=False, baseline_superiority_established=False,
            objective_achieved=False))
    except Exception:
        write(out/'failure.json', dict(complete=False, finished_arms=len(records), traceback=traceback.format_exc()))
        raise
    finally:
        if monitor_slot[0] is not None:
            monitor_slot[0].__exit__()
        (base.run_pilot.DelayTubeSafetyScenario, base.execution.project_joint_queue_command,
         base.run_pilot.pilot.vmas.make_env, base.run_pilot.instance.branch_rollout_by_code,
         base.run_pilot.commitment.fork_env, base.run_pilot.ResidualPolicyAction, World.step) = saved


if __name__ == '__main__':
    main()
