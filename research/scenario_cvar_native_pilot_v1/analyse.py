from pathlib import Path
import numpy as np
from research.stopped_event_checkpoint_v1.seal import read, write, seal, verify_inventory
from research.scenario_cvar_native_pilot_v1.run import HERE, ROOT, verify
from research.paired_margin_future_check_v1.metrics import task_metrics
from research.physical_clearance_audit_v1.geometry import gaps


def load(path):
    with np.load(path) as z:
        return {key: z[key] for key in z.files}


def inspect(source):
    folder = source/'native_run/strongest_arm'
    task = load(next(folder.glob('task_preserving*.npz')))
    native = load(folder/'native_substeps.npz')
    walls = load(folder/'actual_walls.npz')
    metric, active = task_metrics(task, native)
    sub = gaps(native['positions'], walls['centers'][:, :, None], walls['angles'][:, :, None])
    end = gaps(task['positions'][:, 1:], walls['centers'], walls['angles'])
    overlap = (sub < 0).any((2, 3)) | (end < 0).any(2)
    metric.update(overlap_frames=(overlap & active).sum(1).tolist(),
        min_literal_gap_m=[float(min(sub[e, active[e]].min(), end[e, active[e]].min())) for e in range(6)])
    return metric, task


def main():
    verify()
    assert read(HERE/'integration_status.json')['complete']
    source = HERE/'native/runs/s15_m8/source_reproduced/runs/neither'
    metric, task = inspect(source)
    original = ROOT/'research/paired_margin_future_check_v1/runs'
    comparators = {}
    for mm in (8, 18):
        other = original/f's15_m{mm}'/'source_reproduced/runs/neither'
        metrics, reference = inspect(other)
        np.testing.assert_array_equal(task['positions'][:, :50], reference['positions'][:, :50])
        comparators[str(mm)] = metrics
    plans = load(HERE/'projected_plans.npz')['plans']
    actual = load(source/'native_run/strongest_arm/execution.npz')['intended'][:, 49:]
    np.testing.assert_array_equal(actual, plans[:, :, 0].swapaxes(0, 1))
    rows = read(HERE/'filter_rows.json')
    assert len(rows) == 551 and [r['frame'] for r in rows] == list(range(49, 600))
    status = dict(complete=True, actual=metric, comparators=comparators,
        empirical_infeasible_frames_by_scene=(~np.array([r['sampled_feasible'] for r in rows], bool)).sum(0).tolist(),
        filter_total_seconds=sum(r['elapsed_seconds'] for r in rows),
        value_calls=sum(r['value_calls'] for r in rows), jacobian_calls=sum(r['jacobian_calls'] for r in rows),
        scenario_trajectories=sum(r['scenario_trajectories'] for r in rows),
        hypothetical_scenario_frames=sum(r['hypothetical_scenario_frames'] for r in rows),
        physical_work=read(HERE/'native/runs/s15_m8/result.json')['physical_work'],
        full_job_seconds=read(HERE/'integration_status.json')['elapsed_seconds'],
        projected_commands_match_actual_issued_exactly=True, independent_scene_families=0,
        original_theory=False, independent_superiority=False, goal_achieved=False,
        goal_status='active', required_exec_sessions_running=False,
        parent=verify_inventory(ROOT/'research/scenario_cvar_numerical_runtime_v1'))
    write(HERE/'status.json', status)
    print(status, flush=True)
    print(seal(HERE), flush=True)


if __name__ == '__main__':
    main()
