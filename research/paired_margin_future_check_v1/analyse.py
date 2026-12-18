from pathlib import Path
import numpy as np
from research.paired_margin_future_check_v1.common import HERE, ROOT, SAMPLES, jobs, read, write, verify
from research.paired_margin_future_check_v1.metrics import task_metrics
from research.physical_clearance_audit_v1.geometry import gaps
from research.stopped_event_checkpoint_v1.seal import seal, verify_inventory


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def main():
    verify()
    driver = read(HERE/'driver_status.json')
    assert driver['complete'] and len(driver['finished']) == 16 and not driver['active']
    parent = verify_inventory(ROOT/'research/paired_risk_margin_checkpoint_v1')
    rows, signatures = [], {}
    for item in jobs():
        output = HERE/'runs'/item['name']
        result = read(output/'result.json')
        binding = read(output/'binding.json')
        assert result['complete'] and result['prefix_exact'] and binding['complete']
        assert result['physical_gpu'] == item['gpu']
        source = output/'source_reproduced/runs/neither'
        folder = source/'native_run/strongest_arm'
        task = load(next(folder.glob('task_preserving*.npz')))
        native = load(folder/'native_substeps.npz')
        walls = load(folder/'actual_walls.npz')
        metric, active = task_metrics(task, native)
        assert native['positions'].shape == (6, 600, 3, 5, 2)
        literal = gaps(native['positions'], walls['centers'][:, :, None], walls['angles'][:, :, None])
        minimum = [float(literal[i, active[i]].min()) for i in range(6)]
        execution = load(folder/'execution.npz')
        signature = dict(law=result['direct_law'], rng=result['direct_root_solver_rng_sha256'],
                         plan=result['direct_root_plan_sha256'])
        sample = item['sample']
        if sample in signatures:
            reference = signatures[sample]
            assert reference['signature'] == signature
            np.testing.assert_array_equal(reference['positions'], task['positions'][:, :50])
            np.testing.assert_array_equal(reference['substeps'], native['positions'][:, :49])
            np.testing.assert_array_equal(reference['issued'], execution['intended'][:, :49])
        else:
            signatures[sample] = dict(signature=signature, positions=task['positions'][:, :50],
                substeps=native['positions'][:, :49], issued=execution['intended'][:, :49])
        base = task_metrics(task, native)[0]
        rows.append(dict(**item, **base, minimum_literal_shape_gap_m=minimum,
            process_seconds=result['total_process_seconds'], physical_work=result['physical_work']))
        # Query booleans are emitted by the original pilot in its task archive.
        if 'query' in task:
            rows[-1]['query_frames'] = task['query'].sum(1).tolist()
        summary_files = list((source/'native_run').glob('*.json'))
        rows[-1]['source_summary_files'] = [str(p.relative_to(HERE)) for p in summary_files]
    by_key = {(r['sample'], r['mm']): r for r in rows}
    statistics = []
    for scene in range(6):
        low = [by_key[s, 8] for s in SAMPLES]
        high = [by_key[s, 18] for s in SAMPLES]
        a = np.array([r['first_A_B_C'][scene][2] for r in low])
        b = np.array([r['first_A_B_C'][scene][2] for r in high])
        statistics.append(dict(scene=scene, samples=list(SAMPLES),
            first_C_8mm=a.tolist(), first_C_18mm=b.tolist(),
            paired_18_minus_8_frames=(b-a).tolist(), mean_difference_frames=float((b-a).mean()),
            complete_8mm=sum(r['completed'][scene] for r in low),
            complete_18mm=sum(r['completed'][scene] for r in high),
            contact_worlds_8mm=sum(r['force_contact_frames'][scene] > 0 for r in low),
            contact_worlds_18mm=sum(r['force_contact_frames'][scene] > 0 for r in high),
            force_frames_8mm=sum(r['force_contact_frames'][scene] for r in low),
            force_frames_18mm=sum(r['force_contact_frames'][scene] for r in high)))
    status = dict(complete=True, parent=parent, runs=rows, scene_statistics=statistics,
        previous_goal_turn_classification='progress', goal_status='active',
        fresh_unit_tests=7, fixed_root=49, fresh_physical_draw_pairs=8,
        conditional_world_suffixes=96, independent_scene_families=0,
        original_theory=False, independent_superiority=False, goal_achieved=False,
        required_exec_sessions_running=False, elapsed_driver_seconds=driver['elapsed_seconds'],
        physical_work={key: sum(r['physical_work'][key] for r in rows) for key in rows[0]['physical_work']})
    write(HERE/'status.json', status)
    lines = ['# Fresh-future ordinary-margin check', '',
        'Fixed root 49, eight new physical futures, six consumed scene geometries.',
        'All sixteen original-source runs completed. No novel method or superiority claim.', '',
        '| Scene | Complete 8/18 mm | Contact worlds 8/18 mm | Contact frames 8/18 mm | Mean C difference, 18-8 / frames |',
        '|---:|---:|---:|---:|---:|']
    for r in statistics:
        lines.append(f"| {r['scene']} | {r['complete_8mm']}/{r['complete_18mm']} | "
            f"{r['contact_worlds_8mm']}/{r['contact_worlds_18mm']} | "
            f"{r['force_frames_8mm']}/{r['force_frames_18mm']} | {r['mean_difference_frames']:.3f} |")
    lines += ['', 'Per-scene paired outcomes and literal minimum native shape gaps are in status.json.',
        'New physical futures are not independent new scene families. No iid pooling of scenes.',
        'Process timings include concurrency and are not isolated latency or matched-work superiority.',
        'No new training, Gazebo or hardware result. Full research goal remains unmet.']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(dict(scene_statistics=statistics, physical_work=status['physical_work']), flush=True)
    print(seal(HERE), flush=True)


if __name__ == '__main__':
    main()
