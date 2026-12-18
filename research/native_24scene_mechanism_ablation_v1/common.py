from pathlib import Path
import numpy as np
from research.stopped_event_checkpoint_v1.seal import read, write, digest, verify_inventory, tests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HEADROOM_CHECK = ROOT / 'research/native_headroom_check_v1'
HEADROOM_BATCH = ROOT / 'research/native_headroom_batch_runtime_v1'
NEW_SCENE_CHECK = ROOT / 'research/cvar_new_scene_check_v1'
NEW_SCENE_CHECKPOINT = ROOT / 'research/cvar_new_scene_checkpoint_v1'
TERMINAL_REUSE = ROOT / 'research/cvar_terminal_reuse_qualification_v1'

ORIG_MODES = ('raw', 'gated_hinge', 'gated_exact', 'CVaR')
NEW_MODES = ('point_proj', 'nominal')
MODES = ('raw', 'gated_hinge', 'gated_exact', 'point_proj', 'nominal', 'CVaR')

UPSTREAM_ROLLOUTS_RAW1024 = 1024 * 4 + 13 * 4 + 8 * 4 + 0  # 4180
UPSTREAM_ROLLOUTS_PLAIN992 = 992 * 4 + 13 * 4 + 8 * 4 + 0  # 4052


def jobs():
    items = []
    for b in range(4):
        for mode in MODES:
            if mode in NEW_MODES:
                gpu = (b + NEW_MODES.index(mode)) % 2
            else:
                gpu = (b + ORIG_MODES.index(mode)) % 2
            items.append(dict(
                index=b,
                mode=mode,
                gpu=gpu,
                scene_seed=827530901 + b,
                fault_seed=927530901 + b,
                name=f'b{b}_{mode}',
            ))
    return items


def new_jobs():
    return [j for j in jobs() if j['mode'] in NEW_MODES]


def linked(item):
    return item['mode'] not in NEW_MODES


def output(item):
    if not linked(item):
        return HERE / 'runs' / item['name']
    if item['index'] == 0 and item['mode'] == 'CVaR':
        return HEADROOM_CHECK / 'runs' / item['name']
    return HEADROOM_BATCH / 'runs' / item['name']


def folder(item):
    root = output(item)
    if item['mode'] in ('point_proj', 'nominal', 'CVaR'):
        return root / 'source_reproduced/runs/neither/native_run/strongest_arm'
    return root / 'native_run/strongest_arm'


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def verify_plain992_no_validation(run_root):
    val_path = run_root / 'source_reproduced/runs/neither/validation.npz'
    val = load(val_path)
    assert val['evaluated'].shape == (600, 6), val['evaluated'].shape
    assert not bool(val['evaluated'].any()), f'Unexpected validation rollouts in {val_path}'
    res = read(run_root / 'result.json')
    eng = res['engine']
    assert eng['forward_only_calls'] == 7800 and eng['gradient_calls'] == 4800, eng
    return dict(
        evaluated_any=bool(val['evaluated'].any()),
        evaluated_true_count=int(val['evaluated'].sum()),
        forward_only_calls=int(eng['forward_only_calls']),
        gradient_calls=int(eng['gradient_calls']),
        upstream_rollouts_per_world_root=UPSTREAM_ROLLOUTS_PLAIN992,
    )


def pair_inputs(items):
    anchor = None
    for item in items:
        root = folder(item)
        task = load(next(root.glob('task_preserving*.npz')))
        walls = load(root / 'actual_walls.npz')
        execution = load(root / 'execution.npz')
        current = (task, walls, execution)
        if anchor is None:
            anchor = current
            continue
        for key in ('waypoint_positions', 'task_commands'):
            np.testing.assert_array_equal(task[key], anchor[0][key])
        np.testing.assert_array_equal(task['positions'][:, 0], anchor[0]['positions'][:, 0])
        for key in walls:
            np.testing.assert_array_equal(walls[key], anchor[1][key])
        for key in ('gains', 'delays', 'held', 'noise'):
            np.testing.assert_array_equal(execution[key], anchor[2][key])
    return True


def legacy(folder_path):
    value = read(folder_path / 'inventory.json')
    if 'files' in value:
        return verify_inventory(folder_path)
    for path, expected in value['hashes'].items():
        assert digest(ROOT / path) == expected, path
    return dict(payloads=len(value['hashes']), inventory_sha256=digest(folder_path / 'inventory.json'))


def verify():
    for relative, expected in read(HERE / 'input_lock.json')['files'].items():
        assert digest(ROOT / relative) == expected, relative


def hashes():
    return read(HERE / 'input_lock.json')['files']


def main():
    assert not (HERE / 'input_lock.json').exists()
    parents = {
        name: legacy(ROOT / 'research' / name)
        for name in (
            'native_headroom_check_v1',
            'native_headroom_batch_runtime_v1',
            'cvar_new_scene_check_v1',
            'cvar_new_scene_checkpoint_v1',
            'cvar_terminal_reuse_qualification_v1',
        )
    }
    assert read(HEADROOM_BATCH / 'driver_status.json')['terminal']
    assert read(HEADROOM_BATCH / 'status.json')['complete']
    assert read(NEW_SCENE_CHECK / 'status.json')['complete']
    linked_items = [j for j in jobs() if linked(j)]
    assert len(linked_items) == 16
    for item in linked_items:
        assert read(output(item) / 'result.json')['complete'], item['name']
        if item['mode'] == 'CVaR':
            verify_plain992_no_validation(output(item))
    for b in range(4):
        pair_inputs([j for j in linked_items if j['index'] == b])
    tests(HERE / 'tests.xml', 5)
    for gpu in (0, 1):
        qualification = read(HEADROOM_CHECK / f'preflight_gpu{gpu}.json')
        assert qualification['passed']
        write(
            HERE / f'preflight_gpu{gpu}.json',
            dict(
                **qualification,
                reused_not_fresh=True,
                source=(HEADROOM_CHECK / f'preflight_gpu{gpu}.json').relative_to(ROOT).as_posix(),
            ),
        )
    files = dict(read(HEADROOM_BATCH / 'input_lock.json')['files'])
    paths = (
        list(HERE.glob('*.py'))
        + [
            HERE / 'PROTOCOL.md',
            HERE / 'tests.xml',
            HEADROOM_CHECK / 'inventory.json',
            HEADROOM_CHECK / 'status.json',
            HEADROOM_BATCH / 'inventory.json',
            HEADROOM_BATCH / 'status.json',
            NEW_SCENE_CHECK / 'inventory.json',
            NEW_SCENE_CHECK / 'status.json',
            NEW_SCENE_CHECKPOINT / 'inventory.json',
            NEW_SCENE_CHECKPOINT / 'REPORT_zh.md',
            TERMINAL_REUSE / 'inventory.json',
            TERMINAL_REUSE / 'status.json',
            ROOT / 'research/B_native_restoration_baseline_v1/native_run.py',
            ROOT / 'research/parameter_information_routing_v1/run.py',
            ROOT / 'research/public_model_validation_native_v1/controller.py',
            ROOT / 'research/native_admission_reference_v1/controller.py',
            ROOT / 'research/native_admission_reference_v1/integration/native_runner.py',
        ]
        + [HERE / f'preflight_gpu{g}.json' for g in (0, 1)]
    )
    files.update({p.relative_to(ROOT).as_posix(): digest(p) for p in paths})
    write(
        HERE / 'input_lock.json',
        dict(
            files=files,
            parents=parents,
            jobs=jobs(),
            linked_jobs=[j['name'] for j in linked_items],
            new_jobs=[j['name'] for j in new_jobs()],
            new_job_count=8,
            linked_job_count=16,
            upstream_rollouts_per_world_root=dict(
                raw1024=UPSTREAM_ROLLOUTS_RAW1024,
                plain992=UPSTREAM_ROLLOUTS_PLAIN992,
                plain992_validation_rollouts=0,
            ),
            fresh_unit_tests=5,
            algorithm_changes=False,
            original_theory=False,
            goal_achieved=False,
        ),
    )
    verify()
    print(dict(locked=True, new_jobs=8, linked_jobs=16), flush=True)


if __name__ == '__main__':
    main()
