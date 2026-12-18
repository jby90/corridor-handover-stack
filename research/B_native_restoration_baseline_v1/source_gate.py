from research.B_native_restoration_baseline_v1.common import HERE, SOURCE, native, verify, read, write, digest
from research.parameter_information_routing_v1.reproduction import compare


if __name__ == '__main__':
    verify()
    assert not (HERE / 'source_gate.json').exists()
    assert read(HERE / 'source_reproduced/scope_result.json')['complete']
    old, new = SOURCE / 'runs/neither', native('source_reproduced')
    names = sorted(p.name for p in old.glob('*.npz'))
    assert names == sorted(p.name for p in new.glob('*.npz'))
    pairs = [(old / name, new / name) for name in names]
    for name in ('execution.npz', 'actual_walls.npz', 'native_substeps.npz', 'joint_command_trace.npz'):
        pairs.append((old / 'native_run/strongest_arm' / name, new / 'native_run/strongest_arm' / name))
    pairs.append((next((old / 'native_run/strongest_arm').glob('task_preserving*.npz')),
                  next((new / 'native_run/strongest_arm').glob('task_preserving*.npz'))))
    for name in ('hook_commands.npz', 'native_velocity.npz'):
        pairs.append((old / 'native_run' / name, new / 'native_run' / name))
    plans = sorted(p.name for p in (old / 'capture_plans').glob('*.npz'))
    assert plans == sorted(p.name for p in (new / 'capture_plans').glob('*.npz'))
    pairs += [(old / 'capture_plans' / name, new / 'capture_plans' / name) for name in plans]
    for left, right in pairs:
        compare(left, right, ('elapsed_seconds',))
    write(HERE / 'source_gate.json', dict(passed=True, archive_comparisons=len(pairs),
        all600_controls_models_physics_exact=True, excluded_fields=['elapsed_seconds'],
        files={p.relative_to(HERE).as_posix(): digest(p) for _, p in pairs}))
    print(dict(passed=True, archive_comparisons=len(pairs)), flush=True)
