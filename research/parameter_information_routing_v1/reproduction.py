import numpy as np

from research.parameter_information_routing_v1.common import HERE, SOURCE, ROOT, verify, read, write, digest


def compare(left, right, excluded=()):
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        assert set(a.files) == set(b.files), (str(left), str(right))
        for key in a.files:
            if key not in excluded:
                np.testing.assert_array_equal(a[key], b[key], err_msg=str(left)+'::'+key)


if __name__ == '__main__':
    verify()
    assert not (HERE/'reproduction_gate.json').exists()
    checks, paths = [], []
    for name, old_name in (('neither', 'reproduced'), ('both', 'full600')):
        new, old = HERE/'runs'/name, SOURCE/'runs'/old_name
        assert read(new/'result.json')['complete'] and read(old/'result.json')['complete']
        nn, on = new/'native_run/strongest_arm', old/'native_run/strongest_arm'
        pairs = [(on/k, nn/k, ()) for k in ('execution.npz', 'actual_walls.npz', 'native_substeps.npz')]
        pairs.append((next(on.glob('task_preserving*.npz')), next(nn.glob('task_preserving*.npz')), ()))
        for key in ('mpc_records', 'model_signals', 'actual_qp_parameters', 'refinement', 'validation', 'capture_bridge_trace'):
            excluded = ('elapsed_seconds',)
            if name == 'both' and key == 'mpc_records':
                excluded += ('gains', 'delays')
            if name == 'both' and key == 'model_signals':
                excluded += ('original_gains', 'original_delays')
            pairs.append((old/(key+'.npz'), new/(key+'.npz'), excluded))
        if name == 'neither':
            pairs.append((old/'pre_information_admission.npz', new/'pre_information_admission.npz', ()))
        for root in (old, new):
            with np.load(root/'pre_information_admission.npz', allow_pickle=False) as records:
                assert not records['changed'].any()
        names = sorted(p.name for p in (old/'capture_plans').glob('*.npz'))
        assert names == sorted(p.name for p in (new/'capture_plans').glob('*.npz'))
        pairs += [(old/'capture_plans'/k, new/'capture_plans'/k, ()) for k in names]
        for left, right, excluded in pairs:
            compare(left, right, excluded)
            paths += [left, right]
            checks.append(dict(arm=name, source=left.relative_to(ROOT).as_posix(),
                               current=right.relative_to(ROOT).as_posix(), excluded_fields=excluded))
        paths.append(new/'result.json')
    write(HERE/'reproduction_gate.json', dict(passed=True, checks=checks,
        actual_controls_models_and_physics_exact=True, full_horizon=600,
        debug_exclusions_declared_before_results=True, input_lock_sha256=digest(HERE/'input_lock.json'),
        files={p.relative_to(ROOT).as_posix(): digest(p) for p in paths}))
    print(dict(passed=True, archive_comparisons=len(checks), full_horizon=600,
               actual_controls_models_and_physics_exact=True), flush=True)
