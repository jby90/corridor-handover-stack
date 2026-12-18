"""Test a tempting but unestablished baseline-mismatch explanation."""
from pathlib import Path
import numpy as np
from research.shared_public_model_reference_v1.common import HERE, ROOT, read, write, digest, assert_lock
from research.shared_public_model_reference_v1.evaluate import load


def main():
    assert not (HERE/'legacy_parameter_audit.json').exists()
    assert_lock()
    cohorts = dict(
        old=(ROOT/'research/projection_cost_contract_v1/runs/mppi/mpc_records_0.npz',
             ROOT/'research/projection_cost_contract_v1/runs/mppi/native_run/strongest_arm/joint_projection.json'),
        new=(ROOT/'research/fresh_strong_reference_diagnostic_v1/runs/raw/mpc_records.npz',
             ROOT/'research/fresh_strong_reference_diagnostic_v1/runs/raw/native_run/strongest_arm/joint_projection.json'))
    paths = [Path(__file__), *[p for pair in cohorts.values() for p in pair]]
    lock = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    write(HERE/'legacy_parameter_audit_lock.json', lock)
    results = {}
    for name, (record_path, projection_path) in cohorts.items():
        record, projection = load(record_path), read(projection_path)
        assert len(projection) == 600*48
        mismatch_g, mismatch_d = 0, 0
        for t in range(600):
            for ep in range(48):
                q = projection[t*48+ep]
                assert q['episode'] == ep
                mismatch_g += int(not np.array_equal(np.asarray(q['estimated_gains'], np.float32), record['gains'][t, ep]))
                mismatch_d += int(not np.array_equal(q['estimated_delays_steps'], record['delays'][t, ep]))
        results[name] = dict(root_episode_comparisons=28800, gain_mismatches=mismatch_g, delay_mismatches=mismatch_d)
    assert lock == {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    report = dict(complete=True, cohorts=results, original_theory=False,
        original_gain_delay_cross_layer_mismatch_established=any(
            v['gain_mismatches'] or v['delay_mismatches'] for v in results.values()),
        interpretation='Replacing the common estimator is distinct from creating parameter sharing that already existed.')
    write(HERE/'legacy_parameter_audit.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
