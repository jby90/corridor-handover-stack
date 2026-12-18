"""Posthoc audit, retaining every failure without an efficacy claim."""
from pathlib import Path
import sys
import traceback
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read, write, load
from research.canonical_contact_reference_v1.run import metrics
from research.mission_clearance_reference_v1.metrics import evaluate
from research.mission_soft_restore_reference_v1.evaluate import check_pairing
from research.mppi_execution_reference_v1.run_job import RECORD_KEYS
from research.mppi_execution_reference_v1.revision import RUNS,EVALUATION


def bitwise(left, right):
    a, b = load(left), load(right)
    assert set(a) == set(b), (left, right)
    for key in a:
        x, y = a[key], b[key]
        assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), (left, key)


def main():
    batch = read(RUNS/'results.json')
    assert batch['complete'] and len(batch['records']) == 2
    assert {r['arm'] for r in batch['records']} == {'identity', 'mppi'}
    assert all(r['terminal'] for r in batch['records'])
    report = dict(statuses=batch['records'], failures=[], arms={}, complete_PSF=False,
                  original_theory=False, independent_confirmation=False,
                  root_controller_only=True, CMR_forks_original_projection=True,
                  approximate_planner_model_interface=True, merit_established=False)
    cells = {}
    for arm in ('identity', 'mppi'):
        try:
            status = next(r for r in batch['records'] if r['arm'] == arm)
            assert status['successful'], status
            root = RUNS/arm
            native = root/'native_run'
            assert read(native/'results.json')['complete']
            cells[arm] = evaluate(native/'strongest_arm')
            records = load(root/'mpc_records_0.npz')
            assert set(records) == RECORD_KEYS
            assert all(value.shape[0] == 600 for value in records.values())
            elapsed = records['elapsed_seconds'].astype(float)
            assert np.isfinite(elapsed).all() and (elapsed >= 0).all()
            np.testing.assert_array_equal(elapsed,np.repeat(elapsed[:,:1],48,axis=1))
            batch_elapsed=elapsed[:,0]
            proposal_delta = records['proposed'] - records['nominal']
            projection_delta = records['final'] - records['proposed']
            report['arms'][arm] = dict(canonical=metrics(native/'strongest_arm'),
                interventions=dict(proposal_changed_elements=int(np.count_nonzero(proposal_delta)),
                    final_QP_changed_elements=int(np.count_nonzero(projection_delta)),
                    maximum_proposal_change=float(np.abs(proposal_delta).max()),
                    maximum_final_QP_change=float(np.abs(projection_delta).max())),
                model_runtime=dict(quantiles_seconds=np.quantile(batch_elapsed, [.5,.95,1]).tolist(),
                    calls_over_100ms=int((batch_elapsed > .1).sum()),batch_calls=len(batch_elapsed),
                    deadline_scope='combined observation/proposal/final-QP/channel wrapper, batch48; not optimizer-only or per-world latency',
                    maximum_MC_plan_spread=float(records['meanMCplan_spread'].max())),
                mission=cells[arm][0], model=read(root/'mpc_metadata_0.json'),
                runtime_fields={k:dict(shape=list(v.shape), minimum=float(v.min()),
                    maximum=float(v.max()), mean=float(v.mean()),sum_values_not_process_elapsed=float(v.sum()))
                    for k,v in records.items() if 'runtime' in k or 'seconds' in k},
                native_runtime=read(native/'results.json'))
        except Exception:
            report['failures'].append(dict(scope=arm, traceback=traceback.format_exc()))
    try:
        old = ROOT/'research/mission_external_reference_v1/runs/actor_seed22_off/native_run'
        new = RUNS/'identity/native_run'
        files = list(old.rglob('*.npz'))
        assert files
        for path in files:
            bitwise(path, new/path.relative_to(old))
        report['identity_all_old_npz_keys_bitwise'] = True
    except Exception:
        report['failures'].append(dict(scope='identity_regression', traceback=traceback.format_exc()))
    try:
        a,b = cells['identity'],cells['mppi']
        check_pairing(a[1],b[1],a[2],b[2],a[3],b[3])
        configs = [read(RUNS/arm/'native_run/results.json')['configuration'] for arm in ('identity','mppi')]
        assert configs[0] == configs[1]
        report['exact_exogenous_pairing'] = True
    except Exception:
        report['failures'].append(dict(scope='pairing', traceback=traceback.format_exc()))
    report['complete'] = not report['failures']
    EVALUATION.mkdir(exist_ok=True)
    write(EVALUATION/'results.json', report)
    if report['failures']:
        raise RuntimeError('Evaluation failures retained in evaluation/results.json')


if __name__ == '__main__':
    main()
