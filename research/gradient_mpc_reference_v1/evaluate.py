"""Fixed native metrics and pairing; failed jobs are not zero-completion trials."""
from pathlib import Path
import sys
import traceback
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.gradient_mpc_reference_v1.common import ARMS,history,source_gate,read,write,load,native_root
from research.mission_clearance_reference_v1.metrics import evaluate
from research.mission_soft_restore_reference_v1.evaluate import check_pairing


def describe(cell):
    mission,task,execution,walls=cell
    result={k:v for k,v in mission.items() if k!='per_episode'}
    result['waypoints_reached']={name:int((task['reached']&(task['stage_before']==i)).any(1).sum())
        for i,name in enumerate('ABC')}
    for key in ('mean_reference_error','issued_command_square_sum','delivered_force_square_sum',
        'issued_command_change_square_sum'):
        result[key]=float(np.mean([r[key] for r in mission['per_episode']]))
    return result


def main():
    history();source_gate();batch=read(HERE/'runs/results.json')
    assert batch['complete'] and len(batch['records'])==2 and all(r['terminal'] for r in batch['records'])
    assert {r['arm'] for r in batch['records']}==set(ARMS)
    report=dict(complete=False,statuses=batch['records'],failures=[],arms={},original_theory=False,
        independent_confirmation=False,model_objective_guard_not_native_guarantee=True,
        reused_baselines_not_new_trials=True,matched_compute=False)
    baseline_roots={name:ROOT/'research/mppi_transfer_reference_v1/runs'/name/'native_run' for name in ('identity','mppi')}
    cells={name:evaluate(root/'strongest_arm') for name,root in baseline_roots.items()}
    for name,cell in cells.items():report['arms'][name]=dict(metrics=describe(cell),reused=True)
    for arm in ARMS:
        try:
            job=next(r for r in batch['records'] if r['arm']==arm);assert job['successful'],job
            native=native_root(arm);assert read(native/'results.json')['complete']
            cell=evaluate(native/'strongest_arm')
            check_pairing(cells['identity'][1],cell[1],cells['identity'][2],cell[2],cells['identity'][3],cell[3])
            assert read(native/'results.json')['configuration']==read(baseline_roots['identity']/'results.json')['configuration']
            assert read(native/'policy_audit.json')['root_delegate_calls']==600
            data=load(HERE/'runs'/arm/'refinement.npz')
            assert all(v.shape==(600,48) for v in data.values())
            assert all(np.isfinite(v).all() for v in data.values())
            tolerance=np.maximum(1e-6,np.abs(data['proposal_cost'])*1e-6)
            assert (data['selected_cost']<=data['proposal_cost']+tolerance).all()
            assert (data['accepted_steps']>=0).all() and (data['accepted_steps']<=8).all()
            records=load(native.parent/'mpc_records_0.npz')
            assert float(records['meanMCplan_spread'].max())==0.
            elapsed=records['elapsed_seconds'][:,0].astype(float)
            report['arms'][arm]=dict(metrics=describe(cell),reused=False,exact_pairing=True,
                full_frames=600,objective_guard_passes=28800,
                mean_relative_forecast_reduction=float(np.mean((data['proposal_cost']-data['selected_cost'])/
                    np.maximum(np.abs(data['proposal_cost']),1e-12))),
                command_changed_decisions=int((data['first_command_delta']>1e-6).sum()),
                mean_accepted_steps=float(data['accepted_steps'].mean()),
                initial_choice_counts={str(i):int((data['initial_choice']==i).sum()) for i in range(4)},
                combined_wrapper_quantiles_seconds=np.quantile(elapsed,[.5,.95,1]).tolist(),
                runtime_scope='combined batch48 observation/proposal/final-QP/channel; not per-world optimizer latency',
                whole_job_elapsed_seconds=job['elapsed_seconds'])
        except Exception:
            report['failures'].append(dict(scope=arm,traceback=traceback.format_exc()))
    report['complete']=not report['failures']
    write(HERE/'evaluation.json',report)
    if report['failures']:raise RuntimeError('Failures retained in evaluation.json')


if __name__=='__main__':main()
