"""Fixed fourteen-job calibration; no post-outcome extension or tuning."""
from pathlib import Path
import gc
import sys
import time
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,load
from research.mppi_open_calibration_v1.preflight import history,source_gate
from research.mppi_open_calibration_v1.native import jobs,run_job
from research.mppi_open_calibration_v1.linear_reference import solve,response,gaussian_mean,quadrature_mean


def analytic():
    rows=[]
    for temperature in (0.,1.,.1,.01):
        u=solve(temperature=temperature)
        rows.append(dict(temperature=temperature,first_control=float(u[0]),
            horizon_displacement=float((response(12)@u)[-1]),
            additional_scalar_translation_effort_coefficient=5*temperature/(2*.04)))
    checks=[dict(temperature=t,analytic=gaussian_mean(3.,.4,t,.04),quadrature=quadrature_mean(3.,.4,t,.04,.2)) for t in (1.,.1,.01)]
    write(HERE/'linear_results.json',dict(complete=True,standard_math_not_original_theory=True,
        equivalence_only_for_unclipped_abstract_Gaussian_problem=True,
        not_an_exact_native_MPPI_equivalence=True,rows=rows,independent_quadrature=checks,
        control_prior_to_explicit_tracking_coefficient_ratio_at_lambda1=250))


def aggregate(statuses):
    assert len(statuses)==14 and all(r['terminal'] for r in statuses)
    pairing=[]
    for condition in ('healthy','dual_mixed'):
        chosen=[r for r in statuses if r['job']['condition']==condition and r['successful']]
        if not chosen:continue
        first=load(HERE/'runs'/chosen[0]['id']/'exogenous.npz')
        for record in chosen[1:]:
            other=load(HERE/'runs'/record['id']/'exogenous.npz')
            assert set(other)==set(first)
            for key in first:np.testing.assert_array_equal(first[key],other[key],err_msg=record['id']+':'+key)
        pairing.append(dict(condition=condition,successful_jobs=len(chosen),all_saved_exogenous_fields_equal=True))
    records=[dict(id=r['id'],**read(HERE/'runs'/r['id']/'results.json')) for r in statuses if r['successful']]
    arms=[r['arm'] for r in jobs() if r['condition']=='healthy' and r['arm']!='pd']
    eligible=[]
    for index,arm in enumerate(arms):
        pair=[r for r in records if r['job']['arm']==arm]
        if len(pair)==2 and all(r['completed_A'] and r['padded_geometry_contact_frames']==0 for r in pair):
            eligible.append(dict(arm=arm,index=index,sum_capped_frames=sum(r['capped_frames'] for r in pair),
                command_change_square_sum=sum(r['command_change_square_sum'] for r in pair),config=pair[0]['job']))
    eligible.sort(key=lambda r:(r['sum_capped_frames'],r['command_change_square_sum'],r['index']))
    write(HERE/'results.json',dict(complete=True,statuses=statuses,records=records,pairing=pairing,
        all_jobs_successful=all(r['successful'] for r in statuses),eligible=eligible,selected=eligible[0] if eligible else None,
        original_theory=False,goal_achieved=False,calibration_only=True,independent_confirmation=False,
        selected_is_not_yet_full_mission_strong_baseline=True))


def main():
    source_gate();history()
    (HERE/'runs').mkdir(exist_ok=False)
    analytic();statuses=[]
    for job in jobs():
        identity=job['condition']+'_'+job['arm'];started=time.time()
        print(dict(starting=identity),flush=True)
        status=dict(id=identity,job=job,terminal=False)
        try:
            result=run_job(job,HERE/'runs'/identity)
            status.update(successful=True,completed_A=result['completed_A'],frames=result['frames'])
        except Exception:
            status.update(successful=False,traceback=traceback.format_exc())
            (HERE/'runs'/identity).mkdir(exist_ok=True)
            write(HERE/'runs'/identity/'failure.json',status)
        status.update(terminal=True,elapsed_seconds=time.time()-started)
        statuses.append(status)
        write(HERE/'runs/progress.json',dict(complete=False,statuses=statuses))
        print(status,flush=True);gc.collect()
        source_gate()
    aggregate(statuses);history();source_gate()
    print(dict(terminal=True,successful=sum(r['successful'] for r in statuses),jobs=len(statuses)),flush=True)


if __name__=='__main__':main()
