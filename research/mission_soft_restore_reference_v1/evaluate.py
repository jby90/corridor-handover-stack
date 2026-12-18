"""All48 original missions, exact exogenous pairing and honest slack outcomes."""
from pathlib import Path
import sys
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest
from research.mission_clearance_reference_v1.metrics import evaluate,active_mask


def check_pairing(a,b,ea,eb,wa,wb):
    for key in ('initial_positions','waypoint_positions','task_commands','corridor_center','corridor_direction',
        'corridor_width_batch','observed_corridor_width','conservative_corridor_width','dynamic_start_width',
        'dynamic_min_width','dynamic_close_start','base_corridor_center','base_corridor_direction','challenge_shift','challenge_angle'):
        np.testing.assert_array_equal(a[key],b[key],err_msg=f'scene:{key}')
    for key in ('gains','delays','held','noise'):
        np.testing.assert_array_equal(ea[key],eb[key],err_msg=f'exogenous:{key}')
    for key in ('centers','angles'):
        np.testing.assert_array_equal(wa[key],wb[key],err_msg=f'walls:{key}')
    np.testing.assert_array_equal(a['actor_action'][:,0],b['actor_action'][:,0])


def main():
    assert read(HERE/'native_run/results.json')['complete']
    out=HERE/'evaluation';out.mkdir(exist_ok=False)
    folders=dict(dasr_on=ROOT/'research/mission_clearance_reference_v1/native_run/strongest_arm',
        dasr_off=ROOT/'research/mission_no_dasr_reference_v1/native_run/strongest_arm',
        dasr_off_soft=HERE/'native_run/strongest_arm')
    paths=[Path(__file__),HERE/'PROTOCOL.md',HERE/'solver.py',HERE/'native_run/results.json']
    for f in folders.values():
        paths+=list(f.rglob('*.npz'))+[f/'joint_projection.json']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    write(out/'source_lock.json',hashes)
    results={label:evaluate(f) for label,f in folders.items()}
    current=results['dasr_off_soft']
    for label in ('dasr_on','dasr_off'):
        a=results[label]
        check_pairing(a[1],current[1],a[2],current[2],a[3],current[3])
    rows=read(folders['dasr_off_soft']/'joint_projection.json')
    assert len(rows)==28800 and all(r['episode']==i%48 for i,r in enumerate(rows))
    active=active_mask(current[1]['complete'])[2]
    selected=[rows[int(t)*48+int(ep)] for ep,t in np.argwhere(active)]
    attempts=[r for r in selected if r.get('restoration',{}).get('attempted')]
    applied=[r for r in attempts if r['restoration']['applied']]
    diagnostics=dict(active_rows=len(selected),active_reasons=dict(Counter(r['reason'] for r in selected)),
        restoration_attempted=len(attempts),restoration_applied=len(applied),
        restoration_failed=len(attempts)-len(applied),
        failed_reasons=dict(Counter(r['restoration']['reason'] for r in attempts if not r['restoration']['applied'])),
        applied_predicted_negative_margin=sum(r['restoration'].get('predicts_negative_margin',False) for r in applied),
        applied_slack_above_requested_clearance=sum(r['restoration']['allowed_slack_m']>.008 for r in applied),
        maximum_applied_slack_m=max([r['restoration']['allowed_slack_m'] for r in applied],default=None),
        active_projection_calls_above100ms=sum(r['elapsed_seconds']>.1 for r in selected),
        active_projection_seconds_quantiles=np.quantile([r['elapsed_seconds'] for r in selected],[.5,.95,1]).tolist(),
        deadline_scope='single team projection call, not whole48-team control frame')
    metrics={label:r[0] for label,r in results.items()}
    means={label:{key:float(np.mean([r[key] for r in m['per_episode']])) for key in
        ('mean_reference_error','issued_command_square_sum','delivered_force_square_sum','issued_command_change_square_sum')}
        for label,m in metrics.items()}
    comparisons={}
    indices=np.random.default_rng(106020).integers(0,48,(10000,48))
    for label in ('dasr_on','dasr_off'):
        comparisons[label]={}
        for key in ('first_arrival_capped_frames','native_contact_frames','literal_overlap_frames','minimum_literal_gap_m',
            'mean_reference_error','issued_command_square_sum','issued_command_change_square_sum'):
            old=np.array([r[key] for r in metrics[label]['per_episode']])
            new=np.array([r[key] for r in metrics['dasr_off_soft']['per_episode']])
            d=new-old
            comparisons[label][key]=dict(soft_minus_reference_mean=float(d.mean()),
                lower=int((d<0).sum()),equal=int((d==0).sum()),higher=int((d>0).sum()),
                descriptive_95pct_mean_delta=np.quantile(d[indices].mean(1),[.025,.975]).tolist())
    result=dict(complete=True,metrics=metrics,proxy_means=means,comparisons=comparisons,
        diagnostics=diagnostics,scene_fault_wall_pairing_exact=True,actor_count=1,development_scenes=48,
        independent_confirmation=False,complete_PC_BF_reproduction=False,robust_safety_guarantee=False,
        original_theory=False,objective_achieved=False,simulator='VMAS native, NOT Gazebo',non_real_time=True)
    assert hashes=={str(p.relative_to(ROOT)):digest(p) for p in paths}
    write(out/'results.json',result)
    print({label:{k:v for k,v in m.items() if k!='per_episode'} for label,m in metrics.items()},flush=True)
    print(diagnostics,flush=True)


if __name__=='__main__':
    main()
