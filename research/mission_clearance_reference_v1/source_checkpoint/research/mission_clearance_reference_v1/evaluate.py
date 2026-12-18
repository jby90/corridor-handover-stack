"""Full original-mission paired reference comparison, not a new-method claim."""
from pathlib import Path
import sys
from dataclasses import asdict,replace
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest,load
from research.mission_clearance_reference_v1.metrics import evaluate,active_mask
from tcfm_mappo.joint_queue_projection import JointQueueConfig


def summaries(rows,keys,indices=None):
    result={}
    for key in keys:
        a=np.array([r['original'][key] for r in rows],float)
        b=np.array([r['buffered'][key] for r in rows],float)
        d=b-a
        x=dict(original_mean=float(a.mean()),buffered_mean=float(b.mean()),paired_delta_mean=float(d.mean()),
            paired_delta_median=float(np.median(d)),buffered_lower=int((b<a).sum()),equal=int((b==a).sum()),buffered_higher=int((b>a).sum()))
        if indices is not None:
            x['descriptive_mean_delta_95pct']=np.quantile(d[indices].mean(1),[.025,.975]).tolist()
        result[key]=x
    return result


def main():
    run=read(HERE/'native_run/results.json')
    assert run['complete']
    expected=asdict(replace(JointQueueConfig(),command_trust=2.,clearance=.008))
    assert run['configuration']==expected
    out=HERE/'evaluation';out.mkdir(exist_ok=False)
    original=ROOT/'research/canonical_contact_reference_v1/runs_retry2/DASR_CMR_substep_joint_QP'
    buffered=HERE/'native_run/strongest_arm'
    paths=[Path(__file__),HERE/'metrics.py',HERE/'PROTOCOL.md',HERE/'native_run/results.json']
    paths += [p for folder in (original,buffered) for p in folder.rglob('*.npz')]
    paths += [original/'joint_projection.json',buffered/'joint_projection.json']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    write(out/'source_lock.json',hashes)
    ma,ta,ea,wa=evaluate(original);mb,tb,eb,wb=evaluate(buffered)
    scene_keys=('initial_positions','waypoint_positions','task_commands','corridor_center','corridor_direction',
        'corridor_width_batch','observed_corridor_width','conservative_corridor_width','dynamic_start_width',
        'dynamic_min_width','dynamic_close_start','base_corridor_center','base_corridor_direction','challenge_shift','challenge_angle')
    for key in scene_keys:
        np.testing.assert_array_equal(ta[key],tb[key],err_msg=f'scene:{key}')
    for key in ('gains','delays','held','noise'):
        np.testing.assert_array_equal(ea[key],eb[key],err_msg=f'exogenous:{key}')
    for key in ('centers','angles'):
        np.testing.assert_array_equal(wa[key],wb[key],err_msg=f'walls:{key}')
    pairs=[dict(episode=ep,original=ma['per_episode'][ep],buffered=mb['per_episode'][ep]) for ep in range(48)]
    common=[r for r in pairs if r['original']['completed'] and r['buffered']['completed']]
    keys=[k for k in ma['per_episode'][0] if k not in ('episode','completed','initial_contacts')]
    indices=np.random.default_rng(106018).integers(0,48,(10000,48))
    traces=[]
    for folder,task in ((original,ta),(buffered,tb)):
        rows=read(folder/'joint_projection.json')
        assert len(rows)==28800 and all(r['episode']==i%48 for i,r in enumerate(rows))
        active=active_mask(task['complete'])[2]
        active_rows=[rows[int(t)*48+int(ep)] for ep,t in np.argwhere(active)]
        traces.append(dict(reasons=dict(Counter(r['reason'] for r in rows)),accepted=sum(r['accepted'] for r in rows),
            total_recorded_row_seconds=float(sum(r['elapsed_seconds'] for r in rows)),
            active_task=dict(frames=len(active_rows),reasons=dict(Counter(r['reason'] for r in active_rows)),
                accepted=sum(r['accepted'] for r in active_rows))))
    result=dict(complete=True,original=ma,buffered=mb,all_scene_arrays_exact=True,all_exogenous_faults_exact=True,all_walls_exact=True,
        single_control_parameter_change_verified=True,paired_summary=summaries(pairs,keys,indices),per_episode=pairs,
        common_completed_teams=[r['episode'] for r in common],common_completed_summary=summaries(common,keys) if common else {},
        full600_QP_diagnostics=dict(original=traces[0],buffered=traces[1]),
        bootstrap=dict(seed=106018,resamples=10000,descriptive_development_scenes_only=True),
        original_task_not_parking=True,known_development_scenes=48,independent_confirmation=False,
        simulator='VMAS native; NOT Gazebo',non_real_time=True,robust_PSF=False,original_theory=False,
        new_method_superiority_established=False,objective_achieved=False)
    assert hashes=={str(p.relative_to(ROOT)):digest(p) for p in paths}
    write(out/'results.json',result)
    print({k:v for k,v in result.items() if k not in ('per_episode','common_completed_summary') and k not in ('original','buffered')},flush=True)
    print({label:{k:v for k,v in m.items() if k!='per_episode'} for label,m in (('original',ma),('buffered',mb))},flush=True)


if __name__=='__main__':
    main()
