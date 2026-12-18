"""Outcome-selected margin localization; no new trial or causal attribution."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent.parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.strong_reference_seed_transfer_v1.common import JOBS,read,write,digest
from research.mission_clearance_reference_v1.metrics import evaluate,active_mask
from research.mission_obstruction_audit_v1.geometry import padded_gaps,pair_label


def status(row):
    soft=row.get('restoration',{})
    if soft.get('applied'):return 'soft_restoration_applied_uncertified'
    if row['accepted']:return 'hard_nominal_samples_accepted'
    if not row['triggered']:return 'no_nominal_conflict_predicted'
    return 'hard_failed_no_soft_application'


def selected_row(trace,e,t):
    row=trace[t*48+e]
    assert row['episode']==e
    return dict(frame=t,root_projection_status=status(row),
        baseline_predicted_minimum_margin_m=row.get('baseline_min_margin_m'),
        selected_predicted_minimum_margin_m=row.get('candidate_min_margin_m'),
        current_head_min_margin_m=row.get('current_head_min_margin_m'),
        reason=row.get('reason'),restoration=row.get('restoration'),
        safety_scope=row.get('safety_scope'))


def main():
    out=HERE/'near_contact_audit.json';assert not out.exists()
    result=dict(complete=True,jobs={},outcome_selected_diagnostic=True,new_trials=0,
        old_point_model_limit_not_a_new_theory_violation=True,
        contemporaneous_projection_rows_do_not_identify_causes=True,
        theoretical_safety_or_superiority_claim=False)
    for label in JOBS:
        folder=HERE/'runs'/label/'native_run/strongest_arm'
        paths=list(folder.glob('*.npz'))+[folder/'joint_projection.json']
        hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
        current=evaluate(folder);task,execution,walls=current[1:]
        with np.load(folder/'native_substeps.npz') as z:sub=z['positions'].copy()
        nodes=np.concatenate((sub,task['positions'][:,1:,None]),axis=2)
        _,gaps=padded_gaps(nodes,walls['centers'][:,:,None],walls['angles'][:,:,None])
        active=active_mask(task['complete'])[2]
        trace=read(folder/'joint_projection.json')
        assert len(trace)==600*48
        assert [r['episode'] for r in trace]==list(range(48))*600
        byframe=gaps.min((-1,-2))
        masked=np.where(active[:,:,None,None],gaps,np.inf)
        e,t,node,pair=np.unravel_index(np.argmin(masked),masked.shape)
        idx=[int(e),int(t),int(node),int(pair)]
        item=dict(minimum_padded_gap_m=float(masked[tuple(idx)]),
            location=dict(episode=int(e),frame=int(t),node=int(node),pair=pair_label(int(pair)),
                stage=int(task['stage_before'][e,t])),
            adjacent_projection_rows=[selected_row(trace,int(e),time) for time in range(max(0,t-4),t+1)],
            low_margin_counts={},input_sha256=hashes)
        for threshold in (.001,.008):
            low=active & (byframe<threshold)
            statuses={}
            for ep,time in np.argwhere(low):
                key=status(trace[int(time)*48+int(ep)])
                statuses[key]=statuses.get(key,0)+1
            item['low_margin_counts'][str(threshold)]=dict(scene_frames=int(low.sum()),
                episodes=int(low.any(1).sum()),contemporaneous_projection_statuses=statuses)
        for p,h in hashes.items():assert digest(ROOT/p)==h
        result['jobs'][label]=item
    write(out,result)
    print({label:{k:v for k,v in d.items() if k not in ('input_sha256','adjacent_projection_rows')}
        for label,d in result['jobs'].items()})


if __name__=='__main__':main()
