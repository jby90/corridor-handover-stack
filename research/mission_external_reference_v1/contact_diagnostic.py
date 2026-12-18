"""Posthoc all-contact/negative-forecast audit; no new native trials."""
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,load,digest
from research.mission_obstruction_audit_v1.geometry import padded_gaps,pair_label
from research.mission_no_dasr_reference_v1.head_model import maximum_pair_gaps


if __name__=='__main__':
    result=read(HERE/'evaluation/results.json');assert result['all_six_native_jobs_complete']
    out=HERE/'contact_diagnostic';out.mkdir(exist_ok=False)
    sources=[Path(__file__),HERE/'evaluation/results.json',ROOT/'research/mission_no_dasr_reference_v1/head_model.py']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in sources}
    hashes.update(read(HERE/'evaluation/source_lock.json'))
    write(out/'source_lock.json',hashes)
    arms=[];robot_pairs=[(i,j) for i in range(5) for j in range(i+1,5)]
    for job in read(HERE/'manifest.json')['jobs']:
        root=HERE/'runs'/job['id']/'native_run';folder=root/'strongest_arm'
        n,e,h,w=map(load,(folder/'native_substeps.npz',folder/'execution.npz',root/'hook_commands.npz',folder/'actual_walls.npz'))
        task=load(next(folder.glob('task_preserving*.npz')));trace=read(folder/'joint_projection.json')
        contact=((n['contact']>0).any(-1)|(n['endpoint']>0))&n['active']
        selected=set(map(tuple,np.argwhere(contact)))
        for ep,t in np.argwhere(contact):
            selected.update((int(ep),f) for f in range(max(0,int(t)-3),int(t)))
        negative=[]
        for ep,t in np.argwhere(n['active']):
            row=trace[int(t)*48+int(ep)]
            r=row.get('restoration',{})
            if r.get('applied') and r.get('predicts_negative_margin'):
                negative.append((int(ep),int(t)));selected.add((int(ep),int(t)))
        records=[]
        for ep,t in sorted(selected):
            row=trace[t*48+ep]
            nodes=np.concatenate((n['positions'][ep,t],task['positions'][ep,t+1,None]),axis=0)
            literal,padded=padded_gaps(nodes,w['centers'][ep,t,None],w['angles'][ep,t,None])
            neg=np.flatnonzero((padded<0).any(0));pairs=[]
            history=[e['intended'][ep,f].astype(float) if f>=0 else np.zeros((5,2)) for f in range(t-3,t)]
            for pair_index in neg:
                item=dict(pair=pair_label(int(pair_index)),literal_min_m=float(literal[:,pair_index].min()),
                    padded_min_m=float(padded[:,pair_index].min()))
                if pair_index<10:
                    i,j=robot_pairs[int(pair_index)]
                    upper,_=maximum_pair_gaps(h['position'][ep,t].astype(float),h['velocity'][ep,t].astype(float),
                        np.stack(history,axis=1),np.array(row['estimated_gains']),np.array(row['estimated_delays_steps']),i,j)
                    item.update(ideal_point_model_first_frame_maximum_pair_gaps_m=upper.tolist(),
                        both_estimated_delays_nonzero=bool(row['estimated_delays_steps'][i]>0 and row['estimated_delays_steps'][j]>0))
                pairs.append(item)
            records.append(dict(episode=int(ep),frame=int(t),stage_before=int(task['stage_before'][ep,t]),
                native_contact=bool(contact[ep,t]),minimum_literal_gap_m=float(literal.min()),
                minimum_padded_gap_m=float(padded.min()),negative_pairs=pairs,projection=row,
                true_gains=e['gains'][ep,t].tolist(),true_delays=e['delays'][ep,t].tolist(),
                held=e['held'][ep,t].tolist(),noise=e['noise'][ep,t].tolist(),delivered=e['delivered'][ep,t].tolist()))
        arms.append(dict(job=job['id'],contact_frames=int(contact.sum()),
            applied_negative_forecast_frames=[list(x) for x in negative],records=records))
    diagnostic=dict(complete=True,posthoc=True,new_native_trials=0,arms=arms,
        physical_unavoidability_proved=False,complete_PC_BF_failure_proved=False,original_theory=False,
        scope='recorded events and nominal free-motion first-frame affine box, not full native reachable sets')
    assert hashes=={key:digest(ROOT/key) for key in hashes}
    write(out/'results.json',diagnostic)
    print([dict(job=a['job'],contacts=a['contact_frames'],negative_forecasts=a['applied_negative_forecast_frames'],
        events=[dict(episode=r['episode'],frame=r['frame'],pairs=r['negative_pairs']) for r in a['records'] if r['native_contact']]) for a in arms],flush=True)
