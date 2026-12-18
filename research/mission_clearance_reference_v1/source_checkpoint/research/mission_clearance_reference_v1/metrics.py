"""First-completion original-mission metrics with explicit native geometry."""
from pathlib import Path
import numpy as np
from research.probabilistic_hold_reference_v1.run import load
from research.mission_obstruction_audit_v1.geometry import padded_gaps


def active_mask(complete):
    done=complete.any(1)
    first=np.where(done,complete.argmax(1)+1,complete.shape[1])
    return done,first,np.arange(complete.shape[1])[None]<first[:,None]


def command_proxies(execution,active):
    u,f=execution['intended'].astype(float),execution['delivered'].astype(float)
    previous=np.concatenate((np.zeros_like(u[:,:1]),u[:,:-1]),axis=1)
    return {key:(np.square(value).sum((-1,-2))*active).sum(1) for key,value in (
        ('issued_command_square_sum',u),('delivered_force_square_sum',f),('issued_command_change_square_sum',u-previous))}


def evaluate(folder):
    folder=Path(folder)
    task=load(next(folder.glob('task_preserving*.npz')))
    native,walls,execution=load(folder/'native_substeps.npz'),load(folder/'actual_walls.npz'),load(folder/'execution.npz')
    done,first,active=active_mask(task['complete'])
    np.testing.assert_array_equal(active,native['active'])
    nodes=np.concatenate((native['positions'],task['positions'][:,1:,None]),axis=2)
    literal,padded=padded_gaps(nodes,walls['centers'][:,:,None],walls['angles'][:,:,None])
    contact=((native['contact']>0).any(-1)|(native['endpoint']>0))&active
    overlap=(literal<0).any((-1,-2))&active
    geometric=(padded<0).any((-1,-2))&active
    proxies=command_proxies(execution,active)
    rows=[]
    for ep in range(len(done)):
        row=dict(episode=ep,completed=bool(done[ep]),first_arrival_capped_frames=int(first[ep]),
            native_contact_frames=int(contact[ep].sum()),literal_overlap_frames=int(overlap[ep].sum()),
            minimum_literal_gap_m=float(literal[ep,active[ep]].min()),minimum_padded_gap_m=float(padded[ep,active[ep]].min()),
            mean_reference_error=float(task['reference_error'][ep,active[ep]].mean()),
            initial_contacts=int(task['initial_contacts'][ep]))
        row.update({key:float(value[ep]) for key,value in proxies.items()})
        rows.append(row)
    result=dict(episodes=len(done),completed=int(done.sum()),native_contact_frames=int(contact.sum()),
        native_contact_episodes=int(contact.any(1).sum()),native_contact_free_completions=int((done&~contact.any(1)&(task['initial_contacts']==0)).sum()),
        literal_overlap_frames=int(overlap.sum()),literal_overlap_episodes=int(overlap.any(1).sum()),
        mean_first_arrival_capped_frames=float(first.mean()),minimum_literal_gap_m=float(literal[active].min()),
        minimum_padded_gap_m=float(padded[active].min()),native_vs_padded_geometry_mismatches=int((contact!=geometric).sum()),
        per_episode=rows)
    return result,task,execution,walls
