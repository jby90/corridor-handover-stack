"""Posthoc effort/readiness attribution, not a causal control or speed bound."""
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment


def describe(x):
    a=np.asarray(x,dtype=float)
    return dict(count=int(a.size),mean=float(a.mean()) if a.size else None,
        median=float(np.median(a)) if a.size else None,
        p90=float(np.quantile(a,.9)) if a.size else None)


def canonical_templates():
    rank=np.arange(5,dtype=np.float32)-2
    template=np.stack((np.stack((-.16*np.abs(rank),.22*rank),-1),
        np.stack((np.zeros(5,dtype=np.float32),.18*rank),-1),
        np.stack((.20*rank,np.zeros(5,dtype=np.float32)),-1)))
    return template-template.mean(1,keepdims=True)


def attribution(task,execution,active):
    p=task['positions'][:,1:]
    center=p.mean(2)
    before=task['stage_before']
    target=task['waypoint_positions'][np.arange(len(p))[:,None],before]
    distance=np.linalg.norm(center-target,axis=-1)
    shape=np.empty(before.shape,dtype=np.float64)
    components=np.empty((*before.shape,5),dtype=np.float64)
    templates=canonical_templates()
    for e,t in np.ndindex(before.shape):
        local=np.einsum('k,kij->ij',task['task_commands'][e,before[e,t]],templates)
        d=task['corridor_direction_trace'][e,t]
        rotation=np.array([[d[0],-d[1]],[d[1],d[0]]],dtype=np.float32)
        slots=local @ rotation.T
        relative=p[e,t]-center[e,t]
        cost=np.linalg.norm(relative[:,None]-slots[None,:],axis=-1)
        i,j=linear_sum_assignment(cost)
        components[e,t,i]=cost[i,j]
        shape[e,t]=cost[i,j].mean()
    max_shape_error=float(np.abs(shape-task['exact_error']).max())
    max_distance_error=float(np.abs(distance-task['distance']).max())
    assert max_shape_error<2e-6,max_shape_error
    assert max_distance_error<2e-6,max_distance_error
    # Stored float32 values determine exact threshold ties; reconstructed values
    # are checked independently above, not silently substituted at the boundary.
    ready=(task['distance']<=np.float32(.16)) & (task['exact_error']<=np.float32(.16))
    reconstructed_ready=(distance<=np.float32(.16)) & (shape<=np.float32(.16))
    assert np.array_equal(reconstructed_ready,ready),'Independent threshold classification differs'
    assert np.array_equal(ready,task['reached'])
    assert np.array_equal(ready & (before==2),task['complete'])
    expected=np.minimum(before+ready.astype(int),2)
    assert np.array_equal(expected,task['stage'])
    assert np.array_equal(before[:,1:],task['stage'][:,:-1])
    assert np.all(before[:,0]==0)
    faulty=execution['gains']<1
    assert np.all(faulty.sum(-1)==2)
    assert np.array_equal(faulty,np.repeat(faulty[:,:1],before.shape[1],axis=1))
    u=execution['intended'].astype(float)
    direction=task['corridor_direction_trace'].astype(float)
    support=np.abs(direction).sum(-1)
    along=(u*direction[:,:,None]).sum(-1)/support[:,:,None]
    stages={}
    for s in range(3):
        mask=active & (before==s)
        wait=mask & (task['distance']<=np.float32(.16)) & (task['exact_error']>np.float32(.16))
        masked=mask[:,:,None]
        entry=dict(total_scene_frames=int(mask.sum()),
            mean_duration_frames=float(mask.sum(1).mean()),
            goal_ready_shape_not_frames=int(wait.sum()),
            issued_saturated_axis_fraction_faulty=float((np.abs(u)[masked & faulty]>=.99).mean()) if mask.any() else None,
            issued_saturated_axis_fraction_healthy=float((np.abs(u)[masked & ~faulty]>=.99).mean()) if mask.any() else None,
            longitudinal_issued_box_support_fraction_faulty=describe(along[masked & faulty]),
            longitudinal_issued_box_support_fraction_healthy=describe(along[masked & ~faulty]))
        share=(components*faulty).sum(-1)/np.maximum(components.sum(-1),1e-30)
        entry['faulty_share_of_one_optimal_matching_distance_during_wait']=describe(share[wait])
        entry['matching_share_is_not_unique_causal_responsibility']=True
        stages[str(s)]=entry
    return dict(max_reconstructed_exact_error=max_shape_error,
        max_reconstructed_center_error=max_distance_error,
        original_events_exact=True,independently_reconstructed_threshold_events_exact=True,stages=stages,
        descriptive_not_causal=True,effort_is_not_an_achievable_time_bound=True)
