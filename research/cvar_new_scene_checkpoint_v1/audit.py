"""Independent assignment/gate audit and cluster-level descriptive comparison."""
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from research.stopped_event_checkpoint_v1.seal import read, write, digest, verify_inventory

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'research/cvar_new_scene_check_v1'


def assignment_error(local, label):
    rank=np.arange(5,dtype=np.float32)-2
    templates=np.stack((np.stack((-.16*np.abs(rank),.22*rank),-1),
        np.stack((np.zeros_like(rank),.18*rank),-1),
        np.stack((.20*rank,np.zeros_like(rank)),-1)))
    templates-=templates.mean(1,keepdims=True)
    flat=np.asarray(local,dtype=np.float32).reshape(-1,5,2)
    labels=np.asarray(label).reshape(-1)
    result=np.empty(len(flat),np.float32)
    for i,points in enumerate(flat):
        cost=np.linalg.norm(points[:,None]-templates[labels[i]][None],axis=-1)
        rows,columns=linear_sum_assignment(cost)
        result[i]=cost[rows,columns].mean()
    return result.reshape(np.asarray(label).shape)


def acceptance(task):
    p=task['positions'][:,1:]
    center=p.mean(2)
    difference=p-center[:,:,None]
    direction=task['corridor_direction_trace']
    normal=np.stack((-direction[...,1],direction[...,0]),-1)
    local=np.stack(((difference*direction[:,:,None]).sum(-1),
                    (difference*normal[:,:,None]).sum(-1)),-1)
    stage=task['stage_before']
    labels=task['task_commands'].argmax(-1)
    current=labels[np.arange(6)[:,None],stage]
    error=assignment_error(local,current)
    target=task['waypoint_positions'][np.arange(6)[:,None],stage]
    distance=np.linalg.norm(center-target,axis=-1)
    np.testing.assert_allclose(error,task['exact_error'],rtol=0,atol=5e-7)
    # GPU and NumPy float32 reductions need not sum five positions in the same order.
    scale=max(1.,float(np.abs(p).max()),float(np.abs(target).max()))
    distance_roundoff_bound=8*np.finfo(np.float32).eps*scale
    np.testing.assert_allclose(distance,task['distance'],rtol=0,atol=distance_roundoff_bound)
    reached=(task['exact_error']<=np.float32(.16)) & (task['distance']<=np.float32(.16))
    independent_reached=(error<=np.float32(.16)) & (distance<=np.float32(.16))
    np.testing.assert_array_equal(independent_reached,reached)
    np.testing.assert_array_equal(reached,task['reached'])
    np.testing.assert_array_equal(reached & (stage==2),task['complete'])
    np.testing.assert_array_equal(np.minimum(stage+reached,2),task['stage'])
    np.testing.assert_array_equal(task['stage'][:,:-1],stage[:,1:])
    assert not stage[:,0].any()
    return dict(frames=int(stage.size),Hungarian_error_max_abs=float(np.abs(error-task['exact_error']).max()),
        center_distance_max_abs=float(np.abs(distance-task['distance']).max()),
        center_distance_roundoff_check_bound=float(distance_roundoff_bound),
        independent_gate_exact=True,
        recorded_gate_and_one_stage_transition_exact=True,
        near_threshold_scene_frames=int(((np.abs(error-.16)<=5e-7)|(np.abs(distance-.16)<=5e-7)).sum()))


def load(path):
    with np.load(path) as z:
        return {key:z[key] for key in z.files}


def main():
    assert not (HERE/'status.json').exists()
    parent=verify_inventory(SOURCE)
    data=read(SOURCE/'status.json')
    assert data['complete']
    audits=[]
    for row in data['rows']:
        if not row['run_complete']:
            continue
        folder=SOURCE/'runs'/row['name']/'source_reproduced/runs/neither/native_run/strongest_arm'
        task=load(next(folder.glob('task_preserving*.npz')))
        audits.append(dict(name=row['name'],**acceptance(task),initial_contacts=task['initial_contacts'].tolist()))
    totals={}
    for mode in ('CVaR','nominal'):
        rows=[r for r in data['rows'] if r['mode']==mode]
        valid=[r for r in rows if r['run_complete']]
        scores=[r['first_A_B_C'][e][2] if r['run_complete'] else 600 for r in rows for e in range(6)]
        totals[mode]=dict(planned_worlds=48,verified_complete=sum(sum(r['completed']) for r in valid),
            unknown_safety_worlds=6*(8-len(valid)),mean_capped_C_frames=float(np.mean(scores)),
            force_contact_worlds=sum(sum(n>0 for n in r['force_contact_frames']) for r in valid),
            force_contact_frames=sum(sum(r['force_contact_frames']) for r in valid),
            literal_overlap_worlds=sum(sum(n>0 for n in r['overlap_frames']) for r in valid),
            literal_overlap_frames=sum(sum(r['overlap_frames']) for r in valid),
            min_literal_gap_m=min((min(r['min_literal_gap_m']) for r in valid),default=None),
            filter_seconds=sum(r['filter_seconds'] for r in valid),
            hypothetical_scenario_frames=sum(r['hypothetical_scenario_frames'] for r in valid),
            sampled_check_failure_scene_frames=sum(r['sampled_check_failure_scene_frames'] for r in valid))
    delta=[p['mean_delta_C_frames'] for p in data['pairs'] if p['paired_complete']]
    geometry=read(ROOT/'research/nominal_single_equivalence_v1/status.json')
    assert geometry['integrands_and_gradients_qualified']
    status=dict(complete=True,parent=parent,totals=totals,paired_batches=data['pairs'],
        task_acceptance_audits=audits,mean_delta_C_frames=float(np.mean(delta)) if delta else None,
        batch_mean_delta_frames=delta,batch_faster_CVaR=sum(x<0 for x in delta),
        batch_faster_nominal=sum(x>0 for x in delta),batch_ties=sum(x==0 for x in delta),
        physical_work={key:sum(r['physical_work'][key] for r in data['rows']) for key in data['rows'][0]['physical_work']},
        fixed_internal_policy_seed=True,frozen_actor_replicates=1,independent_task_families=0,
        new_scene_realizations=data['observed_new_distinct_geometry'],
        ordinary_methods_only=True,nominal_single_scenario_reference_required_for_efficiency_claims=True,
        raw1024_and_gated_standards_not_replaced_by_this_two_arm_check=True,
        new_actor_training=False,new_Gazebo_or_hardware=False,
        original_theory=False,independent_superiority=False,goal_achieved=False,goal_status='active',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    write(HERE/'status.json',status)
    print(dict(totals=totals,batch_mean_delta_frames=delta,new_scene_realizations=status['new_scene_realizations'],
        task_frames_checked=sum(a['frames'] for a in audits),goal_achieved=False),flush=True)


if __name__=='__main__':
    main()
