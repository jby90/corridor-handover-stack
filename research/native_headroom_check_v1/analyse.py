import numpy as np
from research.native_headroom_check_v1.common import HERE,ROOT,MODES,jobs,folder,load,read,write,verify,pair_inputs
from research.paired_margin_future_check_v1.metrics import task_metrics
from research.physical_clearance_audit_v1.geometry import gaps
from research.cvar_new_scene_checkpoint_v1.audit import acceptance
from research.stopped_event_checkpoint_v1.seal import seal


def inspect(item):
    output=HERE/'runs'/item['name']
    path=output/'result.json'
    result=read(path) if path.exists() else dict(complete=False,failure='No result file')
    if not result['complete']:
        return dict(**item,program_complete=False,failure=result.get('failure'),
            physical_work=result.get('physical_work'),safety_unknown=True),None
    specification=result['actual_specification']
    assert specification['actor']=='actor_seed22'
    for key in ('scene_seed','fault_seed'):
        assert specification[key]==item[key]
    assert specification['episodes']==6 and specification['horizon']==600
    native=folder(item)
    task=load(next(native.glob('task_preserving*.npz')))
    sub=load(native/'native_substeps.npz')
    walls=load(native/'actual_walls.npz')
    metric,active=task_metrics(task,sub)
    gs=gaps(sub['positions'],walls['centers'][:,:,None],walls['angles'][:,:,None])
    ge=gaps(task['positions'][:,1:],walls['centers'],walls['angles'])
    overlap=(gs<0).any((2,3))|(ge<0).any(2)
    metric.update(overlap_frames=(overlap&active).sum(1).tolist(),
        min_literal_gap_m=[float(min(gs[e,active[e]].min(),ge[e,active[e]].min())) for e in range(6)])
    if item['mode']=='CVaR':
        rows=read(output/'filter_rows.json')
        assert len(rows)==600
        plans=load(output/'projected_plans.npz')['plans']
        execution=load(native/'execution.npz')
        np.testing.assert_array_equal(execution['intended'],plans[:,:,0].swapaxes(0,1))
        base_work=dict(sampling_rollouts_per_world_root=992*4,
            refinement_forward_rollouts_per_world_root=13*4,refinement_gradient_rollouts_per_world_root=8*4,
            mean_cost_validation_rollouts_per_world_root=4*32)
        extra=dict(filter_scenario_trajectories=sum(r['scenario_trajectories'] for r in rows),
            filter_hypothetical_frames=sum(r['hypothetical_scenario_frames'] for r in rows),
            sampled_risk_failures=sum(sum(not v for v in r['sampled_feasible']) for r in rows),
            filter_seconds=sum(r['elapsed_seconds'] for r in rows))
    else:
        config=result['actual_controller']
        assert config['samples']==1024 and config['replicas']==4 and config['horizon']==12
        assert config['temperature']==.01 and config['seed']==917501
        assert load(output/'refinement.npz')['accepted_steps'].shape==(600,6)
        base_work=dict(sampling_rollouts_per_world_root=1024*4,
            refinement_forward_rollouts_per_world_root=13*4,refinement_gradient_rollouts_per_world_root=8*4,
            mean_cost_validation_rollouts_per_world_root=0)
        extra=dict(filter_scenario_trajectories=0,filter_hypothetical_frames=0,
            sampled_risk_failures=None,filter_seconds=None)
    base_work['root_model_frame_work']=600*6*12*sum(base_work.values())
    return dict(**item,program_complete=True,**metric,**extra,base_work=base_work,
        independent_acceptance=acceptance(task),elapsed_seconds=result['elapsed_seconds'],
        physical_work=result['physical_work']),task


def totals(rows):
    valid=[r for r in rows if r['program_complete']]
    return dict(planned_worlds=24,completed=sum(sum(r['completed']) for r in valid),
        unknown_safety_worlds=6*(len(rows)-len(valid)),
        mean_capped_C_frames=float(np.mean([r['first_A_B_C'][e][2] if r['program_complete'] else 600 for r in rows for e in range(6)])),
        contact_worlds=sum(sum(v>0 for v in r['force_contact_frames']) for r in valid),
        contact_frames=sum(sum(r['force_contact_frames']) for r in valid),
        overlap_worlds=sum(sum(v>0 for v in r['overlap_frames']) for r in valid),
        overlap_frames=sum(sum(r['overlap_frames']) for r in valid),
        min_literal_gap_m=min((min(r['min_literal_gap_m']) for r in valid),default=None),
        base_model_frame_work=sum(r['base_work']['root_model_frame_work'] for r in valid),
        extra_filter_frame_work=sum(r['filter_hypothetical_frames'] for r in valid))


def main():
    verify()
    driver=read(HERE/'driver_status.json')
    assert driver['terminal'] and not driver['active']
    rows=[]
    tasks={}
    for item in jobs():
        row,task=inspect(item)
        rows.append(row)
        if task is not None:
            tasks[item['name']]=task
    pairs=[]
    for b in range(4):
        group=[j for j in jobs() if j['index']==b]
        if any(j['name'] not in tasks for j in group):
            pairs.append(dict(batch=b,complete=False))
            continue
        pair_inputs(group)
        raw=tasks[f'b{b}_raw']
        prefix=[]
        for mode in ('gated_hinge','gated_exact'):
            item=next(j for j in group if j['mode']==mode)
            gate=load(HERE/'runs'/item['name']/'public_task_context.npz')['task_gate']
            assert gate.shape==(600,6)
            task=tasks[item['name']]
            execution=load(folder(item)/'execution.npz')['intended']
            baseline=load(folder(group[0])/'execution.npz')['intended']
            first=[]
            for e in range(6):
                active=np.flatnonzero(gate[:,e])
                t=int(active[0]) if len(active) else 600
                np.testing.assert_array_equal(task['positions'][e,:t+1],raw['positions'][e,:t+1])
                np.testing.assert_array_equal(execution[e,:t],baseline[e,:t])
                first.append(t)
            prefix.append(dict(mode=mode,first_gate=first,pre_gate_states_and_issued_commands_exact=True))
        arrivals={r['mode']:np.asarray(r['first_A_B_C'])[:,2].tolist() for r in rows if r['index']==b}
        pairs.append(dict(batch=b,complete=True,all600_geometry_and_physical_tapes_exact=True,
            raw_and_gated_prefix=prefix,first_C_frames=arrivals,
            mean_delta_vs_raw={mode:float((np.array(arrivals[mode])-np.array(arrivals['raw'])).mean()) for mode in MODES}))
    summary={mode:totals([r for r in rows if r['mode']==mode]) for mode in MODES}
    status=dict(complete=True,rows=rows,pairs=pairs,summary=summary,
        failed_or_not_run_programs=sum(not r['program_complete'] for r in rows),
        actor_replicates=1,new_scene_realizations=24 if all(p['complete'] for p in pairs) else None,
        new_unit_tests=11,independent_actor_confirmation=False,equal_total_work=False,
        original_theory=False,independent_superiority=False,goal_achieved=False,goal_status='active',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    write(HERE/'status.json',status)
    print(dict(summary=summary,pairs=pairs,failed=status['failed_or_not_run_programs']),flush=True)
    verify()
    print(seal(HERE),flush=True)


if __name__=='__main__':
    main()
