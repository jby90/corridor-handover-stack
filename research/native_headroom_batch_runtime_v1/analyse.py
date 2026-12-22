from unittest.mock import patch
import numpy as np
from research.native_headroom_batch_runtime_v1.common import HERE,PREVIOUS,MODES,jobs,folder,load,read,write,verify,pair_inputs,linked
from research.native_headroom_check_v1 import analyse as original
from research.stopped_event_checkpoint_v1.seal import seal,verify_inventory


def main():
    verify()
    verify_inventory(PREVIOUS)
    driver=read(HERE/'driver_status.json')
    assert driver['terminal'] and not driver['active']
    rows=[]
    tasks={}
    for item in jobs():
        with patch.object(original,'HERE',PREVIOUS if linked(item) else HERE),patch.object(original,'folder',folder):
            row,task=original.inspect(item)
        row['linked_not_reexecuted']=linked(item)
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
        prefixes=[]
        for mode in ('gated_hinge','gated_exact'):
            item=next(j for j in group if j['mode']==mode)
            gate=load(HERE/'runs'/item['name']/'public_task_context.npz')['task_gate']
            assert gate.shape==(600,6)
            command=load(folder(item)/'execution.npz')['intended']
            baseline=load(folder(group[0])/'execution.npz')['intended']
            first=[]
            for e in range(6):
                active=np.flatnonzero(gate[:,e])
                t=int(active[0]) if len(active) else 600
                np.testing.assert_array_equal(tasks[item['name']]['positions'][e,:t+1],raw['positions'][e,:t+1])
                np.testing.assert_array_equal(command[e,:t],baseline[e,:t])
                first.append(t)
            prefixes.append(dict(mode=mode,first_gate=first,pre_gate_states_and_issued_commands_exact=True))
        arrivals={r['mode']:np.asarray(r['first_A_B_C'])[:,2].tolist() for r in rows if r['index']==b}
        pairs.append(dict(batch=b,complete=True,all600_geometry_and_physical_tapes_exact=True,
            raw_and_gated_prefix=prefixes,first_C_frames=arrivals,
            mean_delta_vs_raw={mode:float((np.asarray(arrivals[mode])-arrivals['raw']).mean()) for mode in MODES}))
    summary={mode:original.totals([r for r in rows if r['mode']==mode]) for mode in MODES}
    failures=[read(PREVIOUS/'runs'/f'b0_{mode}'/'result.json') for mode in MODES if mode!='CVaR']
    assert all(r['observed_root_calls']==1 and r['physical_work']['completed_world_frames']==0 for r in failures)
    wasted=dict(root_commands=sum(r['observed_root_calls'] for r in failures),
        world_root_commands=18,model_frame_work_convention=3*6*12*(1024*4+13*4+8*4),
        elapsed_seconds=sum(r['elapsed_seconds'] for r in failures),physical_world_frames=0,
        classification='recording harness failure, not algorithm failure')
    status=dict(complete=True,rows=rows,pairs=pairs,summary=summary,
        failed_or_not_run_programs=sum(not r['program_complete'] for r in rows),
        actor_replicates=1,new_scene_realizations=24 if all(p['complete'] for p in pairs) else None,
        reused_initial_CVaR_jobs=1,newly_executed_jobs=15,fresh_unit_tests=3,reused_unit_tests=11,
        reused_gpu_qualifications=2,wasted_initial_planning=wasted,
        independent_actor_confirmation=False,equal_total_work=False,original_theory=False,
        independent_superiority=False,goal_achieved=False,goal_status='active',
        required_exec_sessions_running=False)
    write(HERE/'status.json',status)
    print(dict(summary=summary,pairs=pairs,wasted_initial_planning=wasted),flush=True)
    verify()
    print(seal(HERE),flush=True)


if __name__=='__main__':
    main()
