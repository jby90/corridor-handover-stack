"""Full pairing and actual preactivation-prefix audit for both fixed arms."""
from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'third_party/VMAS')]
from research.mission_clearance_reference_v1.metrics import evaluate,active_mask
from research.mission_soft_restore_reference_v1.evaluate import check_pairing
from research.causal_model_mission_v1.checks import acceptance
from research.task_terminal_reference_v1.evaluate import stage_stats
from research.exit_gated_task_reference_v1.gate import exit_gate


def same(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


def load(path):
    with np.load(path) as z:return {k:z[k].copy() for k in z.files}


def prefix_audit(old_task,new_task,old_mpc,new_mpc,old_ref,new_ref,gates):
    rows=[]
    for e in range(48):
        hits=np.flatnonzero(gates[e]);first=int(hits[0]) if hits.size else 600
        checks={'predecision_positions_through_first_gate':same(old_task['positions'][e,:first+1],new_task['positions'][e,:first+1])}
        for k in ('actor_action','stage_before'):
            checks[k+'_through_first_gate']=same(old_task[k][e,:min(first+1,600)],new_task[k][e,:min(first+1,600)])
        for k in ('reached','complete','distance','exact_error'):
            checks[k+'_before_first_gate']=same(old_task[k][e,:first],new_task[k][e,:first])
        for k in ('proposed','final','gains','delays','cache_lower','cache_upper'):
            checks['mpc_'+k]=same(old_mpc[k][:first,e],new_mpc[k][:first,e])
        for k in old_ref:
            checks['refinement_'+k]=same(old_ref[k][:first,e],new_ref[k][:first,e])
        assert all(checks.values()),(e,first,[k for k,v in checks.items() if not v])
        rows.append(dict(episode=e,first_gate_frame=first,prefix_root_calls=first,checks=checks))
    return rows


def main():
    out=HERE/'evaluation.json'
    if out.exists():raise FileExistsError(out)
    pair=json.loads((HERE/'pair_results.json').read_text(encoding='utf-8'))
    assert pair['complete'] and all(r['exit_code']==0 and r['terminal'] for r in pair['records'])
    raw_root=ROOT/'research/projection_cost_contract_v1/runs/mppi/native_run'
    raw=evaluate(raw_root/'strongest_arm')
    raw_mpc=load(raw_root.parent/'mpc_records_0.npz')
    raw_ref=load(ROOT/'research/projection_cost_contract_v1/refinement.npz')
    raw_config=json.loads((raw_root/'results.json').read_text(encoding='utf-8'))['configuration']
    arms={};prefixes={};gate_info={};guards={};deltas={};timing={}
    for arm,deadzone in [('gated_hinge',1.),('gated_exact',0.)]:
        folder=HERE/'runs'/arm;native=folder/'runs/mppi/native_run'
        status=json.loads((folder/'result.json').read_text(encoding='utf-8'))
        assert status['complete'] and status['root_calls']==600
        assert json.loads((native/'results.json').read_text(encoding='utf-8'))['configuration']==raw_config
        cell=evaluate(native/'strongest_arm')
        check_pairing(raw[1],cell[1],raw[2],cell[2],raw[3],cell[3])
        for k in ('gains','delays','held','noise'):assert same(raw[2][k],cell[2][k]),(arm,k)
        for k in ('centers','angles'):assert same(raw[3][k],cell[3][k]),(arm,k)
        mpc=load(native.parent/'mpc_records_0.npz')
        ref=load(folder/'refinement.npz');public=load(folder/'public_task_context.npz')
        gate=public['task_gate'].T
        assert gate.shape==(48,600) and gate.dtype==bool
        assert (public['task_deadzone']==deadzone).all()
        assert same(public['stage'].T,cell[1]['stage_before'])
        # Rebuild independently from recorded CURRENT physical wall geometry.
        rebuilt,rear=exit_gate(dict(positions=cell[1]['positions'][:,:-1].reshape(-1,5,2),
            wall_centers=cell[3]['centers'].astype(float).reshape(-1,1,4,2),
            wall_angles=cell[3]['angles'].astype(float).reshape(-1,1,4)))
        assert same(rebuilt.reshape(48,600),gate),arm
        assert np.max(np.abs(rear.reshape(48,600)-public['rear_longitudinal'].T))<1e-10
        guards[arm]=acceptance(cell[1])
        assert guards[arm]['reached_exact'] and guards[arm]['completion_exact']
        tolerance=np.maximum(1e-6,np.abs(ref['proposal_cost'])*1e-6)
        assert (ref['selected_cost']<=ref['proposal_cost']+tolerance).all()
        prefixes[arm]=prefix_audit(raw[1],cell[1],raw_mpc,mpc,raw_ref,ref,gate)
        _,_,active=active_mask(cell[1]['complete'])
        previous=np.concatenate((np.zeros((48,1),bool),gate[:,:-1]),axis=1)
        gate_info[arm]=dict(first_gate_frames=[r['first_gate_frame'] for r in prefixes[arm]],
            active_open_scene_frames=int((active&gate).sum()),
            active_closings=int((active&~gate&previous).sum()),
            active_openings=int((active&gate&~previous).sum()),
            all_48_preactivation_prefixes_byte_exact=True,
            prefix_root_calls_total=sum(r['prefix_root_calls'] for r in prefixes[arm]),
            predicate_rebuilt_from_current_recorded_geometry=True)
        a=np.array([r['first_arrival_capped_frames'] for r in raw[0]['per_episode']])
        b=np.array([r['first_arrival_capped_frames'] for r in cell[0]['per_episode']]);d=b-a
        deltas[arm]=dict(mean=float(d.mean()),median=float(np.median(d)),faster=int((d<0).sum()),
            same=int((d==0).sum()),slower=int((d>0).sum()),per_scene=d.tolist(),
            leave_one_out_mean=[float(np.delete(d,e).mean()) for e in range(48)])
        x=mpc['elapsed_seconds']
        assert np.array_equal(x,np.repeat(x[:,:1],48,axis=1))
        timing[arm]=dict(root_batch_call_mean_seconds=float(x[:,0].mean()),job_seconds=status['elapsed_seconds'],
            physical_gpu=status['physical_gpu'],concurrent_CPU_use=True,not_matched_runtime_superiority=True)
        arms[arm]=dict(metrics=cell[0],stages=stage_stats(cell[1]))
    result=dict(complete=True,raw=dict(metrics=raw[0],stages=stage_stats(raw[1])),arms=arms,
        paired_arrival_deltas=deltas,gate_info=gate_info,prefixes=prefixes,acceptance=guards,timing=timing,
        exact_exogenous_and_wall_pairing=True,new_native_arms=2,root_controller_calls=1200,
        consumed_development_cohort=True,independent_confirmation=False,
        gate_is_not_viability_or_continuous_safety_certificate=True,
        disabled_gate_after_prior_activation_does_not_restore_the_old_trajectory=True,
        original_theory=False,goal_achieved=False)
    out.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(metrics={'raw':raw[0],**{k:v['metrics'] for k,v in arms.items()}},
        paired_arrival_deltas=deltas,gate_info=gate_info,timing=timing),indent=2))


if __name__=='__main__':main()
