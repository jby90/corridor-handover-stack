"""Causally identified channel sets in short physical branches."""

import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/"src"))
from scripts.run_dasr_actuator_authority_probe import make_environment,assert_factual,contact_state
from tcfm_mappo.joint_queue_execution import measured_future_walls
from vmas.simulator.utils import LINE_MIN_DIST
from channel_observer import fleet_observer
from filter import Robot
from contract import FiniteCommandContract
from physical_projection import project_physical


def gain_breakpoints(lower,upper,history,noise):
    values={lower,upper}
    for value in np.abs(history).reshape(-1):
        if value>1e-14:
            for numerator in (1-noise,1+noise):
                point=numerator/value
                if lower<point<upper: values.add(point)
    return tuple(sorted(values))


class Hook:
    def __init__(self,env,case,mode,calibration,past_sent,past_delivered):
        self.env,self.case,self.mode,self.calibration=env,case,mode,calibration
        self.original=env.scenario.heterogeneous_channel.apply
        self.observer=fleet_observer(past_sent,past_delivered,len(past_sent),window=16,gains=(.4,1.),
            delays=(0,1,2,3),noise=calibration["noise_bound"],max_holds=calibration["max_holds"],max_faults=2)
        self.result=None; self.contract=None; self.step=0; self.edits=[]

    def __call__(self,intended):
        ep,sc=self.case["episode"],self.env.scenario
        if self.step==0:
            if not self.observer["consistent"]:
                self.result=dict(accepted=False,status="causal_observer_inconsistent")
            else:
                robots=[]
                for i,a in enumerate(self.env.agents):
                    observed=self.observer["robots"][i]
                    history=np.array([past[ep,i].numpy() for past in sc.heterogeneous_channel.command_history])
                    if observed["healthy_only_after_budget"]:
                        gains,delays,noise,holds=(1.,),(0,),0.,0
                    else:
                        modes=observed["faulty_modes"]
                        lower,upper=min(m["lower"] for m in modes),max(m["upper"] for m in modes)
                        delayset={m["delay"] for m in modes}
                        if observed["healthy_possible"]:
                            lower=min(lower,1.); upper=max(upper,1.); delayset.add(0)
                        noise,holds=self.calibration["noise_bound"],self.calibration["max_holds"]
                        gains=gain_breakpoints(lower,upper,history,noise); delays=tuple(sorted(delayset))
                    robots.append(Robot(a.state.pos[ep].numpy().astype(float),a.state.vel[ep].numpy().astype(float),history,
                        sc.heterogeneous_channel.previous_delivered[ep,i].numpy().astype(float),gains,delays,a.mass,
                        a.drag if a.drag is not None else sc.world._drag,noise,max_holds=holds,initial_age=0))
                estimated_gain,estimated_delay=sc._compensation_parameters()
                reference=np.tile(intended[ep].numpy()[None].astype(float),(8,1,1))
                radii=np.full_like(reference,.03); radii[0]=0.
                self.result=project_physical(robots,reference,radii,estimated_gain[ep].numpy(),estimated_delay[ep].numpy(),
                    measured_future_walls(sc,ep,8),sc.agent_radius,LINE_MIN_DIST,[a.max_speed for a in self.env.agents],
                    mode=self.mode,dt=float(sc.world.dt),substeps=sc.world._substeps,clearance=.002)
                self.result["channel_outer_sets"]=[dict(gains=r.gains,delays=r.delays,noise=r.noise,max_holds=r.max_holds) for r in robots]
                if self.result["accepted"]:
                    self.contract=FiniteCommandContract(0,np.array(self.result.pop("plan")),radii)
        replaced=intended.clone()
        if self.contract:
            command,meta=self.contract.consume(self.step,intended[ep].numpy())
            replaced[ep]=torch.from_numpy(command).to(replaced); self.edits.append(meta)
        self.step+=1
        return self.original(replaced)


def main():
    out=HERE/"adaptive_probe"; out.mkdir(exist_ok=False)
    config=json.loads((HERE/"adaptive_probe_protocol.json").read_text(encoding="utf-8"))
    calibration=json.loads((HERE/"observer_coverage/summary.json").read_text(encoding="utf-8"))["calibration"]
    primary_path=ROOT/"results/c3mr_contact_mitigation_final_protocol_v1/protocol.json"
    primary=json.loads(primary_path.read_text(encoding="utf-8"))
    cases_path=ROOT/"results/primary_dasr_remaining_contacts_audit_v1/cases.json"
    cases=[c for c in json.loads(cases_path.read_text(encoding="utf-8")) if c["pair_contact_by_geometry"]]
    hashes={}
    for rel,expected in primary["source_sha256"].items():
        digest=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
        if digest!=expected: raise RuntimeError("Frozen source changed: "+rel)
        hashes[rel]=digest
    for p in list(HERE.glob("*.py"))+[HERE/"adaptive_probe_protocol.json",HERE/"observer_coverage/summary.json",primary_path,cases_path]:
        hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    (out/"runtime_lock.json").write_text(json.dumps(dict(protocol=config,calibration=calibration,sha256=hashes),indent=2),encoding="utf-8")
    rows=[]; torch.set_num_threads(1)
    with torch.no_grad():
        for spec in primary["actors"]:
            selected=[c for c in cases if c["actor"]==spec["label"]]
            if not selected: continue
            folder=ROOT/"results/c3mr_contact_mitigation_final_replication_v1"/spec["label"]/"proposed"
            with np.load(next(folder.glob("task_preserving*.npz"))) as a:
                actions,positions,contacts=[torch.from_numpy(a[k].copy()) for k in ("action","positions","contact")]
            with np.load(folder/"heterogeneous_execution.npz") as a:
                execution={k:a[k].copy() for k in a.files}
            env=make_environment(primary,spec)
            for step in range(max(c["first_contact_step"]-5 for c in selected)+1):
                for case in selected:
                    if step!=case["first_contact_step"]-5: continue
                    ep=case["episode"]
                    row=dict(actor=case["actor"],episode=ep,start_step=step,arms={})
                    for arm in config["arms"]:
                        branch=copy.deepcopy(env); hook=None
                        for name in ("force_noise","hold_table"):
                            if not torch.equal(getattr(branch.scenario.heterogeneous_channel,name),getattr(env.scenario.heterogeneous_channel,name)):
                                raise RuntimeError("Actual shock table changed")
                        if arm!="factual":
                            hook=Hook(branch,case,arm.replace("adaptive_",""),calibration,
                                execution["intended"][ep,:step],execution["delivered"][ep,:step])
                            branch.scenario.heterogeneous_channel.apply=hook
                        trace=[]
                        for t in range(step,step+8):
                            branch.step(list(actions[:,t].unbind(1)))
                            if arm=="factual":
                                assert_factual(branch,positions,contacts,t,spec["label"])
                                np.testing.assert_array_equal(branch.scenario.post_cbf_intended_force.numpy(),execution["intended"][:,t])
                                np.testing.assert_array_equal(branch.scenario.post_cbf_delivered_force.numpy(),execution["delivered"][:,t])
                            trace.append(contact_state(branch,ep,case["pair"]))
                        result=dict(any_contact_frames=sum(x["any_contact"] for x in trace),
                            target_contact_frames=sum(x["target_contact"] for x in trace),
                            wall_contact_frames=sum(x["wall_contact"] for x in trace),
                            minimum_target_distance_m=min(x["target_distance_m"] for x in trace),
                            final_positions=torch.stack([a.state.pos[ep] for a in branch.agents]).numpy().tolist())
                        if hook: result.update(projection=hook.result,observer=hook.observer,edits=hook.edits)
                        row["arms"][arm]=result
                    rows.append(row)
                    (out/"cases_partial.json").write_text(json.dumps(rows,indent=2,allow_nan=False),encoding="utf-8")
                    print(f"Adaptive {spec['label']} ep{ep}: "+", ".join(f"{a}={r['any_contact_frames']}({r.get('projection',{}).get('status','factual')})" for a,r in row['arms'].items()),flush=True)
                env.step(list(actions[:,step].unbind(1)))
                assert_factual(env,positions,contacts,step,spec["label"])
    summary=dict(scope=config["scope"],cases=len(rows),exact_factual_controls=True,arms={})
    for arm in config["arms"]:
        selected=[r["arms"][arm] for r in rows]
        summary["arms"][arm]=dict(accepted=sum(x.get("projection",{}).get("accepted",False) for x in selected),
            any_contact_frames=sum(x["any_contact_frames"] for x in selected),wall_contact_frames=sum(x["wall_contact_frames"] for x in selected))
    summary["limitations"]=config["limitations"]
    for name,value in (("cases.json",rows),("summary.json",summary)):
        (out/name).write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__": main()
