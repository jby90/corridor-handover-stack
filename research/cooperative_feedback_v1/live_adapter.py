"""Causal scheduled-plan adapter for real actor/CMR closed-loop diagnostics."""

import copy
from dataclasses import asdict
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(HERE.parent/"censored_refresh_cs_v1"),str(HERE.parent/"continuation_regression_v1")]
from observer import fleet_confidence
from run_combined import state_with_cs
from controller import assert_transmitted_bookkeeping
from filter import Robot
from tcfm_mappo.joint_queue_execution import measured_future_walls
from vmas.simulator.utils import LINE_MIN_DIST
from solve import solve


class Passthrough:
    def __init__(self,original):self.original=original
    def __call__(self,intended):return self.original(intended)


def current_state(env,episode,proposed):
    sc=env.scenario; step=sc.heterogeneous_channel.step_index
    sent=np.array([x["intended"][episode].numpy() for x in sc.heterogeneous_trace])
    delivered=np.array([x["delivered"][episode].numpy() for x in sc.heterogeneous_trace])
    observed=fleet_confidence(sent,delivered,step)
    if not observed["consistent"]:
        return None,observed
    robots=[]
    for i,a in enumerate(env.agents):
        history=np.array([x[episode,i].numpy() for x in sc.heterogeneous_channel.command_history])
        robots.append(Robot(a.state.pos[episode].numpy().astype(float),a.state.vel[episode].numpy().astype(float),
            history,sc.heterogeneous_channel.previous_delivered[episode,i].numpy().astype(float),
            (.4,1.),(0,1,2,3),a.mass,a.drag if a.drag is not None else sc.world._drag,
            .18980672078776173,max_holds=6,initial_age=0))
    gains,delays=sc._compensation_parameters()
    reference=np.tile(proposed[None],(8,1,1));radii=np.full_like(reference,.03);radii[0]=0.
    state=dict(robots=[asdict(r) for r in robots],reference=reference,radii=radii,
        estimated_gains=gains[episode].numpy(),estimated_delays=delays[episode].numpy(),
        walls=measured_future_walls(sc,episode,8),radius=sc.agent_radius,wall_padding=LINE_MIN_DIST,
        max_speeds=[a.max_speed for a in env.agents],dt=float(sc.world.dt),substeps=sc.world._substeps,clearance=.002)
    return state_with_cs(state,observed),observed


class LiveAdapter:
    def __init__(self,env,schedule):
        self.env,self.schedule=env,schedule
        self.original=env.scenario.heterogeneous_channel.apply
        self.active,self.events,self.trace={},{},[]

    def __deepcopy__(self,memo):
        # Keep the frozen CMR forecast controller unchanged. Its cloned channel
        # has the existing declared mean-noise configuration, never future shocks.
        return Passthrough(copy.deepcopy(self.original,memo))

    def __call__(self,intended):
        step=self.env.scenario.heterogeneous_channel.step_index
        if step:
            assert_transmitted_bookkeeping(self.env.scenario)
        for ep in self.schedule.get(step,[]):
            proposed=intended[ep].numpy().astype(float).copy()
            state,observed=current_state(self.env,ep,proposed)
            if state is None:
                result=dict(accepted=False,status="causal_observer_inconsistent")
            else:
                result=solve(state,"cooperative")
            self.events[f"{ep}:{step}"]=dict(episode=ep,step=step,result=result,
                observer=observed)
            if result["accepted"]:
                self.active[ep]=(step,state,result)
            print(f"Live plan ep{ep} step{step}: {result['accepted']} {result['status']}",flush=True)
        for ep,(start,state,result) in self.active.items():
            t=step-start
            if not 0<=t<8:continue
            proposed=intended[ep].numpy().astype(float).copy()
            p=torch.stack([a.state.pos[ep] for a in self.env.agents]).numpy().astype(float)
            v=torch.stack([a.state.vel[ep] for a in self.env.agents]).numpy().astype(float)
            error=p-np.asarray(result["anchor_positions"])[t]
            ve=v-np.asarray(result["anchor_velocities"])[t]
            correction=np.zeros_like(p);w=np.asarray(result["weights"])
            for i in range(len(p)):
                if i not in result["uncertain"]:
                    correction[i]=-result["kp"]*error[i]-result["kv"]*ve[i]
                    for a,j in enumerate(result["uncertain"]):
                        correction[i]+=w[i,a]*(result["kp"]*error[j]+result["kv"]*ve[j])
            bias,radius=np.asarray(result["plan"])[t],np.asarray(state["radii"])[t]
            raw=np.clip(proposed,bias-radius,bias+radius)+correction
            command=np.clip(raw,-1,1)
            intended[ep].copy_(torch.as_tensor(command,dtype=intended.dtype))
            self.trace.append(dict(episode=ep,step=step,expiry=start+8,
                clipping=float(np.max(np.abs(command-raw))),squared_edit=float(np.sum((command-proposed)**2))))
        return self.original(intended)
