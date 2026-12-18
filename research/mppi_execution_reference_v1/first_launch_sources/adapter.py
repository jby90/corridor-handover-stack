"""Root-only MPPI proposal before unchanged final QP, using motion-only history."""
import copy
import time
import numpy as np
import torch
from vmas.simulator.utils import LINE_MIN_DIST
from tcfm_mappo.joint_queue_execution import measured_future_walls
from research.motion_observation_contract_v1.observer import interaction_free_gate,last_force_box
from research.mppi_execution_reference_v1.controller import Controller


class MppiProposal:
    def __init__(self,scenario,delegate,enabled):
        self.scenario,self.delegate,self.enabled=scenario,delegate,bool(enabled)
        self.calls,self.records=0,[]
        self.E=scenario.world.batch_dim
        if len(scenario.world.agents)!=5 or scenario.world._substeps!=3 or abs(float(scenario.world.dt)-.1)>1e-12:
            raise ValueError('Only original five-robot dt/substep model supported')
        if scenario.world.x_semidim!=3 or scenario.world.y_semidim!=3:
            raise ValueError('Unexpected world-coordinate bounds')
        if getattr(scenario,'compensation_mode',None)=='oracle':
            raise ValueError('True actuator parameters are not allowed')
        for agent in scenario.world.agents:
            drag=agent.drag if agent.drag is not None else scenario.world._drag
            if agent.mass!=1 or abs(drag-.25)>1e-12 or agent.max_speed!=.8:
                raise ValueError('Unsupported physical prediction parameters')
        self.healthy_possible=np.ones((self.E,5),bool)
        self.previous_velocity,self.previous_sent,self.previous_free=None,None,None
        self.sent=[]
        self.controller=Controller(self.E) if enabled else None
        self.device_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable'

    def __deepcopy__(self,memo):
        # Hypothetical CMR forks use the original final projection, not root MPC.
        return copy.deepcopy(self.delegate,memo)

    def __call__(self,intended):
        begin=time.perf_counter();sc=self.scenario
        if getattr(sc,'compensation_mode',None)!='estimated':
            raise ValueError('Fixed reference requires causal estimated compensation at every root call')
        p=torch.stack([a.state.pos for a in sc.world.agents],1).numpy().copy()
        v=torch.stack([a.state.vel for a in sc.world.agents],1).numpy().copy()
        nominal=intended.detach().numpy().copy()
        if self.previous_velocity is None:
            lower=np.zeros_like(p);upper=np.zeros_like(p)
        else:
            box=last_force_box(self.previous_velocity,v,self.previous_free,np.ones(5),np.full(5,.25),np.full(5,.8),dt=.1)
            lower,upper=box['lower'],box['upper']
            invalid=box['inconsistent']
            lower[invalid],upper[invalid]=-1.,1.
            self.healthy_possible &= ((lower<=self.previous_sent)&(upper>=self.previous_sent)).all(-1)
        required=(~self.healthy_possible).sum(-1)
        if (required>2).any():raise RuntimeError('Public healthy-role premise contradicted; no reset')
        known=(required==2)[:,None]&self.healthy_possible
        gains,delays=sc._compensation_parameters()
        gains=gains.detach().numpy().copy();delays=delays.detach().numpy().copy()
        walls=[measured_future_walls(sc,e,13) for e in range(self.E)]
        centers=np.array([[w['centers'] for w in row] for row in walls]).transpose(0,2,1,3)
        angles=np.array([[w['angles'] for w in row] for row in walls]).transpose(0,2,1)
        free=np.zeros((self.E,5),bool)
        for e in range(self.E):
            now=[dict(w,centers=w['centers'][:1],angles=w['angles'][:1]) for w in walls[e]]
            free[e],_=interaction_free_gate(p[e],v[e],now,np.ones(5),np.full(5,.25),np.full(5,.8),
                                           radius=.07,padding=LINE_MIN_DIST,dt=.1,substeps=3)
        queue=np.stack(([np.zeros_like(nominal)]*max(0,3-len(self.sent))+self.sent[-3:]),axis=2)
        proposed=nominal.copy();spread=0.
        if self.enabled:
            ids=torch.arange(self.E,device=sc.stage.device)
            context=dict(positions=p,velocities=v,queue=queue,cache=(lower+upper)/2,
                gains=gains,delays=delays,nominal=nominal,hold_probability=np.where(known,0.,.15),
                sigma=np.where(known,0.,.04),wall_centers=centers,wall_angles=angles,
                target=sc.waypoint_positions[ids,sc.stage].detach().numpy(),
                slots=sc.current_assigned_slots.detach().numpy())
            proposed,spread=self.controller.command(context)
            intended.copy_(torch.as_tensor(proposed,dtype=intended.dtype,device=intended.device))
        result=self.delegate(intended)
        final=intended.detach().numpy().copy()
        self.records.append(dict(frame=np.full(self.E,self.calls),policy=np.full(self.E,int(self.enabled)),
            nominal=nominal,proposed=proposed,final=final,known_healthy=known,
            cache_lower=lower,cache_upper=upper,gains=gains,delays=delays,
            elapsed_seconds=np.full(self.E,time.perf_counter()-begin),meanMCplan_spread=np.full(self.E,spread)))
        self.previous_velocity=v.copy();self.previous_sent=final.copy();self.previous_free=free.copy()
        self.sent.append(final.copy());self.sent=self.sent[-3:]
        self.calls+=1
        return result
