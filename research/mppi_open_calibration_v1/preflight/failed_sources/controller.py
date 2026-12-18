"""Pinned upstream MPPI, with passive update/weight diagnostics only."""
from dataclasses import dataclass
import numpy as np
import torch
from research.mppi_execution_reference_v1.controller import Controller as FrozenController,MPPI_Batched
from research.mppi_execution_reference_v1.model import RolloutModel


@dataclass(frozen=True)
class Config:
    horizon:int=12
    samples:int=128
    replicas:int=4
    seed:int=917501
    temperature:float=1.


class Controller(FrozenController):
    def __init__(self,environments,config=Config(),device='cuda:0',instrument=True,known_healthy=False):
        self.E,self.config=environments,config
        self.device=torch.device(device)
        self.model=RolloutModel(environments,config.replicas,config.samples,config.horizon,self.device)
        self.rng=torch.Generator(device=self.device).manual_seed(config.seed).get_state()
        self.started=False
        self.known_healthy=known_healthy
        self.diagnostics=[]
        self.capture=None
        with self.isolated_rng():
            self.optimizer=MPPI_Batched(self.model.dynamics,self.model.cost,60,
                torch.eye(10,device=self.device)*.04,num_envs=environments*config.replicas,
                num_samples=config.samples,horizon=config.horizon,device=str(self.device),
                lambda_=config.temperature,u_min=-torch.ones(10,device=self.device),
                u_max=torch.ones(10,device=self.device),step_dependent_dynamics=True)
        if instrument:
            original=self.optimizer._running_cost_fn
            def recorded(state,u,t):
                cost=original(state,u,t)
                if self.capture is not None:
                    self.capture.append((u.detach().clone(),cost.detach().clone()))
                return cost
            self.optimizer._running_cost_fn=recorded
        self.instrument=instrument

    @torch.no_grad()
    def command(self,context):
        if self.known_healthy:
            context=dict(context,hold_probability=np.zeros_like(context['hold_probability']),
                         sigma=np.zeros_like(context['sigma']))
        if not self.started:
            nominal=torch.as_tensor(context['nominal'],device=self.device,dtype=torch.float32).reshape(self.E,10)
            before=nominal.repeat_interleave(self.config.replicas,0)[:,None].repeat(1,self.config.horizon,1)
        else:before=self.optimizer.U.detach().clone()
        shifted=torch.roll(before,-1,dims=1);shifted[:,-1]=self.optimizer.u_init
        self.capture=[] if self.instrument else None
        result=super().command(context)
        if self.instrument:
            assert len(self.capture)==self.config.horizon
            n,k=self.E*self.config.replicas,self.config.samples
            action=torch.stack([r[0].reshape(n,k,10) for r in self.capture],dim=2)
            state_cost=torch.zeros((n,k),device=self.device)
            for _,cost in self.capture:state_cost=state_cost+cost.reshape(n,k)
            noise=action-shifted[:,None]
            importance=(shifted[:,None]*self.optimizer._compute_action_cost(noise)).sum((2,3))
            total=state_cost+importance
            weights=torch.softmax(-(total-total.min(1,keepdim=True).values)/self.config.temperature,dim=1)
            reconstructed=shifted+torch.einsum('nk,nktd->ntd',weights,noise)
            error=(reconstructed-self.optimizer.U).abs().max()
            if float(error)>1e-5:raise RuntimeError('Passive weight reconstruction disagrees with upstream update')
            ess=1/weights.square().sum(1)
            row=dict(ess=float(ess.mean()),minimum_ess=float(ess.min()),
                maximum_weight=float(weights.max()),state_cost_std=float(state_cost.std(1).mean()),
                importance_cost_std=float(importance.std(1).mean()),
                normalized_state_cost_std=float((state_cost/self.config.temperature).std(1).mean()),
                normalized_importance_cost_std=float((importance/self.config.temperature).std(1).mean()),
                update_reconstruction_error=float(error),
                nominal_plan_mean_abs=float(shifted.abs().mean()),updated_plan_mean_abs=float(self.optimizer.U.abs().mean()))
            self.diagnostics.append(row)
        self.capture=None
        return result
