"""Standard projected Adam refinement; only controls, no learned weights."""
import random
import numpy as np
import torch
from research.mppi_open_calibration_v1.controller import Controller as SamplingController
from research.mppi_solver_diagnostic_v1.model import reduced,rollout


class Controller(SamplingController):
    def __init__(self,*args,prior=0.,steps=8,lr=.05,**kwargs):
        super().__init__(*args,**kwargs)
        self.prior,self.steps,self.lr=prior,steps,lr
        self.refinements=[]

    def command(self,context):
        e,m,h=self.E,self.config.replicas,self.config.horizon
        with torch.no_grad():
            if self.started:before=self.optimizer.U.detach().clone()
            else:
                nominal=torch.as_tensor(context['nominal'],device=self.device,dtype=torch.float32).reshape(e,10)
                before=nominal.repeat_interleave(m,0)[:,None].repeat(1,h,1)
            shifted=torch.roll(before,-1,dims=1);shifted[:,-1]=self.optimizer.u_init
            answer=super().command(context)
            if self.steps==0:return answer
            original=self.optimizer.U.reshape(e,m,h,5,2)[:,0].detach().clamp(-1,1).clone()
            model,state=reduced(self.model)
            proposal_cost=rollout(model,state,original,self.prior).detach()
            assert torch.isfinite(proposal_cost).all()
            best=original.clone();best_cost=proposal_cost.clone()
            choice=torch.zeros(e,dtype=torch.long,device=self.device)
            starts=[shifted.reshape(e,m,h,5,2)[:,0].clamp(-1,1),
                model.context['nominal'][:,None].expand(-1,h,-1,-1).clamp(-1,1),torch.zeros_like(best)]
            for index,plan in enumerate(starts,1):
                value=rollout(model,state,plan,self.prior)
                if not torch.isfinite(value).all():raise FloatingPointError('Nonfinite start objective')
                tolerance=torch.maximum(torch.full_like(value,1e-6),best_cost.abs()*1e-6)
                improve=value<best_cost-tolerance
                best=torch.where(improve[:,None,None,None],plan,best)
                best_cost=torch.where(improve,value,best_cost);choice=torch.where(improve,index,choice)
            start_cost=best_cost.clone()
        python_state=random.getstate();numpy_state=np.random.get_state()
        devices=[self.device.index or 0] if self.device.type=='cuda' else []
        updates=torch.zeros(e,dtype=torch.long,device=self.device)
        try:
            with torch.random.fork_rng(devices=devices),torch.enable_grad():
                variable=torch.nn.Parameter(best.clone())
                optimizer=torch.optim.Adam([variable],lr=self.lr,betas=(.9,.999),eps=1e-8,
                    weight_decay=0,foreach=False,fused=False)
                for _ in range(self.steps):
                    optimizer.zero_grad(set_to_none=True)
                    objective=rollout(model,state,variable,self.prior)
                    objective.sum().backward()
                    if variable.grad is None or not torch.isfinite(variable.grad).all():
                        raise FloatingPointError('Nonfinite refinement gradient')
                    optimizer.step()
                    with torch.no_grad():
                        variable.clamp_(-1,1)
                        value=rollout(model,state,variable,self.prior)
                        if not torch.isfinite(value).all():raise FloatingPointError('Nonfinite refinement objective')
                        tolerance=torch.maximum(torch.full_like(value,1e-6),best_cost.abs()*1e-6)
                        improve=value<best_cost-tolerance
                        best=torch.where(improve[:,None,None,None],variable.detach(),best)
                        best_cost=torch.where(improve,value,best_cost);updates+=improve.long()
        finally:
            random.setstate(python_state);np.random.set_state(numpy_state)
        with torch.no_grad():
            checked=rollout(model,state,best,self.prior)
            tolerance=torch.maximum(torch.full_like(checked,1e-6),proposal_cost.abs()*1e-6)
            if (checked>proposal_cost+tolerance).any():raise RuntimeError('Forecast objective guard failed')
            if not torch.isfinite(best).all() or float(best.abs().max())>1.:raise RuntimeError('Invalid selected plan')
            self.optimizer.U=best.detach().reshape(e,h,10).repeat_interleave(m,0).clone()
            self.refinements.append(dict(proposal_cost=proposal_cost.cpu().numpy().copy(),
                initial_best_cost=start_cost.cpu().numpy().copy(),selected_cost=checked.cpu().numpy().copy(),
                initial_choice=choice.cpu().numpy().copy(),accepted_steps=updates.cpu().numpy().copy(),
                first_command_delta=torch.linalg.vector_norm(best[:,0]-original[:,0],dim=(-1,-2)).cpu().numpy().copy()))
            return best[:,0].cpu().numpy().copy(),0.
