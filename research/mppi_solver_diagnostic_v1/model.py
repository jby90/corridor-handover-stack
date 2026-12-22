"""Reuse frozen equations; no new physics, policy, or optimization algorithm."""
import torch
from research.mppi_execution_reference_v1.model import RolloutModel

KEYS=('positions','velocities','queue','cache','gains','delays','target','slots','nominal',
      'hold_probability','sigma','wall_centers','wall_angles')
ATTRS=('g','d','target','slots','nominal','centers','angles')


def initial(context):
    e=len(context['positions'])
    return torch.cat((context['positions'].reshape(e,10),context['velocities'].reshape(e,10),
        context['queue'].reshape(e,30),context['cache'].reshape(e,10)),dim=-1)


def reduced(source):
    e,m,k,h=source.E,source.M,source.K,source.H
    model=RolloutModel(e,m,1,h,source.device);model.context=source.context
    for name in ATTRS:
        value=getattr(source,name)
        setattr(model,name,value.reshape(e,m,k,*value.shape[1:])[:,:,0].reshape(e*m,*value.shape[1:]).contiguous())
    model.held=source.held.reshape(h,e,m,k,5)[:,:,:,0].reshape(h,e*m,5).contiguous()
    model.noise=source.noise.reshape(h,e,m,k,5,2)[:,:,:,0].reshape(h,e*m,5,2).contiguous()
    return model,initial(source.context).repeat_interleave(m,0)


def from_payload(payload,device='cpu',double=False):
    context={key:payload[key] for key in KEYS}
    h=payload['held'].shape[1];m=payload['held'].shape[2];e=len(context['positions'])
    model=RolloutModel(e,m,1,h,device)
    devices=[torch.device(device).index or 0] if torch.device(device).type=='cuda' else []
    with torch.random.fork_rng(devices=devices):state=model.prepare(context)
    model.held=torch.as_tensor(payload['held'],device=device,dtype=torch.bool).transpose(0,1).reshape(h,e*m,5)
    model.noise=torch.as_tensor(payload['noise'],device=device,dtype=torch.float32).transpose(0,1).reshape(h,e*m,5,2)
    if double:
        state=state.double()
        for name in ATTRS:
            value=getattr(model,name)
            if value.is_floating_point():setattr(model,name,value.double())
        model.half=model.half.double();model.noise=model.noise.double()
        model.context={k:v.double() if v.is_floating_point() else v for k,v in model.context.items()}
    return model,state


def rollout(model,state,plan,prior=0.,components=False):
    assert model.K==1
    e,m,h=model.E,model.M,model.H
    total=torch.zeros(e,dtype=state.dtype,device=state.device)
    parts={name:torch.zeros_like(total) for name in ('goal','shape','nominal_tracking','clearance')}
    for t in range(h):
        action=plan[:,t].reshape(e,10).repeat_interleave(m,0)
        state=model.dynamics(state,action,t)
        cost=model.raw_cost(state,action,t)
        total=total+cost.reshape(e,m).mean(1)
        if components:
            p=state[:,:10].reshape(e*m,5,2);center=p.mean(1)
            goal=(4+(20 if t==h-1 else 0))*(center-model.target).square().sum(-1)
            shape=(8+(10 if t==h-1 else 0))*((p-center[:,None])-model.slots).square().sum(-1).mean(-1)
            tracking=.05*(action-model.nominal).square().sum(-1)
            for name,value in (('goal',goal),('shape',shape),('nominal_tracking',tracking),('clearance',cost-goal-shape-tracking)):
                parts[name]=parts[name]+value.reshape(e,m).mean(1)
    regularization=prior*plan.square().sum((1,2,3));total=total+regularization
    if not components:return total
    p=state[:,:10].reshape(e,m,5,2);center=p.mean(2)
    return total,dict(**parts,control_prior=regularization,
        terminal_goal_error=torch.linalg.vector_norm(center-model.target.reshape(e,m,2),dim=-1).mean(1),
        terminal_shape_RMS=torch.sqrt(((p-center[:,:,None])-model.slots.reshape(e,m,5,2)).square().sum(-1).mean((1,2))))
