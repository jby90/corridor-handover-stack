"""Two ordinary terminal losses selected by a public current exit predicate."""
import torch
from research.mppi_execution_reference_v1.model import RolloutModel
from research.task_terminal_reference_v1.cost import task_distance


def task_terminal_cost(model,state,action,t):
    base=RolloutModel.raw_cost(model,state,action,t)
    if t!=model.H-1:
        return base
    gate=model.expand(model.context['task_gate']).bool()
    deadzone=model.expand(model.context['task_deadzone'])
    p=state[:,:10].reshape(-1,5,2)
    centered=p-p.mean(1,keepdim=True)
    fixed=(centered-model.slots).square().sum(-1).mean(-1)
    angle=model.angles[:,t+1,0]
    c,s=torch.cos(angle)[:,None],torch.sin(angle)[:,None]
    local=torch.stack((centered[...,0]*c+centered[...,1]*s,
                       -centered[...,0]*s+centered[...,1]*c),dim=-1)
    exact=task_distance(local,model.expand(model.context['task_template']))
    modified=base-10*fixed+10*torch.relu(exact-.16*deadzone).square()
    return torch.where(gate,modified,base)
