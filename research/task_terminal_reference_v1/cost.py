"""Ordinary exact-task terminal loss on the frozen approximate model."""
import torch
from research.mppi_execution_reference_v1.model import RolloutModel
from tcfm_mappo.reference_benchmark import all_permutations


def task_distance(centered, template, permutations=None):
    if centered.ndim!=3 or centered.shape[1:]!=(5,2) or template.shape!=centered.shape:
        raise ValueError('Matched batch of five planar points required')
    if permutations is None:
        permutations=all_permutations(5,centered.device)
    values=torch.linalg.vector_norm(centered[:,permutations,:]-template[:,None],dim=-1).mean(-1)
    return values.amin(-1)


def task_terminal_cost(model,state,action,t):
    original=RolloutModel.raw_cost(model,state,action,t)
    if t!=model.H-1:
        return original
    p=state[:,:10].reshape(-1,5,2)
    centered=p-p.mean(1,keepdim=True)
    fixed=(centered-model.slots).square().sum(-1).mean(-1)
    angle=model.angles[:,t+1,0]
    c,s=torch.cos(angle)[:,None],torch.sin(angle)[:,None]
    local=torch.stack((centered[...,0]*c+centered[...,1]*s,
                       -centered[...,0]*s+centered[...,1]*c),dim=-1)
    template=model.expand(model.context['task_template'])
    exact=task_distance(local,template)
    replacement=torch.relu(exact-.16).square()
    return original-10*fixed+10*replacement
