import copy
import ast
from pathlib import Path
import numpy as np
import torch
from research.mppi_execution_reference_v1.test_model import context
from research.mppi_open_calibration_v1.controller import Config
from research.gradient_mpc_reference_v1.controller import Controller as Raw
from research.task_terminal_reference_v1.controller import Controller as Ungated
from research.mppi_execution_reference_v1.model import RolloutModel
from research.exit_gated_task_reference_v1.controller import Controller
from research.exit_gated_task_reference_v1.gate import exit_gate,EXIT_THRESHOLD
from research.exit_gated_task_reference_v1.cost import task_terminal_cost
from research.task_terminal_reference_v1.cost import task_distance

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def same(a,b):
    if isinstance(a,torch.Tensor):a=a.detach().cpu().numpy()
    if isinstance(b,torch.Tensor):b=b.detach().cpu().numpy()
    assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


def enriched(e=3,h=4,gate=False,deadzone=1.):
    c=context(e,h)
    c.update(gains=np.full((e,5),.7),delays=np.zeros((e,5),dtype=int),
             sigma=np.zeros((e,5)),hold_probability=np.zeros((e,5)),
             task_template=np.zeros((e,5,2),np.float32),
             task_gate=np.full(e,gate,dtype=bool),task_deadzone=np.full(e,deadzone,np.float32))
    return c


def test_gate_strict_boundary_current_geometry_and_no_latch():
    c=context(3,4)
    c['wall_centers'][:,:,0]=[0,1.7];c['wall_centers'][:,:,1]=[0,-1.7]
    c['positions'][:]=0
    c['positions']=c['positions'].astype(float)
    c['positions'][...,0]=np.array([EXIT_THRESHOLD-1e-6,EXIT_THRESHOLD,EXIT_THRESHOLD+1e-6])[:,None]
    gate,_=exit_gate(c)
    assert np.array_equal(gate,[False,False,True])
    c['positions'][2,:,0]=0
    assert not exit_gate(c)[0][2]
    c['positions'][2,:,0]=1
    assert exit_gate(c)[0][2]


def test_gate_uses_no_future_wall_prediction_and_is_rigid_transform_invariant():
    c=context(2,4)
    c['wall_centers'][:,:,0]=[0,1.7];c['wall_centers'][:,:,1]=[0,-1.7]
    c['positions'][:]=[1,0]
    first=exit_gate(c)[0]
    changed=copy.deepcopy(c)
    changed['wall_centers'][:,1:]=999;changed['wall_angles'][:,1:]=4.5
    same(first,exit_gate(changed)[0])
    c['positions'][:]=[2,4]
    c['wall_centers'][:,:,0]=[.3,3];c['wall_centers'][:,:,1]=[3.7,3]
    c['wall_angles'][:,:,:2]=np.pi/2
    same(first,exit_gate(c)[0])


def test_generated_command_ast_is_exactly_the_frozen_sequence():
    def command(path):
        t=ast.parse(path.read_text(encoding='utf-8'))
        cls=next(n for n in t.body if isinstance(n,ast.ClassDef) and n.name=='Controller')
        return ast.dump(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='command'),include_attributes=False)
    assert command(HERE/'controller.py')==command(ROOT/'research/task_terminal_reference_v1/controller.py')


def test_all_gates_off_two_cuda_calls_match_raw_bytewise():
    cfg=Config(horizon=4,samples=16,replicas=2,temperature=.01)
    for deadzone in (0.,1.):
        a=Controller(3,cfg);b=Raw(3,cfg)
        c=enriched(deadzone=deadzone)
        for _ in range(2):
            same(a.command(c)[0],b.command(c)[0]);same(a.optimizer.U,b.optimizer.U);same(a.rng,b.rng)
            for key in a.refinements[-1]:same(a.refinements[-1][key],b.refinements[-1][key])


def test_mixed_gates_preserve_inactive_worlds_bytewise():
    cfg=Config(horizon=4,samples=16,replicas=2,temperature=.01)
    c=enriched();c['task_gate'][1]=True
    a=Controller(3,cfg);b=Raw(3,cfg)
    for _ in range(2):
        x=a.command(c)[0];y=b.command(c)[0]
        same(x[[0,2]],y[[0,2]])
        same(a.optimizer.U.reshape(3,2,4,5,2)[[0,2]],b.optimizer.U.reshape(3,2,4,5,2)[[0,2]])
        for key in a.refinements[-1]:same(a.refinements[-1][key][[0,2]],b.refinements[-1][key][[0,2]])
    assert not np.array_equal(x[1],y[1]),'Probe must actually change the active world'


def test_all_open_hinge_matches_previous_terminal_controller():
    cfg=Config(horizon=4,samples=16,replicas=2,temperature=.01)
    a=Controller(3,cfg);b=Ungated(3,cfg)
    c=enriched(gate=True)
    for _ in range(2):
        same(a.command(c)[0],b.command(c)[0]);same(a.optimizer.U,b.optimizer.U);same(a.rng,b.rng)


def test_exact_terminal_formula_and_nonterminal_identity():
    model=RolloutModel(3,2,1,4,'cpu')
    c=enriched(gate=True,deadzone=0.)
    state=model.prepare(c);u=torch.zeros(6,10)
    for t in range(4):
        state=model.dynamics(state,u,t)
        base=RolloutModel.raw_cost(model,state,u,t)
        if t<3:
            same(task_terminal_cost(model,state,u,t),base)
        else:
            p=state[:,:10].reshape(6,5,2);p=p-p.mean(1,keepdim=True)
            fixed=(p-model.slots).square().sum(-1).mean(-1)
            exact=task_distance(p,model.expand(model.context['task_template']))
            same(task_terminal_cost(model,state,u,t),base-10*fixed+10*exact.square())


def test_closed_gate_does_not_change_controller_global_rng():
    cfg=Config(horizon=4,samples=16,replicas=2,temperature=.01)
    cpu=torch.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone()
    action,_=Controller(3,cfg).command(enriched())
    assert np.isfinite(action).all()
    same(cpu,torch.get_rng_state());same(gpu,torch.cuda.get_rng_state())
