import copy
import numpy as np
import torch
import pytest
from types import SimpleNamespace

from research.mppi_execution_reference_v1.model import RolloutModel
from research.mppi_execution_reference_v1.controller import Controller,MPPIConfig
from research.mppi_execution_reference_v1.adapter import MppiProposal
from tcfm_mappo.heterogeneous_execution import HeterogeneousActuationChannel,FAULT_CONDITIONS
from research.source_native_semantics_v1.boundary_followup import clamped_endpoint


def context(environments=2,horizon=3):
    p=np.zeros((environments,5,2),np.float32)
    p[...,0]=np.linspace(-1,1,5)
    centers=np.zeros((environments,horizon+1,4,2),np.float32)
    centers[:,:,0]=[10,0];centers[:,:,1]=[-10,0]
    centers[:,:,2]=[0,3];centers[:,:,3]=[0,-3]
    return dict(positions=p,velocities=np.zeros_like(p),queue=np.zeros((environments,5,3,2),np.float32),
                cache=np.zeros_like(p),gains=np.full((environments,5),.4),delays=np.full((environments,5),3),
                target=np.tile([1.,0.],(environments,1)),slots=p.copy(),nominal=np.full_like(p,.1),
                hold_probability=np.full((environments,5),.15),sigma=np.full((environments,5),.04),
                wall_centers=centers,wall_angles=np.zeros((environments,horizon+1,4),np.float32))


def test_native_channel_and_free_motion_mapping():
    e,h=2,6;c=context(e,h);model=RolloutModel(e,1,1,h,'cpu')
    source=HeterogeneousActuationChannel(FAULT_CONDITIONS['dual_mixed'],h,e,5,seed=91733)
    c['gains']=source.base_gains.numpy();c['delays']=source.base_delays.numpy()
    state=model.prepare(c)
    model.held=source.hold_table.clone();model.noise=source.force_noise.clone()
    generator=torch.Generator().manual_seed(91734)
    commands=torch.rand(h,e,5,2,generator=generator)*2-1
    p,v=c['positions'].copy(),c['velocities'].copy()
    for t in range(h):
        force,_=source.apply(commands[t])
        state=model.dynamics(state,commands[t].reshape(e,10),t)
        np.testing.assert_allclose(model.last_force.numpy(),force.numpy(),atol=1e-7,rtol=0)
        p,v=clamped_endpoint(p,v,force.numpy())
        np.testing.assert_allclose(state[:,:10].numpy().reshape(e,5,2),p,atol=3e-7,rtol=0)
        np.testing.assert_allclose(state[:,10:20].numpy().reshape(e,5,2),v,atol=1e-7,rtol=0)


def test_hold_suppresses_new_noise():
    model=RolloutModel(1,1,1,1,'cpu');c=context(1,1);c['cache'][:]=[.3,-.2]
    state=model.prepare(c);model.held.fill_(True)
    a=model.dynamics(state,torch.ones(1,10),0)
    model.noise.fill_(.9)
    b=model.dynamics(state,-torch.ones(1,10),0)
    np.testing.assert_array_equal(a[:,50:60].numpy(),b[:,50:60].numpy())


def test_no_early_actuation_before_known_delay():
    model=RolloutModel(1,1,1,1,'cpu');c=context(1,1);c['sigma'][:]=0;c['hold_probability'][:]=0
    state=model.prepare(c)
    model.dynamics(state,torch.ones(1,10),0)
    assert torch.count_nonzero(model.last_force)==0


def test_raw_cost_geometry_clear_case():
    model=RolloutModel(1,1,1,1,'cpu');c=context(1,1);c['velocities'][:]=0;c['nominal'][:]=0
    c['gains'][:]=1;c['delays'][:]=0;c['hold_probability'][:]=0;c['sigma'][:]=0
    state=model.prepare(c);out=model.dynamics(state,torch.zeros(1,10),0)
    # At the last step the center is0, target x1, and relative slots already match.
    assert abs(float(model.raw_cost(out,torch.zeros(1,10),0))-24)<1e-5


def test_model_scenarios_share_k_but_not_mc_or_world():
    model=RolloutModel(2,3,4,2,'cpu');model.prepare(context(2,2))
    noise=model.noise.reshape(2,2,3,4,5,2)
    assert torch.equal(noise[:,:,:,0],noise[:,:,:,1])
    assert not torch.equal(noise[:,0,0],noise[:,1,0])
    assert not torch.equal(noise[:,:,0],noise[:,:,1])


def test_controller_cpu_rng_isolation_and_mc_equality():
    before=torch.get_rng_state().clone()
    ctrl=Controller(2,MPPIConfig(3,16,3),device='cpu')
    action,spread=ctrl.command(context(2,3))
    assert torch.equal(before,torch.get_rng_state())
    assert spread==0 and np.isfinite(action).all() and np.abs(action).max()<=1


def test_world_costs_and_updates_not_mixed():
    first=context(2,3);second=copy.deepcopy(first);second['target'][0]=[-2.,2.]
    a=Controller(2,MPPIConfig(3,16,3),device='cpu').command(first)[0]
    b=Controller(2,MPPIConfig(3,16,3),device='cpu').command(second)[0]
    np.testing.assert_array_equal(a[1],b[1])


def test_forks_receive_original_delegate_only():
    wrapper=object.__new__(MppiProposal)
    wrapper.delegate={'kind':'original_joint_adapter'}
    result=copy.deepcopy(wrapper)
    assert type(result) is dict and result==wrapper.delegate and result is not wrapper.delegate


def test_runtime_mode_guard_rejects_mutated_oracle_before_reading_motion():
    wrapper=object.__new__(MppiProposal)
    wrapper.scenario=SimpleNamespace(compensation_mode='oracle')
    with pytest.raises(ValueError,match='causal estimated'):
        wrapper(torch.zeros(1,5,2))


def test_constructor_uses_returned_world_before_scenario_world_is_assigned():
    world=SimpleNamespace(batch_dim=2,_substeps=3,dt=.1,x_semidim=3,y_semidim=3,
        _drag=.25,agents=[SimpleNamespace(drag=None,mass=1,max_speed=.8) for _ in range(5)])
    scenario=SimpleNamespace(compensation_mode='nominal')
    wrapper=MppiProposal(scenario,lambda x:x,False,world)
    assert wrapper.E==2 and wrapper.controller is None and not hasattr(scenario,'world')


def test_gpu_rng_isolation_and_finite_actions():
    assert torch.cuda.is_available(),'This experiment requires actual CUDA'
    cpu=torch.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone()
    ctrl=Controller(2,MPPIConfig(3,16,3),device='cuda:0')
    action,spread=ctrl.command(context(2,3))
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
    assert spread==0 and np.isfinite(action).all()


def test_cpu_gpu_transition_with_identical_shocks():
    c=context(2,2)
    models=[RolloutModel(2,1,1,2,device) for device in ('cpu','cuda:0')]
    states=[m.prepare(c) for m in models]
    held=models[0].held.clone();noise=models[0].noise.clone()
    for index,m in enumerate(models):m.held=held.to(m.device);m.noise=noise.to(m.device)
    action=torch.linspace(-.8,.8,20).reshape(2,10)
    for t in range(2):
        states=[m.dynamics(s,action.to(m.device),t) for m,s in zip(models,states)]
        np.testing.assert_allclose(states[0].numpy(),states[1].cpu().numpy(),atol=1e-6,rtol=0)
