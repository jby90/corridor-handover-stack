import copy
import random
import numpy as np
import torch
from research.gradient_mpc_reference_v1.controller import Controller
from research.mppi_open_calibration_v1.controller import Controller as Original,Config
from research.mppi_execution_reference_v1.test_model import context


def test_zero_steps_are_exact_original_controller():
    config=Config(horizon=3,samples=16,replicas=2,temperature=.01)
    a=Controller(2,config,steps=0);b=Original(2,config)
    for _ in range(2):np.testing.assert_array_equal(a.command(context(2,3))[0],b.command(context(2,3))[0])


def test_forecast_guard_bounds_and_consistent_MC_warm_start():
    config=Config(horizon=3,samples=16,replicas=2,temperature=.01)
    for prior in (0.,.125):
        controller=Controller(2,config,prior=prior)
        with torch.no_grad():action,spread=controller.command(context(2,3))
        row=controller.refinements[-1]
        assert np.isfinite(action).all() and np.abs(action).max()<=1 and spread==0
        assert (row['selected_cost']<=row['proposal_cost']+1e-5).all()
        plan=controller.optimizer.U.reshape(2,2,3,5,2)
        assert torch.equal(plan,plan[:,:1].expand_as(plan))
        np.testing.assert_array_equal(action,plan[:,0,0].cpu().numpy())


def test_refinement_preserves_all_global_rng_states():
    config=Config(horizon=3,samples=16,replicas=2,temperature=.01)
    cpu=torch.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone()
    python=random.getstate();numpy=np.random.get_state()
    Controller(2,config).command(context(2,3))
    assert torch.equal(cpu,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
    assert python==random.getstate()
    current=np.random.get_state();assert numpy[0]==current[0] and numpy[2:]==current[2:]
    np.testing.assert_array_equal(numpy[1],current[1])


def test_different_world_target_does_not_change_other_world():
    config=Config(horizon=3,samples=16,replicas=2,temperature=.01)
    first=context(2,3);second=copy.deepcopy(first);second['target'][0]=[-2,2]
    a=Controller(2,config).command(first)[0];b=Controller(2,config).command(second)[0]
    np.testing.assert_array_equal(a[1],b[1])


def test_actual_selected_cuda_batch48_refinement_capacity():
    from research.gradient_mpc_reference_v1.common import selected_config
    assert torch.cuda.is_available()
    controller=Controller(48,selected_config())
    action,spread=controller.command(context(48,12))
    assert action.shape==(48,5,2) and np.isfinite(action).all() and spread==0
    assert len(controller.refinements)==1
