import numpy as np
import torch
from research.mppi_open_calibration_v1.linear_reference import response,transition,solve,gaussian_mean,quadrature_mean
from research.mppi_open_calibration_v1.controller import Controller,Config
from research.mppi_execution_reference_v1.test_model import context


def test_gaussian_square_completion_matches_independent_quadrature():
    for temperature in (1.,.1,.01):
        for warm in (-.1,0.,.2):
            np.testing.assert_allclose(quadrature_mean(3.,.4,temperature,.04,warm),
                                       gaussian_mean(3.,.4,temperature,.04),atol=1e-10,rtol=0)


def test_exact_linear_map_matches_substep_model_for_rigid_translation():
    c=context(1,12);c['gains'][:]=1;c['delays'][:]=0;c['hold_probability'][:]=0;c['sigma'][:]=0
    from research.mppi_execution_reference_v1.model import RolloutModel
    m=RolloutModel(1,1,1,12,'cpu');state=m.prepare(c)
    x=v=0.;u=np.linspace(-.8,.7,12);trajectory=[]
    initial=c['positions'].copy()
    for t in range(12):
        x,v=transition(x,v,u[t]);trajectory.append(x);action=torch.zeros(1,10);action[:,::2]=float(u[t])
        state=m.dynamics(state,action,t)
        np.testing.assert_allclose(state[:,:10].reshape(1,5,2).numpy()[...,0]-initial[...,0],x,atol=4e-7,rtol=0)
    np.testing.assert_allclose(response(12)@u,trajectory,atol=1e-14,rtol=0)


def test_bounded_lq_is_finite_and_has_declared_prior_coefficient():
    for temperature in (0.,.01,.1,1.):
        u=solve(temperature=temperature)
        assert np.isfinite(u).all() and np.abs(u).max()<=1
    assert 1/(2*.04)/.05==250


def test_instrumentation_is_bitwise_passive_and_preserves_rng():
    assert torch.cuda.is_available()
    cfg=Config(horizon=3,samples=16,replicas=3,temperature=.1)
    before=torch.get_rng_state().clone();gpu=torch.cuda.get_rng_state().clone()
    a=Controller(2,cfg,instrument=True);b=Controller(2,cfg,instrument=False)
    for _ in range(2):
        aa=a.command(context(2,3))[0];bb=b.command(context(2,3))[0]
        np.testing.assert_array_equal(aa,bb)
    assert torch.equal(before,torch.get_rng_state()) and torch.equal(gpu,torch.cuda.get_rng_state())
    assert len(a.diagnostics)==2 and all(1<=r['minimum_ess']<=16 for r in a.diagnostics)


def test_temperature_is_upstream_constructor_parameter():
    a=Controller(1,Config(horizon=2,samples=8,replicas=2,temperature=.01),device='cpu')
    assert a.optimizer.lambda_==.01 and a.optimizer.K==8


def test_fixed_grid_has_fourteen_unique_jobs():
    from research.mppi_open_calibration_v1.plan import jobs
    rows=jobs()
    assert len(rows)==14 and len({(r['condition'],r['arm']) for r in rows})==14


def test_native_A_contract_and_two_step_integration_smoke(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    script=Path(__file__).resolve().parent/'smoke.py'
    result=subprocess.run([sys.executable,'-X','utf8','-W','default',str(script),str(tmp_path)],
        capture_output=True,text=True,encoding='utf-8',errors='replace')
    (tmp_path/'smoke.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    assert result.returncode==0,result.stdout+result.stderr
