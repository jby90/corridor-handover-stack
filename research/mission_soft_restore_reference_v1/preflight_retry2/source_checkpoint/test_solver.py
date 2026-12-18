from dataclasses import replace
import numpy as np
from scipy import sparse
from tcfm_mappo.joint_queue_projection import JointQueueConfig
from research.mission_soft_restore_reference_v1 import solver


def test_slack_zero_when_hard_halfspace_is_feasible():
    x,d=solver.local_restore(np.array([[1.]]),np.array([.2]),np.array([0.]),
        np.array([-1.]),np.array([1.]),sparse.eye(1),2e-5)
    assert x is not None and d['slack_optimum_m']==0.
    assert abs(x[0]-.2)<2e-5


def test_uncontrollable_row_has_exact_minimum_slack_and_performance_solution():
    x,d=solver.local_restore(np.array([[0.],[1.]]),np.array([.03,-.4]),np.array([.2]),
        np.array([-1.]),np.array([1.]),sparse.eye(1),2e-5)
    assert abs(d['slack_optimum_m']-.03)<1e-10
    assert abs(x[0]-.2)<2e-5


def test_conflicting_rows_report_nonzero_slack_with_hard_box():
    x,d=solver.local_restore(np.array([[1.],[-1.]]),np.array([2.,0.]),np.array([0.]),
        np.array([-.5]),np.array([.5]),sparse.eye(1),2e-5)
    assert abs(d['slack_optimum_m']-1.5)<1e-10
    assert abs(x[0]-.5)<2e-5


def test_hard_success_is_identity_without_recovery(monkeypatch):
    output=np.array([[.1,0.]])
    detail=dict(accepted=True,triggered=True,reason='verified_estimated_free_motion')
    monkeypatch.setattr(solver,'project_substep_jump',lambda *a,**k:(output,detail))
    got,d=solver.project_with_restoration(*([None]*13),dt=.1,substeps=3,config=None)
    assert got is output and d is detail


def test_real_delayed_close_pair_is_soft_accepted_not_safety_certified():
    p=np.array([[0.,0.],[.145,0.]])
    z=np.zeros((2,2))
    out,d=solver.project_with_restoration(p,z,[z,z,z],z,np.ones(2),np.ones(2,dtype=int),
        np.ones(2),np.full(2,.25),[],.07,4/600,np.full(2,.8),dt=.1,substeps=3,
        config=replace(JointQueueConfig(),horizon=2,command_trust=2.,clearance=.008))
    assert d['restoration']['applied'] and not d['restoration']['safety_certified']
    assert d['restoration']['allowed_slack_m']>.0029
    assert np.isfinite(out).all() and np.abs(out).max()<=1.
