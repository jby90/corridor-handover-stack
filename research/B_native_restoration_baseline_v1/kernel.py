from time import perf_counter
import numpy as np
from scipy.optimize import linprog
from research.B_upstream_projection_audit_v1.convex import system, nearest
from research.B_restoration_solver_diagnostic_v1.solver import solve as alternate
from research.B_ordinary_restoration_audit_v1.restoration import TIE_BAND


def minimum_slack(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == (20, 10) and b.shape == (20,)
    matrix = np.c_[-a, -np.ones(len(a))]
    rhs = -b
    cost = np.r_[np.zeros(10), 1.]
    answer = linprog(cost, A_ub=matrix, b_ub=rhs,
        bounds=[(-1., 1.)]*10+[(0., None)], method='highs')
    if not answer.success:
        raise RuntimeError('Restoration LP failed: '+answer.message)
    point = answer.x
    inequality, lower, upper = [np.asarray(x.marginals) for x in
        (answer.ineqlin, answer.lower, answer.upper)]
    lo = np.r_[-np.ones(10), 0.]
    primal = float(max(0., np.max(matrix@point-rhs), np.max(lo-point), np.max(point[:10]-1)))
    stationarity = float(np.abs(cost-matrix.T@inequality-lower-upper).max())
    dual_value = float(rhs@inequality+lo@lower+upper[:10].sum())
    gap = float(abs(answer.fun-dual_value))
    complementarity = float(max(np.abs(inequality*(matrix@point-rhs)).max(),
        np.abs(lower*(point-lo)).max(), np.abs(upper[:10]*(point[:10]-1)).max()))
    checks = np.array([primal, stationarity, complementarity, gap])
    assert np.isfinite(checks).all() and np.max(checks) < 1e-7
    assert inequality.max() <= 1e-8 and lower.min() >= -1e-8 and upper.max() <= 1e-8
    assert point[-1] >= 0
    return point[:10].copy(), float(point[-1]), checks, np.r_[inequality, lower, upper]


def solve(a, b, active, nominal):
    start_time = perf_counter()
    a, b, _, _ = system(a, b, active)
    nominal = np.asarray(nominal, dtype=np.float64).reshape(10)
    lp_start = perf_counter()
    point, slack, lp_checks, lp_dual = minimum_slack(a, b)
    lp_seconds = perf_counter()-lp_start
    _, _, c, d = system(a, b-(slack+TIE_BAND), active)
    qp_start = perf_counter()
    failed = False
    error = ''
    try:
        control, dual, checks = nearest(c, d, nominal)
        qp_checks = np.r_[checks, abs(.5*np.square(control-nominal).sum()
            +.5*np.square(nominal-c.T@dual).sum()-.5*np.square(nominal).sum()+d@dual)]
        assert qp_checks[3] < 1e-6
    except (RuntimeError, AssertionError, ValueError) as exc:
        failed, error = True, str(exc)
    primary_seconds = perf_counter()-qp_start
    alternate_seconds = 0.
    if failed:
        fallback_start = perf_counter()
        control, dual, detail = alternate(c, d, nominal, point)
        alternate_seconds = perf_counter()-fallback_start
        if not detail['passed']:
            raise RuntimeError('Both restoration QP solvers failed: '+error+'; '+str(detail))
        qp_checks = np.array([detail[k] for k in
            ('primal_residual', 'stationarity', 'complementarity', 'primal_dual_gap')])
    original_violation = max(0., float((b-a@control).max()))
    assert original_violation <= slack+TIE_BAND+1e-7
    assert np.abs(control).max() <= 1+1e-7
    return dict(control=control, qp_dual=dual, qp_checks=qp_checks, lp_dual=lp_dual, lp_point=point,
        lp_checks=lp_checks, minimum_slack=slack, primary_QP_failed=failed,
        lp_seconds=lp_seconds, primary_QP_seconds=primary_seconds,
        alternate_QP_seconds=alternate_seconds, total_seconds=perf_counter()-start_time,
        original_violation=original_violation, error=error)
