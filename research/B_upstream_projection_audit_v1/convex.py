import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import linprog


def system(a, b, active):
    a, b = np.asarray(a, dtype=np.float64).copy(), np.asarray(b, dtype=np.float64).copy()
    a[~active], b[~active] = 0., 0.
    return a, b, np.concatenate((-a, np.eye(10), -np.eye(10))), np.r_[-b, np.ones(20)]


def feasibility(a, b):
    result = linprog(np.r_[np.zeros(10), 1.], A_ub=np.c_[-a, -np.ones(len(a))],
        b_ub=-b, bounds=[(-1., 1.)]*10+[(0., None)], method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    point, slack = result.x[:10], float(result.x[-1])
    assert np.max(b-a@point-slack) < 1e-7 and np.max(np.abs(point)) <= 1+1e-8
    return point, slack


def nearest(c, d, nominal):
    solver = osqp.OSQP()
    solver.setup(P=sparse.eye(10, format="csc"), q=-nominal,
        A=sparse.csc_matrix(c), l=np.full(len(d), -np.inf), u=d,
        eps_abs=1e-9, eps_rel=1e-9, max_iter=100000, polishing=False, verbose=False)
    result = solver.solve(raise_error=False)
    if result.info.status_val != 1:
        raise RuntimeError("QP not solved: "+result.info.status)
    point, dual = result.x, result.y
    primal = float(np.maximum(c@point-d, 0).max())
    stationarity = float(np.abs(point-nominal+c.T@dual).max())
    complementarity = float(np.abs(dual*(c@point-d)).max())
    assert primal < 1e-7 and stationarity < 1e-6 and complementarity < 1e-6
    assert dual.min() > -1e-7
    return point, dual, np.array([primal, stationarity, complementarity])


def forward(c, d, axis):
    result = linprog(-axis, A_ub=c, b_ub=d, bounds=[(None, None)]*10, method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    point, dual = result.x, -result.ineqlin.marginals
    primal = float(np.maximum(c@point-d, 0).max())
    stationarity = float(np.abs(c.T@dual-axis).max())
    gap = float(abs(d@dual-axis@point))
    assert primal < 1e-7 and stationarity < 1e-7 and gap < 1e-6 and dual.min() > -1e-8
    return float(axis@point), point, dual, np.array([primal, stationarity, gap])
