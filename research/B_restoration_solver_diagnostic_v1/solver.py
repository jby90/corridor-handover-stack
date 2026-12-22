import numpy as np
from scipy.optimize import minimize, nnls


def solve(c, d, nominal, feasible_start):
    c, d, nominal = [np.asarray(value, dtype=np.float64) for value in (c, d, nominal)]
    assert np.max(c@feasible_start-d) < 1e-7
    objective = lambda x: .5*np.square(x-nominal).sum()
    result = minimize(objective, feasible_start, jac=lambda x: x-nominal,
        constraints=[dict(type='ineq', fun=lambda x: d-c@x, jac=lambda x: -c)],
        method='SLSQP', options=dict(ftol=1e-12, maxiter=2000, disp=False))
    x = result.x
    selected = (d-c@x <= 1e-7) & (np.linalg.norm(c, axis=1) > 1e-12)
    dual = np.zeros(len(d))
    if selected.any():
        dual[selected], _ = nnls(c[selected].T, nominal-x, maxiter=100000)
    primal = float(np.maximum(c@x-d, 0).max())
    stationarity = float(np.abs(x-nominal+c.T@dual).max())
    complementarity = float(np.abs(dual*(c@x-d)).max())
    primal_value = float(objective(x))
    dual_value = float(-.5*np.square(nominal-c.T@dual).sum()+.5*np.square(nominal).sum()-d@dual)
    gap = abs(primal_value-dual_value)
    passed = bool(np.isfinite(x).all() and np.isfinite(dual).all() and primal < 1e-7 and
                  stationarity < 1e-6 and complementarity < 1e-6 and gap < 1e-6 and dual.min() >= 0)
    details = dict(passed=passed, solver_success=bool(result.success), solver_status=int(result.status),
        message=str(result.message), iterations=int(result.nit), primal_residual=primal,
        stationarity=stationarity, complementarity=complementarity, primal_dual_gap=gap,
        primal_value=primal_value, dual_value=dual_value,
        LP_start_value=float(objective(feasible_start)))
    return x, dual, details
