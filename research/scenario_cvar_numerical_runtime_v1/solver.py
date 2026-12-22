"""Equivalent millimeter-scaled CVaR QP, solved by an interior-point backend."""
import numpy as np
import clarabel
from scipy import sparse
from scipy.optimize import linprog

SCALE = 1000.
TOLERANCE = 1e-5


def local_qp(reference, current, losses, jacobian):
    d, n = len(current), len(losses)
    total = d+n+2
    lhs = sparse.vstack((sparse.hstack((sparse.csc_matrix(SCALE*jacobian), -np.ones((n, 1)),
        -sparse.eye(n), sparse.csc_matrix((n, 1)))),
        sparse.csc_matrix(np.r_[np.zeros(d), 1., np.full(n, 1/(n*.05)), -1.][None])), format='csc')
    rhs = np.r_[SCALE*(jacobian@current-losses), 0.]
    low = np.r_[np.maximum(-1., current-.5), -np.inf, np.zeros(n), 0.]
    high = np.r_[np.minimum(1., current+.5), np.inf, np.full(n, np.inf), 0.]
    penalty = sparse.diags(np.r_[np.ones(d), np.full(n+2, 1e-8/SCALE**2)], format='csc')
    linear = np.r_[-reference, np.zeros(n+2)]
    rows = []

    def solve():
        eye = sparse.eye(total, format='csc')
        fixed = np.isfinite(low) & np.isfinite(high) & (low == high)
        upper = np.flatnonzero(np.isfinite(high) & ~fixed)
        lower = np.flatnonzero(np.isfinite(low) & ~fixed)
        equal = np.flatnonzero(fixed)
        matrix = sparse.vstack((eye[equal], lhs, eye[upper], -eye[lower]), format='csc')
        bound = np.r_[low[equal], rhs, high[upper], -low[lower]]
        cones = [clarabel.ZeroConeT(len(equal)), clarabel.NonnegativeConeT(len(bound)-len(equal))]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_iter = 200
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-8
        settings.max_threads = 1
        qp = clarabel.DefaultSolver(penalty, linear, matrix, bound, cones, settings)
        result = qp.solve()
        rows.append(dict(status=str(result.status), iterations=int(result.iterations)))
        if str(result.status) != 'Solved' or result.x is None:
            return None
        x = np.asarray(result.x)
        if not np.isfinite(x).all():
            return None
        violation = max(float(np.max(lhs@x-rhs))/SCALE,
            float(np.max(low-x)), float(np.max(x-high)))
        rows[-1]['verified_max_violation_m_or_command'] = violation
        if violation > TOLERANCE:
            return None
        return x

    result = solve()
    relaxation, lp_status = 0., None
    if result is None:
        high[-1] = np.inf
        objective = np.zeros(total)
        objective[-1] = 1.
        lp = linprog(objective, A_ub=lhs, b_ub=rhs, bounds=list(zip(low, high)), method='highs')
        lp_status = int(lp.status)
        if not lp.success or lp.x is None or not np.isfinite(lp.x).all():
            return None, dict(QP=rows, LP_status=lp_status, failed=True)
        violation = max(float(np.max(lhs@lp.x-rhs))/SCALE,
            float(np.max(low-lp.x)), float(np.max(lp.x-high)))
        if violation > TOLERANCE:
            return None, dict(QP=rows, LP_status=lp_status, failed=True, LP_verification_failed=True)
        relaxation = float(lp.x[-1])/SCALE
        high[-1] = SCALE*(relaxation+1e-6)
        result = solve()
    return (None if result is None else np.clip(result[:d], -1., 1.)), dict(QP=rows,
        LP_status=lp_status, linearized_relaxation_m=relaxation, failed=result is None,
        variable_unit_transform='tail/slack meters to millimeters', same_original_quadratic_objective=True)
