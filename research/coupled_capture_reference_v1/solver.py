"""Ordinary separable SOCP with explicit per-assignment feasible dual values."""
import numpy as np
import scipy.sparse as sp
import cvxpy as cp
from research.projected_capture_bound_reference_v1.capture import assignments


def dual_cost(alpha, lam, lower, upper, slots, target, tolerance):
    alpha, lam = np.asarray(alpha, float), np.asarray(lam, float)
    n = alpha.shape[-2]
    norms = np.linalg.norm(alpha, axis=-1, keepdims=True)
    alpha = alpha/np.maximum(1., norms*n)*(1-1e-12)
    coefficient = alpha+lam[..., None, :]/n
    c_coefficient = -alpha.sum(-2)-lam
    return (np.minimum(coefficient*lower, coefficient*upper).sum((-2, -1))
        -(alpha*slots).sum((-2, -1))+(c_coefficient*target).sum(-1)
        -tolerance*np.linalg.norm(c_coefficient, axis=-1))


class Solver:
    def __init__(self, n=5):
        self.n = n
        self.permutations = assignments(n)
        self.k = k = len(self.permutations)
        self.lower = cp.Parameter((k*n, 2))
        self.upper = cp.Parameter((k*n, 2))
        self.slots = cp.Parameter((k*n, 2))
        self.target = cp.Parameter((k, 2))
        self.tolerance = cp.Parameter(nonneg=True)
        self.x, self.c, self.t = cp.Variable((k*n, 2)), cp.Variable((k, 2)), cp.Variable(k*n)
        repeat = sp.kron(sp.eye(k, format='csr'), np.ones((n, 1)), format='csr')
        mean = repeat.T/n
        self.eq = self.c == mean @ self.x
        self.shape_soc = cp.SOC(self.t, self.x-repeat @ self.c-self.slots, axis=1)
        constraints = [self.x >= self.lower, self.x <= self.upper, self.eq, self.shape_soc,
                       cp.SOC(cp.multiply(self.tolerance, np.ones(k)), self.c-self.target, axis=1)]
        self.problem = cp.Problem(cp.Minimize(cp.sum(self.t)/n), constraints)
        assert self.problem.is_dpp()

    def solve(self, lower, upper, slots, target, tolerance):
        lo, hi, s, goal = [np.asarray(a, float) for a in (lower, upper, slots, target)]
        n, k = self.n, self.k
        if lo.shape != (n, 2) or hi.shape != lo.shape or s.shape != lo.shape or goal.shape != (2,):
            raise ValueError('Endpoint boxes,2D slots and goal required')
        if not all(np.isfinite(a).all() for a in (lo, hi, s, goal)) or np.any(lo > hi) or tolerance < 0:
            raise ValueError('Finite ordered boxes and nonnegative tolerance required')
        center_nearest = np.clip(goal, lo.mean(0), hi.mean(0))
        if np.linalg.norm(center_nearest-goal) > tolerance:
            return dict(status='center_box_infeasible', lower=np.full(k, np.inf), upper=np.full(k, np.inf),
                        endpoints=None, max_gap=0., max_box_residual=0., max_center_residual=0.)
        ss = s[self.permutations]
        self.lower.value, self.upper.value = np.tile(lo, (k, 1)), np.tile(hi, (k, 1))
        self.slots.value, self.target.value = ss.reshape(k*n, 2), np.tile(goal, (k, 1))
        self.tolerance.value = tolerance
        self.problem.solve(solver='CLARABEL', tol_gap_abs=1e-9, tol_gap_rel=1e-9,
                           tol_feas=1e-10, max_iter=200, warm_start=False)
        if self.problem.status != 'optimal':
            raise RuntimeError(f'Unqualified solver status: {self.problem.status}')
        x = np.asarray(self.x.value).reshape(k, n, 2)
        center = x.mean(1)
        primal = np.linalg.norm(x-center[:, None]-ss, axis=-1).mean(-1)
        alpha = -np.asarray(self.shape_soc.dual_value[1]).reshape(k, n, 2)
        lam = -np.asarray(self.eq.dual_value)
        dual = dual_cost(alpha, lam, lo, hi, ss, goal, tolerance)
        gaps = primal-dual
        box_residual = float(np.maximum(lo-x, x-hi).max())
        center_residual = float((np.linalg.norm(center-goal, axis=-1)-tolerance).max())
        if gaps.min() < -1e-7 or gaps.max() > 1e-5 or box_residual > 1e-8 or center_residual > 1e-8:
            raise RuntimeError(f'Unqualified residuals: gaps={gaps.min(), gaps.max()}, box={box_residual}, center={center_residual}')
        return dict(status='optimal', lower=dual, upper=primal, endpoints=x,
                    max_gap=float(gaps.max()), max_box_residual=box_residual, max_center_residual=center_residual)


def endpoint_plan(positions, velocities, queue, gains, delays, horizon, endpoint):
    """One bounded constant-per-axis plan reaching a feasible free endpoint."""
    from research.projected_capture_bound_reference_v1.capture import endpoint_intervals
    nu = np.eye(2)
    lo, hi = endpoint_intervals(positions[None], velocities[None], queue[None], gains[None], delays[None], horizon, nu)
    lo, hi = lo[0].T, hi[0].T
    middle, radius = (lo+hi)/2, (hi-lo)/2
    displacement = endpoint-middle
    nonzero = radius > 0
    if np.any(np.abs(displacement[~nonzero]) > 1e-8):
        raise ValueError('Requested endpoint outside zero-width coordinates')
    action = np.divide(displacement, radius, out=np.zeros_like(radius), where=nonzero)
    if np.max(np.abs(action)) > 1+1e-6:
        raise ValueError('Requested endpoint outside nominal reachable box')
    return np.broadcast_to(np.clip(action, -1, 1), (horizon, *action.shape)).copy()
