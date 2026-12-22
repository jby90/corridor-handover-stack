"""Existing aggregate Chernoff/perspective-cone reference, not original theory."""
from pathlib import Path
import sys
import time
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/perspective_certificate_v1/.deps"))
import cvxpy as cp
import clarabel

from research.probabilistic_hold_reference_v1.mixture import numerical_check


def solve(rows, metadata, nominal, *, risk=.01, unit=.01, smooth=.02):
    started = time.perf_counter()
    horizon = metadata["horizon"]
    dimensions = metadata["dimensions"]
    robots = dimensions // (2 * horizon)
    target = np.repeat(np.asarray(nominal)[None], horizon, axis=0).reshape(-1)
    clip = metadata["clipping_probability_upper"]
    if clip >= risk:
        return None, dict(status="clipping_bound_exhausts_budget", clipping_upper=clip, risk=risk)
    effective = (risk - clip) * (1 - 1e-4)
    u, tau, inverse = cp.Variable(dimensions), cp.Variable(pos=True), cp.Variable(pos=True)
    constraints = [u >= -1., u <= 1., tau >= 1e-5, tau <= 100., inverse >= cp.inv_pos(tau)]
    stochastic, deterministic, physically_pruned = [], [], 0
    for row in rows:
        if row.label["all_bounded_forces_margin"] >= 0:
            physically_pruned += 1
            continue
        if len(row.variance) == 1 and not row.variance.any():
            constraints.append(row.offset[0] + row.slope[0] @ u >= 0.)
            deterministic.append(row)
        else:
            stochastic.append(row)
    if not stochastic:
        raise ValueError("No stochastic rows in this reference")
    gains = len(metadata["gain_vertices"])
    variances = np.concatenate([r.variance for r in stochastic]) / unit ** 2
    log_weights = np.concatenate([r.log_weight for r in stochastic])
    components = len(variances)
    for g in range(gains):
        offsets = np.concatenate([r.offset[g] for r in stochastic]) / unit
        slopes = np.concatenate([r.slope[g] for r in stochastic]) / unit
        z, mass = cp.Variable(components), cp.Variable(components, nonneg=True)
        constraints += [z >= -offsets - slopes @ u + .5 * variances * inverse + (log_weights - np.log(effective)) * tau,
            cp.ExpCone(z, np.ones(components) * tau, mass), cp.sum(mass) <= tau]
    difference = u[robots * 2:] - u[:-robots * 2]
    objective = cp.sum_squares(u - target) + smooth * cp.sum_squares(difference)
    problem = cp.Problem(cp.Minimize(objective), constraints)
    if not problem.is_dcp():
        raise AssertionError("Reference perspective formulation is not DCP")
    diagnostic = dict(dcp=True, gain_vertices=gains, stochastic_rows=len(stochastic), deterministic_rows=len(deterministic),
        physically_pruned_rows=physically_pruned,
        components_per_gain=components, exponential_cones=gains * components, risk=risk,
        clipping_upper=clip, effective_mgf_budget=effective, cpu_solver=True,
        cvxpy_version=cp.__version__, clarabel_version=clarabel.__version__, unit=unit)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            problem.solve(solver="CLARABEL", max_iter=300, tol_feas=1e-9, tol_gap_abs=1e-9, tol_gap_rel=1e-9)
        diagnostic["solver_warnings"] = [str(w.message) for w in caught]
    except cp.SolverError as error:
        return None, dict(diagnostic, status="solver_error", error=str(error), seconds=time.perf_counter() - started)
    diagnostic.update(status=problem.status, seconds=time.perf_counter() - started,
        solver_seconds=problem.solver_stats.solve_time)
    if problem.status != cp.OPTIMAL or u.value is None or tau.value is None or diagnostic["solver_warnings"]:
        return None, diagnostic
    profile = np.asarray(u.value).reshape(horizon, robots, 2).astype(np.float32).astype(float)
    check = numerical_check(rows, profile, float(tau.value), unit=unit)
    accepted = (check["minimum_deterministic_margin"] >= -1e-7
        and check["probability_upper"] + clip <= risk * (1 - 1e-6)
        and np.max(np.abs(profile)) <= 1. + 1e-7 and np.isfinite(profile).all())
    diagnostic.update(reciprocal_temperature=float(tau.value), objective=float(problem.value), postcheck=check,
        accepted=bool(accepted), first_command_change=float(np.max(np.abs(profile[0] - nominal))),
        conditional_finite_scope_only=True, no_recursive_safety_claim=True)
    return profile if accepted else None, diagnostic
