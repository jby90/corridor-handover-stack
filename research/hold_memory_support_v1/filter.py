"""Small robust pairwise projection with exact hold-memory separation oracles.

No terminal set, wall model, intersample guarantee or frozen-environment adapter.
The returned plan is conditional on its command tube being enforced thereafter.
"""

from dataclasses import dataclass

import numpy as np
import osqp
from scipy import sparse

from support import memory_support, rectangular_support


@dataclass
class Robot:
    position: np.ndarray
    velocity: np.ndarray
    history: np.ndarray
    previous_force: np.ndarray
    gains: tuple
    delays: tuple
    mass: float = 1.
    drag: float = .25
    noise: float = .04
    initial_error: float = 0.
    max_holds: int = 2
    initial_age: int = 0


def free_response(robot, horizon, dt=.1, substeps=5):
    p, v = np.array(robot.position, dtype=float), np.array(robot.velocity, dtype=float)
    pj, vj = np.zeros(horizon), np.zeros(horizon)
    offsets, impulses = [], []
    for k in range(horizon):
        v *= 1-robot.drag
        vj *= 1-robot.drag
        for _ in range(substeps):
            vj[k] += dt/substeps/robot.mass
            pj += vj*dt/substeps
            p += v*dt/substeps
        offsets.append(p.copy())
        impulses.append(pj.copy())
    return np.asarray(offsets), np.asarray(impulses)


def delivery_boxes(robot, commands, radii, gain, delay):
    h = len(commands)
    centers, widths = np.zeros_like(commands), np.full_like(commands, robot.noise)
    for t in range(h):
        source = t-delay
        if source >= 0:
            centers[t] = gain*commands[source]
            widths[t] += gain*radii[source]
        elif len(robot.history)+source >= 0:
            centers[t] = gain*robot.history[len(robot.history)+source]
    return centers, widths


def directional_bound(robot, commands, radii, weights, mode="memory"):
    """Return a tight lower value and one globally valid affine cut in commands.

    Constant gain uncertainty is an interval: only its endpoints are needed,
    because each pattern's minimum over boxes is concave in nonnegative gain.
    Input saturation is EXCLUDED; caller must enforce the no-saturation guard.
    """
    oracle = {"memory": memory_support, "rectangular": rectangular_support}[mode]
    best = None
    for gain in robot.gains:
        for delay in robot.delays:
            c, r = delivery_boxes(robot, commands, radii, gain, delay)
            support = oracle(c, r, robot.previous_force,
                np.full(2, robot.initial_error), weights, robot.max_holds, robot.initial_age)
            gradient = np.zeros_like(commands)
            for t, refresh in enumerate(support.sources):
                if refresh >= 0 and refresh-delay >= 0:
                    gradient[refresh-delay] += gain*weights[t]
            constant = support.value-float(np.sum(gradient*commands))
            if best is None or support.value < best[0]:
                best = (support.value, gradient, constant)
    return best


def pair_rows(robots, commands, radii, normals, diameter, mode="memory", dt=.1, substeps=5):
    """Most violated affine realization for each fixed pair supporting plane."""
    h, n, _ = commands.shape
    dynamics = [free_response(r, h, dt, substeps) for r in robots]
    for k in range(h):
        for i in range(n):
            for j in range(i+1, n):
                normal = normals[k, i, j]
                gradient = np.zeros_like(commands)
                base = float(normal@(dynamics[i][0][k]-dynamics[j][0][k]))
                value, constant = base, base
                for idx, direction in ((i, normal), (j, -normal)):
                    weights = dynamics[idx][1][k, :, None]*direction[None]
                    v, g, c = directional_bound(robots[idx], commands[:, idx], radii[:, idx], weights, mode)
                    value += v
                    constant += c
                    gradient[:, idx] += g
                yield value-diameter, gradient.reshape(-1), diameter-constant


def project(robots, reference, radii, normals, diameter=.142, mode="memory", max_iterations=60):
    reference, radii = np.asarray(reference, dtype=float), np.asarray(radii, dtype=float)
    if reference.shape != radii.shape or reference.ndim != 3 or reference.shape[1:] != (len(robots), 2):
        raise ValueError("Command shape mismatch")
    if (radii < 0).any() or not np.isfinite(reference).all() or not np.isfinite(radii).all():
        raise ValueError("Invalid command tube")
    for r in robots:
        if min(r.gains) <= 0 or max(r.gains) > 1 or any(d < 0 or int(d) != d for d in r.delays):
            raise ValueError("Invalid channel modes")
        if np.any(max(r.gains)*np.abs(r.history)+r.noise > 1+1e-12):
            return dict(status="past_queue_may_saturate", accepted=False)
        if np.any(np.abs(r.previous_force)+r.initial_error > 1+1e-12):
            return dict(status="initial_force_outside_guard", accepted=False)
    bounds = np.array([min(1., (1-r.noise)/max(r.gains)) for r in robots])[None, :, None]-radii
    bounds = np.broadcast_to(bounds, reference.shape).reshape(-1)
    if (bounds < 0).any():
        return dict(status="tube_exceeds_command_bounds", accepted=False)
    d = reference.size
    candidate = np.clip(reference.reshape(-1), -bounds, bounds).reshape(reference.shape)
    a, b = [], []
    for iteration in range(max_iterations+1):
        rows = list(pair_rows(robots, candidate, radii, normals, diameter, mode))
        margin = min(row[0] for row in rows)
        if margin >= -2e-7:
            return dict(status="verified_finite_horizon", accepted=True, plan=candidate.tolist(),
                cost=float(np.sum((candidate-reference)**2)), minimum_margin=float(margin),
                iterations=iteration, cuts=len(a))
        if iteration == max_iterations:
            break
        for violation, gradient, rhs in rows:
            if violation < -2e-7:
                a.append(gradient)
                b.append(rhs)
        matrix = sparse.vstack((sparse.csc_matrix(np.asarray(a)), sparse.eye(d)), format="csc")
        low = np.concatenate((np.asarray(b), -bounds))
        high = np.concatenate((np.full(len(a), np.inf), bounds))
        solver = osqp.OSQP()
        solver.setup(P=sparse.eye(d, format="csc"), q=-reference.reshape(-1), A=matrix,
            l=low, u=high, eps_abs=1e-8, eps_rel=1e-8, max_iter=30000, polishing=True, verbose=False)
        solved = solver.solve(raise_error=False)
        if solved.info.status_val != 1 or solved.x is None:
            return dict(status=solved.info.status, accepted=False, iterations=iteration+1, cuts=len(a))
        if not np.isfinite(solved.x).all() or max(np.max(low-matrix@solved.x), np.max(matrix@solved.x-high)) > 2e-7:
            return dict(status="numerical_verification_failed", accepted=False)
        candidate = solved.x.reshape(reference.shape)
    return dict(status="cut_limit", accepted=False, iterations=max_iterations, cuts=len(a))
