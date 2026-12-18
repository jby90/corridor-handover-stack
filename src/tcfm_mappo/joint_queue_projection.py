"""Causal multistep actuator-command projection; no physical safety guarantee."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import osqp
from scipy import sparse


@dataclass(frozen=True)
class JointQueueConfig:
    horizon: int = 8
    command_trust: float = .4
    clearance: float = .002
    smooth_weight: float = .02
    sqp_iterations: int = 2
    tolerance: float = 2e-5


def affine_free_motion(positions, velocities, history, gains, delays, masses, drags, *, dt, substeps, horizon):
    """Use VMAS free-flight substeps, without contact forces, holds or noise.

    Past queue entries are immutable. Every new horizon command is a variable;
    robot-specific delays determine when each variable can influence position.
    """
    p = np.asarray(positions, dtype=float).copy()
    v = np.asarray(velocities, dtype=float).copy()
    gains, delays, masses, drags = map(np.asarray, (gains, delays, masses, drags))
    if p.shape != v.shape or p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("positions and velocities must be [robots, 2]")
    n = len(p)
    if dt <= 0 or substeps < 1 or horizon < 1 or np.any(masses <= 0) or np.any(gains <= 0) or np.any(delays < 0) or np.any(delays > 3):
        raise ValueError("Invalid predictive dynamics")
    dimensions = horizon * n * 2
    pj = np.zeros((n, 2, dimensions))
    vj = pj.copy()
    position_offsets, position_jacobians = [], []
    velocity_offsets, velocity_jacobians = [], []
    for step in range(horizon):
        force = np.zeros_like(p)
        fj = np.zeros_like(pj)
        for robot in range(n):
            source = step - int(delays[robot])
            if source < 0:
                index = len(history) + source
                if index >= 0:
                    force[robot] = gains[robot] * history[index][robot]
            else:
                for axis in range(2):
                    fj[robot, axis, (source * n + robot) * 2 + axis] = gains[robot]
        for substep in range(substeps):
            if substep == 0:
                v *= 1 - drags[:, None]
                vj *= 1 - drags[:, None, None]
            v += force / masses[:, None] * dt / substeps
            vj += fj / masses[:, None, None] * dt / substeps
            p += v * dt / substeps
            pj += vj * dt / substeps
        position_offsets.append(p.copy())
        position_jacobians.append(pj.copy())
        velocity_offsets.append(v.copy())
        velocity_jacobians.append(vj.copy())
    return tuple(np.stack(values) for values in (
        position_offsets, position_jacobians, velocity_offsets, velocity_jacobians))


def box_support(point, center, angle, length, width):
    """Return an outward supporting plane and signed point-box distance."""
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    local = rotation.T @ (point - center)
    half = np.array([length, width]) / 2
    closest = np.clip(local, -half, half)
    difference = local - closest
    distance = np.linalg.norm(difference)
    if distance > 1e-12:
        normal = difference / distance
    else:
        axis = int(np.argmin(half - np.abs(local)))
        normal = np.zeros(2)
        normal[axis] = 1 if local[axis] >= 0 else -1
        closest = local.copy()
        closest[axis] = normal[axis] * half[axis]
        distance = -(half[axis] - abs(local[axis]))
    return rotation @ normal, center + rotation @ closest, distance


def trajectory_constraints(reference, offset, jacobian, walls, radius, wall_padding, clearance):
    rows, lower, margins = [], [], []
    horizon, robots, _ = reference.shape
    for step in range(horizon):
        for first in range(robots):
            for second in range(first + 1, robots):
                relative = reference[step, first] - reference[step, second]
                distance = np.linalg.norm(relative)
                if distance < 1e-12:
                    # Co-located robots have no defined separating direction.
                    raise ValueError("Undefined separation axis for co-located robots")
                normal = relative / distance
                rows.append(normal @ (jacobian[step, first] - jacobian[step, second]))
                lower.append(2 * radius + clearance - normal @ (offset[step, first] - offset[step, second]))
                margins.append(distance - 2 * radius)
        for robot in range(robots):
            for wall in walls:
                center, angle = wall["centers"][step], wall["angles"][step]
                point = reference[step, robot]
                if wall["width"] > 0:
                    normal, support, distance = box_support(point, center, angle, wall["length"], wall["width"])
                else:
                    tangent = np.array([np.cos(angle), np.sin(angle)])
                    along = np.clip((point - center) @ tangent, -wall["length"] / 2, wall["length"] / 2)
                    support = center + along * tangent
                    difference = point - support
                    distance = np.linalg.norm(difference)
                    normal = difference / max(distance, 1e-12)
                rows.append(normal @ jacobian[step, robot])
                lower.append(radius + wall_padding + clearance - normal @ (offset[step, robot] - support))
                margins.append(distance - radius - wall_padding)
    return np.stack(rows), np.asarray(lower), np.asarray(margins)


def project_joint_queue_command(positions, velocities, history, command, gains, delays, masses, drags,
                                walls, radius, wall_padding, max_speeds, *, dt, substeps, config=JointQueueConfig()):
    """Solve local convex subproblems; apply only first new command if verified.

    No global nonlinear feasibility or uncertainty guarantee is claimed. Solver
    failures and local constraint conflicts return the unchanged original input.
    """
    original = np.asarray(command, dtype=float)
    n, _ = original.shape
    reference_command = np.repeat(original[None], config.horizon, axis=0).reshape(-1)
    offset, jacobian, voffset, vjacobian = affine_free_motion(
        positions, velocities, history, gains, delays, masses, drags,
        dt=dt, substeps=substeps, horizon=config.horizon)
    forecast = lambda x: offset + np.einsum("hnad,d->hna", jacobian, x)
    try:
        _, _, baseline_margins = trajectory_constraints(
            forecast(reference_command), offset, jacobian, walls, radius, wall_padding, config.clearance)
    except ValueError:
        return original.copy(), {"accepted": False, "triggered": True, "solver": [],
                                 "reason": "undefined_separation_axis", "baseline_min_margin_m": None,
                                 "candidate_min_margin_m": None, "max_command_change": 0.0}
    diagnostic = {"baseline_min_margin_m": float(baseline_margins.min()),
                  "accepted": False, "triggered": bool(baseline_margins.min() < config.clearance),
                  "solver": [], "candidate_min_margin_m": None,
                  "reason": "no_predicted_conflict", "max_command_change": 0.0}
    if not diagnostic["triggered"]:
        return original.copy(), diagnostic
    dimensions = reference_command.size
    identity = sparse.eye(dimensions, format="csc")
    difference = sparse.diags([-np.ones(dimensions - n*2), np.ones(dimensions - n*2)],
                              [0, n*2], shape=(dimensions - n*2, dimensions), format="csc")
    penalty = identity + config.smooth_weight * difference.T @ difference
    bounds_low = np.maximum(-1, reference_command - config.command_trust)
    bounds_high = np.minimum(1, reference_command + config.command_trust)
    candidate = reference_command.copy()
    for _ in range(config.sqp_iterations):
        try:
            normal, lower, _ = trajectory_constraints(forecast(candidate), offset, jacobian, walls,
                                                      radius, wall_padding, config.clearance)
        except ValueError:
            diagnostic["reason"] = "undefined_separation_axis"
            return original.copy(), diagnostic
        matrix = sparse.vstack((sparse.csc_matrix(normal), identity), format="csc")
        lb = np.concatenate((lower, bounds_low))
        ub = np.concatenate((np.full(len(lower), np.inf), bounds_high))
        solver = osqp.OSQP()
        solver.setup(P=sparse.triu(penalty, format="csc"), q=-reference_command,
                     A=matrix, l=lb, u=ub, verbose=False, polishing=True,
                     eps_abs=1e-6, eps_rel=1e-6, max_iter=10000)
        result = solver.solve(raise_error=False)
        diagnostic["solver"].append({"status": result.info.status, "status_val": int(result.info.status_val),
                                     "primal_residual": float(result.info.prim_res),
                                     "dual_residual": float(result.info.dual_res), "iterations": int(result.info.iter)})
        if result.info.status_val != 1 or result.x is None:
            diagnostic["reason"] = "local_qp_not_solved"
            return original.copy(), diagnostic
        candidate = result.x
        violation = max(float(np.max(lb - matrix @ candidate)), float(np.max(matrix @ candidate - ub)))
        if violation > config.tolerance or not np.isfinite(candidate).all():
            diagnostic["reason"] = "numerical_verification_failed"
            return original.copy(), diagnostic
    _, _, margins = trajectory_constraints(forecast(candidate), offset, jacobian, walls,
                                          radius, wall_padding, config.clearance)
    diagnostic["candidate_min_margin_m"] = float(margins.min())
    predicted_velocity = voffset + np.einsum("hnad,d->hna", vjacobian, candidate)
    if margins.min() < config.clearance - config.tolerance:
        diagnostic["reason"] = "nonlinear_margin_verification_failed"
        return original.copy(), diagnostic
    if (np.linalg.norm(predicted_velocity, axis=-1) > np.asarray(max_speeds)[None] + config.tolerance).any():
        diagnostic["reason"] = "free_motion_speed_model_invalid"
        return original.copy(), diagnostic
    first = np.clip(candidate.reshape(config.horizon, n, 2)[0], -1, 1)
    diagnostic.update(accepted=True, reason="verified_estimated_free_motion", max_command_change=float(np.abs(first-original).max()))
    return first, diagnostic
