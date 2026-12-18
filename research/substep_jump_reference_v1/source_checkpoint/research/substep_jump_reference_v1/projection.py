"""Standard full-authority sampled-data prediction; not a new safety theorem."""
import types

import numpy as np

from tcfm_mappo import joint_queue_projection as legacy
from tcfm_mappo.joint_queue_fastpath import fast_trajectory_margins


def lifted_free_motion(positions, velocities, history, gains, delays, masses, drags, *, dt, substeps, horizon):
    """Record every substep endpoint plus each next-frame wall-jump head."""
    p, v = np.asarray(positions, dtype=float).copy(), np.asarray(velocities, dtype=float).copy()
    gains, delays, masses, drags = map(np.asarray, (gains, delays, masses, drags))
    n = len(p)
    if p.shape != (n, 2) or v.shape != p.shape or min(dt, substeps, horizon) <= 0:
        raise ValueError("Invalid state or dynamics")
    if np.any(masses <= 0) or np.any(gains <= 0) or np.any((delays < 0) | (delays > 3)):
        raise ValueError("Invalid queue model")
    dimensions = horizon * n * 2
    pj, vj = np.zeros((n, 2, dimensions)), np.zeros((n, 2, dimensions))
    po, pjs, vo, vjs = [], [], [], []
    for step in range(horizon):
        force, fj = np.zeros_like(p), np.zeros_like(pj)
        for robot in range(n):
            source = step - int(delays[robot])
            if source < 0:
                index = len(history) + source
                if index >= 0:
                    force[robot] = gains[robot] * history[index][robot]
            else:
                for axis in range(2):
                    fj[robot, axis, (source * n + robot) * 2 + axis] = gains[robot]
        v *= 1 - drags[:, None]
        vj *= 1 - drags[:, None, None]
        for _ in range(substeps):
            v += force / masses[:, None] * dt / substeps
            vj += fj / masses[:, None, None] * dt / substeps
            p += v * dt / substeps
            pj += vj * dt / substeps
            po.append(p.copy()); pjs.append(pj.copy())
            vo.append(v.copy()); vjs.append(vj.copy())
        # Same robot state, next predicted obstacle pose, before its next input.
        po.append(p.copy()); pjs.append(pj.copy())
        vo.append(v.copy()); vjs.append(vj.copy())
    return tuple(np.stack(x) for x in (po, pjs, vo, vjs))


def lifted_walls(walls, horizon, substeps):
    indices = np.array([k + (s == substeps) for k in range(horizon) for s in range(substeps + 1)])
    result = []
    for wall in walls:
        center, angle = np.asarray(wall["centers"]), np.asarray(wall["angles"])
        if len(center) < horizon or len(angle) < horizon:
            raise ValueError("Insufficient causal wall forecast")
        if len(center) == horizon:
            velocity = center[-1] - center[-2] if horizon > 1 else np.zeros(2)
            center = np.concatenate((center, (center[-1] + velocity)[None]))
        if len(angle) == horizon:
            omega = angle[-1] - angle[-2] if horizon > 1 else 0.
            angle = np.r_[angle, angle[-1] + omega]
        result.append(dict(wall, centers=center[indices], angles=angle[indices]))
    return result


# Reuse the frozen solver body and geometry helpers without changing its module
# globals. Only its model outputs contain more time samples; decision dimension
# and horizon remain8x5x2. CMR forks can call this reentrantly.
_globals = dict(legacy.project_joint_queue_command.__globals__)
_globals["affine_free_motion"] = lifted_free_motion
_project = types.FunctionType(legacy.project_joint_queue_command.__code__, _globals,
                             name="standard_lifted_projection", argdefs=legacy.project_joint_queue_command.__defaults__)
_project.__kwdefaults__ = dict(legacy.project_joint_queue_command.__kwdefaults__)


def project_substep_jump(positions, velocities, history, command, gains, delays, masses, drags,
                         walls, radius, wall_padding, max_speeds, *, dt, substeps, config):
    expanded = lifted_walls(walls, config.horizon, substeps)
    current = [dict(w, centers=np.asarray(w["centers"])[:1], angles=np.asarray(w["angles"])[:1]) for w in walls]
    current_margin = float(fast_trajectory_margins(np.asarray(positions)[None], current, radius, wall_padding).min())
    offset, jac, _, _ = lifted_free_motion(positions, velocities, history, gains, delays, masses, drags,
        dt=dt, substeps=substeps, horizon=config.horizon)
    reference_command = np.repeat(np.asarray(command)[None], config.horizon, axis=0).reshape(-1)
    reference = offset + np.einsum("hnad,d->hna", jac, reference_command)
    minimum = float(fast_trajectory_margins(reference, expanded, radius, wall_padding).min())
    if minimum >= config.clearance + 1e-10:
        output, diagnostic = np.asarray(command, dtype=float).copy(), dict(accepted=False, triggered=False,
            baseline_min_margin_m=minimum, candidate_min_margin_m=None, solver=[],
            reason="no_predicted_conflict", max_command_change=0.)
    else:
        output, diagnostic = _project(positions, velocities, history, command, gains, delays, masses, drags,
            expanded, radius, wall_padding, max_speeds, dt=dt, substeps=substeps, config=config)
    diagnostic.update(current_head_min_margin_m=current_margin,
        current_head_already_overlapping=current_margin < 0.,
        checked_time_samples=config.horizon * (substeps + 1),
        current_head_not_retroactively_certified=True, future_wall_model="same causal constant-rate extrapolation",
        safety_scope="point-parameter free-motion discrete samples only; no uncertainty/backup/recursive guarantee")
    return output, diagnostic
