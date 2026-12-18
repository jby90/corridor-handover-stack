"""Vectorized no-conflict check equivalent to the local projection geometry."""

import numpy as np

from .joint_queue_projection import affine_free_motion, project_joint_queue_command


def fast_trajectory_margins(reference, walls, radius, wall_padding):
    horizon, robots, _ = reference.shape
    first, second = np.triu_indices(robots, 1)
    pair = np.linalg.norm(reference[:, first] - reference[:, second], axis=-1) - 2*radius
    wall_values = []
    for wall in walls:
        delta = reference - wall['centers'][:, None]
        c, s = np.cos(wall['angles'])[:, None], np.sin(wall['angles'])[:, None]
        local = np.stack((c*delta[..., 0]+s*delta[..., 1], -s*delta[..., 0]+c*delta[..., 1]), axis=-1)
        if wall['width'] > 0:
            q = np.abs(local) - np.array([wall['length'], wall['width']])/2
            distance = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)
        else:
            difference = local.copy()
            difference[..., 0] -= np.clip(local[..., 0], -wall['length']/2, wall['length']/2)
            distance = np.linalg.norm(difference, axis=-1)
        wall_values.append(distance-radius-wall_padding)
    walls_array = np.stack(wall_values, axis=-1).reshape(horizon, -1) if walls else np.empty((horizon, 0))
    return np.concatenate((pair, walls_array), axis=1).reshape(-1)


def fast_project_joint_queue_command(positions, velocities, history, command, gains, delays, masses, drags,
                                     walls, radius, wall_padding, max_speeds, *, dt, substeps, config):
    offset, jacobian, _, _ = affine_free_motion(positions, velocities, history, gains, delays, masses, drags,
                                             dt=dt, substeps=substeps, horizon=config.horizon)
    reference_command = np.repeat(np.asarray(command)[None], config.horizon, axis=0).reshape(-1)
    reference = offset + np.einsum('hnad,d->hna', jacobian, reference_command)
    margin = fast_trajectory_margins(reference, walls, radius, wall_padding).min()
    if margin >= config.clearance + 1e-10:
        return np.asarray(command, dtype=float).copy(), {
            'baseline_min_margin_m': float(margin), 'accepted': False, 'triggered': False,
            'solver': [], 'candidate_min_margin_m': None, 'reason': 'no_predicted_conflict', 'max_command_change': 0.}
    return project_joint_queue_command(positions, velocities, history, command, gains, delays, masses, drags,
                                      walls, radius, wall_padding, max_speeds, dt=dt, substeps=substeps, config=config)
