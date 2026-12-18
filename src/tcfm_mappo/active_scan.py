"""Ordinary slow sensing motions with pair and estimated-entry constraints."""

import torch

from .safety import _project_halfspace


def sensing_targets(initial, origin, direction, entry, lateral_center, mode, elapsed,
                    speed=.08, standoff=.12, spacing=.18):
    if mode not in {"hold", "rigid", "column"}:
        raise ValueError("Unknown sensing motion")
    normal = torch.stack([-direction[:, 1], direction[:, 0]], -1)
    local_x = ((initial - origin[:, None]) * direction[:, None]).sum(-1)
    if mode == "hold":
        return initial.clone()
    if mode == "rigid":
        travel = (entry - standoff - local_x.amax(-1)).clamp_min(0)
        return initial + torch.minimum(travel, torch.full_like(travel, speed * elapsed))[:, None, None] * direction[:, None]
    ranks = torch.argsort(torch.argsort(-local_x, dim=1), dim=1)
    goal_x = entry[:, None] - standoff - spacing * ranks
    goal = origin[:, None] + goal_x[..., None] * direction[:, None] + lateral_center[:, None, None] * normal[:, None]
    delta = goal - initial
    fraction = (speed * elapsed / torch.linalg.vector_norm(delta, dim=-1).clamp_min(1e-9)).clamp(max=1)
    return initial + fraction[..., None] * delta


def filter_sensing_forces(positions, velocities, nominal, origin, direction, entry,
                         masses, radius=.07, pair_margin=.02, standoff=.12,
                         k0=16., k1=8., iterations=12):
    """Approximate halfspace projection, not a recursive-feasibility guarantee."""
    batch, n, _ = positions.shape
    normals, bounds = [], []
    for i in range(n):
        for j in range(i + 1, n):
            dp = positions[:, i] - positions[:, j]
            dv = velocities[:, i] - velocities[:, j]
            normal = torch.zeros_like(positions)
            normal[:, i] = 2 * dp / masses[i]
            normal[:, j] = -2 * dp / masses[j]
            bound = -2 * dv.square().sum(-1) - k1 * 2 * (dp * dv).sum(-1) - k0 * (dp.square().sum(-1) - (2 * radius + pair_margin) ** 2)
            normals.append(normal)
            bounds.append(bound)
    longitudinal = ((positions - origin[:, None]) * direction[:, None]).sum(-1)
    speed = (velocities * direction[:, None]).sum(-1)
    for i in range(n):
        normal = torch.zeros_like(positions)
        normal[:, i] = -direction / masses[i]
        normals.append(normal)
        bounds.append(k1 * speed[:, i] - k0 * (entry - standoff - longitudinal[:, i]))
    normals, bounds = torch.stack(normals, 1), torch.stack(bounds, 1)
    force = nominal.clamp(-1, 1).clone()
    active = torch.ones(batch, dtype=torch.bool, device=positions.device)
    for _ in range(iterations):
        for i in range(bounds.shape[1]):
            force = _project_halfspace(force, normals[:, i], bounds[:, i], active, 1.)
    residual = torch.relu(bounds - (normals * force[:, None]).sum((-1, -2))).amax(-1)
    return force, residual
