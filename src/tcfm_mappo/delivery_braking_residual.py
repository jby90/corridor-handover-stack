"""Development-only pairwise braking-envelope heuristic for frozen-policy pilots."""

from __future__ import annotations

import torch
from torch import Tensor

from .queue_predictive_barrier import predict_queue_aligned_state


def queued_braking_margin(
    positions: Tensor,
    velocities: Tensor,
    command_history: list[Tensor],
    gains: Tensor,
    delays: Tensor,
    masses: Tensor,
    *,
    dt: float,
    robot_diameter: float = 0.14,
    acceleration_fraction: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """Nominal queued-command rollout followed by a scalar stopping-distance test.

    The result is not a certified reachable-set lower bound: future commands,
    noise, holds, drag, and inter-robot/wall contacts are not enclosed.
    """
    if robot_diameter <= 0 or not 0 < acceleration_fraction <= 1:
        raise ValueError("invalid braking-envelope parameters")
    if masses.shape != (positions.shape[1],):
        raise ValueError("masses must have one entry per robot")
    predicted_position, predicted_velocity, horizon = predict_queue_aligned_state(
        positions,
        velocities,
        command_history,
        torch.zeros_like(positions),
        gains,
        delays,
        dt=dt,
        masses=masses,
    )
    relative_position = predicted_position[:, :, None] - predicted_position[:, None, :]
    distance = torch.linalg.vector_norm(relative_position, dim=-1)
    direction = relative_position / distance.clamp_min(1e-6)[..., None]
    relative_velocity = predicted_velocity[:, :, None] - predicted_velocity[:, None, :]
    closing_speed = (-(relative_velocity * direction).sum(-1)).clamp_min(0.0)
    acceleration = gains / masses[None]
    pair_braking_acceleration = acceleration_fraction * (
        acceleration[:, :, None] + acceleration[:, None, :]
    )
    stopping_distance = closing_speed.square() / (
        2.0 * pair_braking_acceleration.clamp_min(1e-3)
    )
    margin = distance - robot_diameter - stopping_distance
    upper = torch.triu(
        torch.ones_like(margin, dtype=torch.bool), diagonal=1
    )
    return margin.masked_fill(~upper, torch.inf), horizon


def braking_pair_residual(
    positions: Tensor,
    braking_margin: Tensor,
    *,
    target_margin: float = 0.03,
    force_gain: float = 15.0,
    max_pair_force: float = 0.5,
) -> Tensor:
    """Add equal-and-opposite force where the heuristic stopping margin is low."""
    if target_margin < 0 or force_gain < 0 or max_pair_force < 0:
        raise ValueError("invalid residual gains")
    if braking_margin.shape != (positions.shape[0], positions.shape[1], positions.shape[1]):
        raise ValueError("braking margin must have shape [batch, robots, robots]")
    relative = positions[:, :, None] - positions[:, None, :]
    distance = torch.linalg.vector_norm(relative, dim=-1)
    direction = relative / distance.clamp_min(1e-6)[..., None]
    magnitude = (force_gain * (target_margin - braking_margin).clamp_min(0.0)).clamp_max(
        max_pair_force
    )
    magnitude = torch.where(torch.isfinite(magnitude), magnitude, torch.zeros_like(magnitude))
    pair_force = magnitude[..., None] * direction
    return pair_force.sum(2) - pair_force.sum(1)
