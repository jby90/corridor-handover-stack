"""Paper-derived velocity-space liveness projection baseline.

This is an independent implementation of the nearest liveness-set projection
used by LIVEPOINT and the discrete-time CBF social-mini-game work. It is not
the authors' official implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .risk_triggered_supervisor import continuous_pair_prediction


@dataclass(frozen=True)
class LivenessProjectionConfig:
    pair_threshold: float = 0.17
    zeta: float = 2.0
    lookahead_steps: int = 1
    projection_iterations: int = 3
    stage_only: int | None = 1

    def __post_init__(self) -> None:
        if self.pair_threshold <= 0 or self.zeta < 1:
            raise ValueError("pair_threshold must be positive and zeta at least one")
        if self.lookahead_steps < 1 or self.projection_iterations < 1:
            raise ValueError("lookahead and projection iterations must be positive")


def project_two_speeds_to_liveness(
    preferred: Tensor,
    *,
    zeta: float,
) -> tuple[Tensor, Tensor]:
    """Project two non-negative speeds to the nearest ordering halfspace.

    The feasible set is the union ``v0 >= zeta*v1`` or
    ``v1 >= zeta*v0``. Ties deterministically give the first speed priority.
    """
    if preferred.shape[-1] != 2:
        raise ValueError("preferred must end in a two-speed dimension")
    if zeta < 1 or not torch.isfinite(preferred).all() or (preferred < 0).any():
        raise ValueError("speeds must be finite and non-negative; zeta >= 1")

    first_normal = preferred.new_tensor([1.0, -zeta])
    second_normal = preferred.new_tensor([-zeta, 1.0])

    def project(normal: Tensor) -> Tensor:
        value = (preferred * normal).sum(dim=-1, keepdim=True)
        correction = torch.relu(-value) / normal.square().sum()
        return (preferred + correction * normal).clamp_min(0.0)

    first = project(first_normal)
    second = project(second_normal)
    first_cost = (first - preferred).square().sum(dim=-1)
    second_cost = (second - preferred).square().sum(dim=-1)
    choose_first = first_cost <= second_cost
    projected = torch.where(choose_first[..., None], first, second)
    return projected, choose_first


def project_pairwise_liveness_velocities(
    positions: Tensor,
    velocities: Tensor,
    desired_velocities: Tensor,
    eligible: Tensor,
    *,
    dt: float,
    config: LivenessProjectionConfig,
    fallback_direction: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Preserve desired headings while projecting risky pair speeds."""
    if positions.shape != velocities.shape or positions.shape != desired_velocities.shape:
        raise ValueError("position, velocity, and desired velocity shapes must match")
    if positions.ndim != 3 or positions.shape[-1] != 2:
        raise ValueError("states must have shape [batch, agents, 2]")
    if eligible.shape != positions.shape[:1] or dt <= 0:
        raise ValueError("eligible must have shape [batch] and dt must be positive")

    batch, agents, _ = positions.shape
    horizon = torch.full(
        (batch,), config.lookahead_steps * dt,
        device=positions.device,
        dtype=positions.dtype,
    )
    predicted_distance, _ = continuous_pair_prediction(
        positions, velocities, horizon
    )
    risky = predicted_distance < config.pair_threshold
    risky &= torch.triu(
        torch.ones(agents, agents, dtype=torch.bool, device=positions.device),
        diagonal=1,
    )[None]
    risky &= eligible[:, None, None]

    preferred_speed = torch.linalg.vector_norm(desired_velocities, dim=-1)
    direction = desired_velocities / preferred_speed.clamp_min(1e-8)[..., None]
    current_speed = torch.linalg.vector_norm(velocities, dim=-1)
    current_direction = velocities / current_speed.clamp_min(1e-8)[..., None]
    direction = torch.where(
        (preferred_speed > 1e-6)[..., None], direction, current_direction
    )
    if fallback_direction is None:
        fallback_direction = positions.new_tensor([1.0, 0.0]).expand(batch, 2)
    if fallback_direction.shape == (batch, 2):
        fallback_direction = fallback_direction[:, None].expand(batch, agents, 2)
    if fallback_direction.shape != positions.shape:
        raise ValueError("fallback_direction must be [batch, 2] or match positions")
    fallback_direction = fallback_direction / torch.linalg.vector_norm(
        fallback_direction, dim=-1, keepdim=True
    ).clamp_min(1e-8)
    direction = torch.where(
        ((preferred_speed > 1e-6) | (current_speed > 1e-6))[..., None],
        direction,
        fallback_direction,
    )

    projected_speed = preferred_speed.clone()
    first_priority = torch.zeros(batch, agents, agents, dtype=torch.bool, device=positions.device)
    for _ in range(config.projection_iterations):
        for left in range(agents):
            for right in range(left + 1, agents):
                active = risky[:, left, right]
                pair = torch.stack(
                    (projected_speed[:, left], projected_speed[:, right]), dim=-1
                )
                projected_pair, choose_first = project_two_speeds_to_liveness(
                    pair, zeta=config.zeta
                )
                projected_speed[:, left] = torch.where(
                    active, projected_pair[:, 0], projected_speed[:, left]
                )
                projected_speed[:, right] = torch.where(
                    active, projected_pair[:, 1], projected_speed[:, right]
                )
                first_priority[:, left, right] = active & choose_first

    projected_velocity = direction * projected_speed[..., None]
    pair_count = risky.sum(dim=(1, 2)).to(positions.dtype)
    minimum = predicted_distance.amin(dim=(1, 2))
    return projected_velocity, {
        "active_pair_count": pair_count,
        "minimum_predicted_pair_distance": minimum,
        "preferred_speed": preferred_speed,
        "projected_speed": projected_speed,
        "first_priority_count": first_priority.sum(dim=(1, 2)).to(positions.dtype),
        "velocity_intervention": torch.linalg.vector_norm(
            projected_velocity - desired_velocities, dim=-1
        ).mean(dim=-1),
    }
