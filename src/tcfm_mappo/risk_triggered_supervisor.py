"""Geometric risk prediction and hysteretic recovery triggering."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


def continuous_pair_prediction(
    positions: Tensor,
    velocities: Tensor,
    horizon: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return continuous-time closest pair distances and their arrival times."""
    if positions.shape != velocities.shape or positions.ndim != 3 or positions.shape[-1] != 2:
        raise ValueError("positions and velocities must have shape [batch, agents, 2]")
    if horizon.shape != positions.shape[:1]:
        raise ValueError("horizon must have shape [batch]")
    relative_position = positions[:, :, None] - positions[:, None, :]
    relative_velocity = velocities[:, :, None] - velocities[:, None, :]
    speed_squared = relative_velocity.square().sum(-1)
    arrival = -(
        relative_position * relative_velocity
    ).sum(-1) / speed_squared.clamp_min(1e-8)
    arrival = arrival.clamp_min(0.0).minimum(horizon[:, None, None])
    predicted = relative_position + arrival[..., None] * relative_velocity
    distance = torch.linalg.vector_norm(predicted, dim=-1)
    diagonal = torch.eye(
        positions.shape[1], dtype=torch.bool, device=positions.device
    )[None]
    distance = distance.masked_fill(diagonal, torch.inf)
    arrival = arrival.masked_fill(diagonal, 0.0)
    return distance, arrival


def delay_aware_horizon(
    selected_delay: Tensor,
    identified: Tensor,
    *,
    dt: float,
    minimum_steps: int = 1,
) -> Tensor:
    """Use the longest identified command delay as a conservative lookahead."""
    if selected_delay.shape != identified.shape or selected_delay.ndim != 2:
        raise ValueError("selected_delay and identified must have shape [batch, agents]")
    if dt <= 0 or minimum_steps < 1:
        raise ValueError("dt and minimum_steps must be positive")
    steps = torch.where(
        identified,
        selected_delay.to(torch.long) + 1,
        torch.full_like(selected_delay, minimum_steps),
    ).amax(dim=1)
    return steps.to(torch.float32) * dt


def geometric_risk(
    positions: Tensor,
    velocities: Tensor,
    horizon: Tensor,
    *,
    pair_threshold: float,
) -> tuple[Tensor, Tensor]:
    """Flag environments whose constant-velocity pair clearance is too small."""
    if pair_threshold <= 0:
        raise ValueError("pair_threshold must be positive")
    distances, _ = continuous_pair_prediction(positions, velocities, horizon)
    minimum = distances.amin(dim=(1, 2))
    return minimum < pair_threshold, minimum


@dataclass(frozen=True)
class RiskSupervisorConfig:
    pair_threshold: float = 0.18
    hold_steps: int = 10
    stage_only: int | None = 1

    def __post_init__(self) -> None:
        if self.pair_threshold <= 0 or self.hold_steps < 1:
            raise ValueError("invalid risk-supervisor configuration")


class HystereticRiskTrigger:
    """Hold recovery for a fixed interval after each geometric-risk event."""

    def __init__(self, batch_size: int, config: RiskSupervisorConfig, device="cpu") -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.config = config
        self.remaining = torch.zeros(batch_size, dtype=torch.long, device=device)

    def update(self, risk: Tensor, stage: Tensor) -> Tensor:
        if risk.shape != self.remaining.shape or stage.shape != self.remaining.shape:
            raise ValueError("risk and stage must have shape [batch]")
        eligible = risk
        if self.config.stage_only is not None:
            eligible = eligible & (stage == self.config.stage_only)
        self.remaining = torch.where(
            eligible,
            torch.full_like(self.remaining, self.config.hold_steps),
            torch.clamp(self.remaining - 1, min=0),
        )
        return self.remaining > 0


def pair_separation_force(
    positions: Tensor,
    velocities: Tensor,
    *,
    desired_distance: float,
    stiffness: float,
    damping: float,
) -> Tensor:
    """Construct equal-and-opposite pair forces with zero centroid impulse."""
    if positions.shape != velocities.shape or positions.ndim != 3 or positions.shape[-1] != 2:
        raise ValueError("positions and velocities must have shape [batch, agents, 2]")
    if desired_distance <= 0 or stiffness < 0 or damping < 0:
        raise ValueError("invalid separation-force parameters")
    relative_position = positions[:, :, None] - positions[:, None, :]
    distance = torch.linalg.vector_norm(relative_position, dim=-1)
    direction = relative_position / distance.clamp_min(1e-6)[..., None]
    relative_velocity = velocities[:, :, None] - velocities[:, None, :]
    radial_velocity = (relative_velocity * direction).sum(-1)
    penetration = (desired_distance - distance).clamp_min(0.0)
    magnitude = stiffness * penetration + damping * (-radial_velocity).clamp_min(0.0)
    upper = torch.triu(
        torch.ones_like(distance, dtype=torch.bool), diagonal=1
    )
    pair_force = magnitude[..., None] * direction * upper[..., None]
    return pair_force.sum(2) - pair_force.sum(1)
