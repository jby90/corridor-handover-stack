"""Causal current-state features for the fixed-action counterfactual probes."""

from __future__ import annotations

import torch


FEATURE_NAMES = (
    "stage", "mean_forward_speed", "forward_speed_std",
    "min_pair_distance", "max_pair_closing_speed", "min_cpa_distance_04s",
    "center_entrance_gap", "lateral_spread_rms", "observed_width",
    "estimated_gain_min", "estimated_gain_spread", "estimated_delay_spread_steps",
    "identified_fraction", "queued_command_change_rms",
)


def state_features(
    positions, velocities, direction, corridor_center, observed_width, stage,
    estimated_gains, estimated_delays, identified, command_history,
):
    """Use measured state and historical commands; future channel tables are absent."""
    if positions.ndim != 3 or positions.shape[-1] != 2 or positions.shape != velocities.shape:
        raise ValueError("positions and velocities must have matching [batch, agents, 2] shapes")
    batch, agents, _ = positions.shape
    if agents < 2 or direction.shape != (batch, 2):
        raise ValueError("at least two agents and one direction per batch are required")
    direction_norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    if (direction_norm <= 0).any():
        raise ValueError("corridor direction must be nonzero")
    direction = direction / direction_norm
    normal = torch.stack((-direction[:, 1], direction[:, 0]), -1)
    center = positions.mean(1)
    forward_speed = (velocities * direction[:, None]).sum(-1)
    pairs = torch.triu_indices(agents, agents, offset=1, device=positions.device)
    relative = positions[:, pairs[0]] - positions[:, pairs[1]]
    relative_velocity = velocities[:, pairs[0]] - velocities[:, pairs[1]]
    distance = torch.linalg.vector_norm(relative, dim=-1)
    closing = -(relative * relative_velocity).sum(-1) / distance.clamp_min(1e-8)
    # Constant-velocity closest approach is a kinematic feature, not a safety guarantee.
    time_to_cpa = (
        -(relative * relative_velocity).sum(-1)
        / relative_velocity.square().sum(-1).clamp_min(1e-8)
    ).clamp(0, 0.4)
    cpa_distance = torch.linalg.vector_norm(
        relative + time_to_cpa[..., None] * relative_velocity, dim=-1
    )
    center_longitudinal = ((center - corridor_center) * direction).sum(-1)
    lateral = ((positions - center[:, None]) * normal[:, None]).sum(-1)
    queue_change = torch.zeros(batch, device=positions.device, dtype=positions.dtype)
    if len(command_history) >= 2:
        queue_change = (command_history[-1] - command_history[0]).square().mean((1, 2)).sqrt()
    values = (
        stage.to(positions.dtype), forward_speed.mean(1), forward_speed.std(1, unbiased=False),
        distance.min(1).values, closing.max(1).values, cpa_distance.min(1).values,
        -0.6 - center_longitudinal, lateral.square().mean(1).sqrt(), observed_width,
        estimated_gains.min(1).values,
        estimated_gains.max(1).values - estimated_gains.min(1).values,
        (estimated_delays.max(1).values - estimated_delays.min(1).values).to(positions.dtype),
        identified.to(positions.dtype).mean(1), queue_change,
    )
    result = torch.stack(values, 1)
    if result.shape != (batch, len(FEATURE_NAMES)) or not torch.isfinite(result).all():
        raise RuntimeError("feature shape or finite-value check failed")
    return result


def scenario_features(scenario):
    positions = torch.stack([agent.state.pos for agent in scenario.world.agents], 1)
    velocities = torch.stack([agent.state.vel for agent in scenario.world.agents], 1)
    gains, delays = scenario._compensation_parameters()
    return state_features(
        positions, velocities, scenario.corridor_direction, scenario.corridor_center,
        scenario.observed_corridor_width, scenario.stage, gains, delays,
        scenario.capacity_identified, scenario.heterogeneous_channel.command_history,
    )
