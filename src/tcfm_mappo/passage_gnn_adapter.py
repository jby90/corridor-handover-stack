"""Frozen interface adapter for the ICRA 2022 passage GNN policy."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .passage_gnn_harness import InferenceMode, passage_action


@dataclass(frozen=True)
class PassageGNNAdapterConfig:
    upstream_agent_radius: float = 0.25
    control_period: float = 0.25
    upstream_max_velocity: float = 1.5
    upstream_max_acceleration: float = 1.0
    communication_radius: float = 2.0
    inference_mode: InferenceMode = "ros_gaussian"
    goal_extension: float = 0.0


def _swap_longitudinal_lateral(vectors: torch.Tensor) -> torch.Tensor:
    """Map common [longitudinal, lateral] vectors to upstream [x, y]."""
    return vectors.flip(-1)


def passage_gnn_transfer_action(
    scenario,
    model: torch.nn.Module,
    config: PassageGNNAdapterConfig = PassageGNNAdapterConfig(),
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run a frozen upstream policy through a similarity-scaled task adapter.

    Only coordinates, physical units and per-agent current-stage goals are adapted.
    The returned first two channels are canonical-frame forces for the common VMAS
    action contract; the remaining communication channels are zero.
    """
    positions_world = torch.stack(
        [agent.state.pos for agent in scenario.world.agents], dim=1
    )
    velocities_world = torch.stack(
        [agent.state.vel for agent in scenario.world.agents], dim=1
    )
    batch = torch.arange(scenario.world.batch_dim, device=scenario.world.device)
    target_centers = (
        scenario.waypoint_positions[batch, scenario.stage]
        + config.goal_extension * scenario.corridor_direction
    )
    goal_world = target_centers[:, None] + scenario.current_assigned_slots

    relative_positions = positions_world - scenario.corridor_center[:, None]
    relative_goals = goal_world - scenario.corridor_center[:, None]
    positions_canonical = scenario._to_corridor_frame(relative_positions)
    goals_canonical = scenario._to_corridor_frame(relative_goals)
    velocities_canonical = scenario._to_corridor_frame(velocities_world)

    scale = config.upstream_agent_radius / scenario.agent_radius
    positions_upstream = _swap_longitudinal_lateral(positions_canonical) * scale
    goals_upstream = _swap_longitudinal_lateral(goals_canonical) * scale
    velocities_upstream = _swap_longitudinal_lateral(velocities_canonical) * scale
    features = torch.cat(
        (
            goals_upstream - positions_upstream,
            positions_upstream,
            positions_upstream + velocities_upstream,
        ),
        dim=-1,
    )
    logits = model(
        positions_upstream,
        features,
        positions_upstream.new_tensor([config.communication_radius]),
    )
    desired_velocity = passage_action(logits, config.inference_mode)
    acceleration_upstream = (
        (desired_velocity - velocities_upstream) / config.control_period
    ).clamp(-config.upstream_max_acceleration, config.upstream_max_acceleration)
    acceleration_canonical = _swap_longitudinal_lateral(
        acceleration_upstream / scale
    ).clamp(-1.0, 1.0)
    action = torch.cat(
        (
            acceleration_canonical,
            torch.zeros(
                (*acceleration_canonical.shape[:-1], 4),
                device=acceleration_canonical.device,
                dtype=acceleration_canonical.dtype,
            ),
        ),
        dim=-1,
    )
    diagnostics = {
        "similarity_scale": positions_upstream.new_full(
            (scenario.world.batch_dim,), float(scale)
        ),
        "desired_velocity_upstream": desired_velocity,
        "acceleration_upstream": acceleration_upstream,
        "goal_upstream": goals_upstream,
    }
    return action, diagnostics
