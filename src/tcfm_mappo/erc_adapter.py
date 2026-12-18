"""Task adapter for the released Event-based Reconfiguration Controller.

This module ports the controller laws rather than the upstream simulator. The
official dimensionless radius ratios are retained while migration is redirected
from a constant heading to the active A/B/C waypoint.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ERCTaskAdapterConfig:
    upstream_robot_radius: float = 0.3
    alpha: float = 8.0
    alert_radius_ratio: float = 3.0
    sensing_radius_ratio: float = 10.0
    desired_distance_ratio: float = 10.0 / 3.0
    reference_speed_ratio: float = 0.5
    formation_weight: float = 1.0
    tailgating_weight: float = 1.0
    obstacle_weight: float = 8.0
    collision_weight: float = 8.0
    epsilon: float = 1e-6
    synchronized_team_event: bool = True


def select_forward_leaders(positions: Tensor, direction: Tensor) -> Tensor:
    """Return the nearest strictly forward robot index, or -1 for leaders."""
    if positions.ndim != 3 or positions.shape[-1] != 2:
        raise ValueError("positions must have shape [batch, agents, 2]")
    if direction.shape != (positions.shape[0], 2):
        raise ValueError("direction must have shape [batch, 2]")
    relative = positions[:, None, :, :] - positions[:, :, None, :]
    forward = (relative * direction[:, None, None, :]).sum(dim=-1)
    eye = torch.eye(positions.shape[1], dtype=torch.bool, device=positions.device)
    forward = forward.masked_fill(eye.unsqueeze(0) | (forward <= 0.0), torch.inf)
    distance, index = forward.min(dim=-1)
    return torch.where(torch.isfinite(distance), index, torch.full_like(index, -1))


def _inverse_distance_repulsion(
    displacement: Tensor,
    alert_radius: float,
    coefficient: float,
    epsilon: float,
) -> Tensor:
    distance = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)
    safe_distance = distance.clamp_min(epsilon)
    active = (distance > epsilon) & (distance < alert_radius)
    magnitude = coefficient * 0.5 * (
        1.0 / safe_distance - 1.0 / alert_radius
    ) / safe_distance.square()
    return torch.where(active, magnitude * displacement / safe_distance, 0.0)


def _corridor_obstacle_repulsion(scenario, positions: Tensor, config: ERCTaskAdapterConfig) -> Tensor:
    """Repel robots from the two oriented wall boxes used by the shared task."""
    direction = scenario.corridor_direction
    normal = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
    relative = positions - scenario.corridor_center[:, None, :]
    longitudinal = (relative * direction[:, None, :]).sum(dim=-1)
    lateral = (relative * normal[:, None, :]).sum(dim=-1)
    half_length = scenario.corridor_length / 2.0
    half_wall = scenario.wall_block_width / 2.0
    wall_center = scenario.corridor_width_batch / 2.0 + half_wall
    alert_radius = config.alert_radius_ratio * scenario.agent_radius
    similarity_scale = (
        scenario.agent_radius / config.upstream_robot_radius
    ) ** 4
    result = torch.zeros_like(positions)

    for sign in (1.0, -1.0):
        wall_lateral = sign * wall_center[:, None]
        local_x = longitudinal
        local_y = lateral - wall_lateral
        nearest_x = local_x.clamp(-half_length, half_length)
        nearest_y = local_y.clamp(-half_wall, half_wall)
        displacement = (
            (local_x - nearest_x)[..., None] * direction[:, None, :]
            + (local_y - nearest_y)[..., None] * normal[:, None, :]
        )
        result += _inverse_distance_repulsion(
            displacement,
            alert_radius,
            config.obstacle_weight * similarity_scale,
            config.epsilon,
        )

    boundary_distance = scenario.y_semidim - positions[..., 1].abs()
    boundary_displacement = torch.zeros_like(positions)
    boundary_displacement[..., 1] = -positions[..., 1].sign() * boundary_distance
    result += _inverse_distance_repulsion(
        boundary_displacement,
        alert_radius,
        config.obstacle_weight * similarity_scale,
        config.epsilon,
    )
    return result


def _agent_repulsion(positions: Tensor, radius: float, config: ERCTaskAdapterConfig) -> Tensor:
    displacement = positions[:, :, None, :] - positions[:, None, :, :]
    distance = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True)
    alert_radius = config.alert_radius_ratio * radius
    safe_distance = distance.clamp_min(config.epsilon)
    eye = torch.eye(positions.shape[1], dtype=torch.bool, device=positions.device)
    active = (
        (distance > config.epsilon)
        & (distance < alert_radius)
        & ~eye.view(1, positions.shape[1], positions.shape[1], 1)
    )
    similarity_scale = (radius / config.upstream_robot_radius) ** 4
    magnitude = config.collision_weight * similarity_scale * 2.0 * (
        1.0 / safe_distance - 1.0 / alert_radius
    ) / safe_distance.square()
    return torch.where(
        active, magnitude * displacement / safe_distance, 0.0
    ).sum(dim=2)


def erc_task_action(
    scenario,
    config: ERCTaskAdapterConfig = ERCTaskAdapterConfig(),
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute bounded VMAS actions and ERC mode diagnostics."""
    positions = torch.stack([agent.state.pos for agent in scenario.world.agents], dim=1)
    velocities = torch.stack([agent.state.vel for agent in scenario.world.agents], dim=1)
    batch = positions.shape[0]
    batch_ids = torch.arange(batch, device=positions.device)
    center = positions.mean(dim=1)
    target = scenario.waypoint_positions[batch_ids, scenario.stage]
    target_delta = target - center
    direction = target_delta / torch.linalg.vector_norm(
        target_delta, dim=-1, keepdim=True
    ).clamp_min(config.epsilon)

    task = scenario._current_task_command()
    scale = torch.ones(batch, device=positions.device)
    local_slots = scenario._weighted_local_slots(task, scale)
    slots = scenario._rotate_local_slots(local_slots, direction)
    formation_velocity = config.formation_weight * positions.shape[1] * (
        slots - (positions - center[:, None, :])
    )

    relative_corridor = positions - scenario.corridor_center[:, None, :]
    corridor_longitudinal = (
        relative_corridor * scenario.corridor_direction[:, None, :]
    ).sum(dim=-1)
    half_length = scenario.corridor_length / 2.0
    sensing_range = config.sensing_radius_ratio * scenario.agent_radius
    agent_obstacle_ahead = (
        (corridor_longitudinal >= -half_length - sensing_range)
        & (corridor_longitudinal <= half_length)
    )
    narrow = scenario.observed_corridor_width <= config.alpha * scenario.agent_radius
    if config.synchronized_team_event:
        center_longitudinal = (
            (center - scenario.corridor_center) * scenario.corridor_direction
        ).sum(dim=-1)
        team_obstacle_ahead = (
            (center_longitudinal >= -half_length - sensing_range)
            & (center_longitudinal <= half_length)
        )
        tailgating = (team_obstacle_ahead & narrow)[:, None].expand_as(
            agent_obstacle_ahead
        )
    else:
        tailgating = agent_obstacle_ahead & narrow[:, None]

    leader_indices = select_forward_leaders(positions, direction)
    valid_leader = leader_indices >= 0
    gather = leader_indices.clamp_min(0)[..., None].expand(-1, -1, 2)
    leader_position = torch.gather(positions, 1, gather)
    leader_velocity = torch.gather(velocities, 1, gather)
    leader_direction = leader_velocity / torch.linalg.vector_norm(
        leader_velocity, dim=-1, keepdim=True
    ).clamp_min(config.epsilon)
    stationary = torch.linalg.vector_norm(leader_velocity, dim=-1) <= config.epsilon
    leader_direction = torch.where(
        stationary[..., None], direction[:, None, :], leader_direction
    )
    desired_distance = config.desired_distance_ratio * scenario.agent_radius
    tail_velocity = config.tailgating_weight * (
        leader_position
        - positions
        - desired_distance * leader_direction
        + leader_velocity
    )
    tail_velocity = torch.where(valid_leader[..., None], tail_velocity, 0.0)

    migration = (
        config.reference_speed_ratio * scenario.max_speed * direction[:, None, :]
    ).expand_as(positions)
    obstacle = _corridor_obstacle_repulsion(scenario, positions, config)
    collision = _agent_repulsion(positions, scenario.agent_radius, config)
    shape_velocity = torch.where(
        tailgating[..., None], tail_velocity, formation_velocity
    )
    desired_velocity = migration + shape_velocity + obstacle + collision
    world_force = ((desired_velocity - velocities) / scenario.world.dt).clamp(-1.0, 1.0)
    communication = torch.zeros(
        batch, positions.shape[1], scenario.world.dim_c,
        device=positions.device, dtype=positions.dtype,
    )
    action = torch.cat([world_force, communication], dim=-1)
    diagnostics = {
        "tailgating": tailgating,
        "leader_indices": leader_indices,
        "migration": migration,
        "formation_velocity": formation_velocity,
        "tail_velocity": tail_velocity,
        "obstacle_repulsion": obstacle,
        "agent_repulsion": collision,
        "requested_world_force": world_force,
    }
    return action, diagnostics
