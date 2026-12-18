"""Auditable closed-loop harness for the ICRA 2022 passage GNN export."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Literal

import torch


InferenceMode = Literal["ros_gaussian", "ros_mean", "beta_mean"]


@dataclass(frozen=True)
class NativePassageConfig:
    num_envs: int = 64
    n_agents: int = 5
    horizon: int = 500
    dt: float = 0.05
    world_width: float = 4.0
    world_height: float = 6.0
    wall_width: float = 0.3
    gap_length: float = 1.0
    agent_radius: float = 0.25
    formation_scale: float = 0.6
    placement_keepout_border: float = 1.0
    placement_keepout_wall: float = 1.5
    max_velocity: float = 1.5
    max_acceleration: float = 1.0
    communication_radius: float = 2.0
    waypoint_tolerance: float = 0.1


def _rotated_formation(config: NativePassageConfig, count: int) -> torch.Tensor:
    if config.n_agents != 5:
        raise ValueError("The authors' native formation is defined for five robots")
    template = config.formation_scale * torch.tensor(
        [[-1.0, -1.0], [-1.0, 1.0], [0.0, 0.0], [1.0, -1.0], [1.0, 1.0]]
    )
    theta = -torch.pi + 2.0 * torch.pi * torch.rand(count)
    cosine, sine = theta.cos(), theta.sin()
    rotations = torch.stack(
        (
            torch.stack((cosine, -sine), dim=-1),
            torch.stack((sine, cosine), dim=-1),
        ),
        dim=-2,
    )
    return torch.bmm(template.expand(count, -1, -1), rotations)


def sample_native_starts_goals(
    config: NativePassageConfig, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    count = config.num_envs
    starts = _rotated_formation(config, count)
    goals = _rotated_formation(config, count)
    x_bound = config.world_width / 2.0 - config.placement_keepout_border
    y_bound = config.world_height / 2.0 - config.placement_keepout_border
    starts[..., 0] += (-x_bound + 2.0 * x_bound * torch.rand(count))[:, None]
    starts[..., 1] += (
        -y_bound
        + (y_bound - config.placement_keepout_wall) * torch.rand(count)
    )[:, None]
    goals[..., 0] += (-x_bound + 2.0 * x_bound * torch.rand(count))[:, None]
    goals[..., 1] += (
        config.placement_keepout_wall
        + (y_bound - config.placement_keepout_wall) * torch.rand(count)
    )[:, None]
    return starts, goals


def rectangle_distances(positions: torch.Tensor, config: NativePassageConfig) -> torch.Tensor:
    rectangles = (
        (
            (config.gap_length / 2.0, -config.wall_width / 2.0),
            (config.world_width / 2.0, config.wall_width / 2.0),
        ),
        (
            (-config.world_width / 2.0, -config.wall_width / 2.0),
            (-config.gap_length / 2.0, config.wall_width / 2.0),
        ),
    )
    distances = []
    for lower, upper in rectangles:
        lower_tensor = positions.new_tensor(lower)
        upper_tensor = positions.new_tensor(upper)
        outside = torch.maximum(
            torch.maximum(lower_tensor - positions, positions - upper_tensor),
            torch.zeros_like(positions),
        )
        distances.append(torch.linalg.vector_norm(outside, dim=-1))
    return torch.stack(distances, dim=-1)


def passage_action(logits: torch.Tensor, mode: InferenceMode) -> torch.Tensor:
    first, second = torch.chunk(logits, 2, dim=-1)
    if mode == "ros_gaussian":
        return (first + second.exp() * torch.randn_like(first)).clamp(-1.5, 1.5)
    if mode == "ros_mean":
        return first.clamp(-1.5, 1.5)
    if mode == "beta_mean":
        alpha = torch.nn.functional.softplus(first) + 1.0
        beta = torch.nn.functional.softplus(second) + 1.0
        return -1.5 + 3.0 * alpha / (alpha + beta)
    raise ValueError(f"Unknown inference mode: {mode}")


def _minimum_pair_distance(positions: torch.Tensor) -> torch.Tensor:
    distances = torch.cdist(positions, positions)
    diagonal = torch.eye(positions.shape[1], dtype=torch.bool)[None]
    return distances.masked_fill(diagonal, torch.inf).amin(dim=(1, 2))


def run_native_passage(
    model: torch.nn.Module,
    config: NativePassageConfig,
    seed: int,
    mode: InferenceMode,
) -> tuple[dict, dict[str, torch.Tensor]]:
    positions, goals = sample_native_starts_goals(config, seed)
    velocities = torch.zeros_like(positions)
    states = torch.zeros((config.num_envs, config.n_agents), dtype=torch.long)
    completed = torch.zeros(config.num_envs, dtype=torch.bool)
    first_completion = torch.full((config.num_envs,), config.horizon, dtype=torch.long)
    agent_contact = torch.zeros(config.num_envs, dtype=torch.bool)
    wall_contact = torch.zeros(config.num_envs, dtype=torch.bool)
    minimum_pair = _minimum_pair_distance(positions)
    minimum_wall = rectangle_distances(positions, config).amin((1, 2))
    trajectories = [positions.clone()]
    state_history = []
    agent_contact_history = []
    wall_contact_history = []
    started = time.perf_counter()

    for step in range(config.horizon):
        features = torch.cat((goals - positions, positions, positions + velocities), dim=-1)
        logits = model(
            positions,
            features,
            positions.new_tensor([config.communication_radius]),
        )
        desired_velocity = passage_action(logits, mode)
        acceleration = ((desired_velocity - velocities) / config.dt).clamp(
            -config.max_acceleration, config.max_acceleration
        )
        possible_velocity = velocities + acceleration * config.dt
        previous_positions = positions.clone()
        next_positions = positions.clone()
        step_agent_contact = torch.zeros(config.num_envs, dtype=torch.bool)

        for agent_index in range(config.n_agents):
            proposal = next_positions.clone()
            proposal[:, agent_index] += possible_velocity[:, agent_index] * config.dt
            distances = torch.linalg.vector_norm(
                proposal[:, agent_index, None] - proposal, dim=-1
            )
            distances[:, agent_index] = torch.inf
            collision = distances.amin(dim=1) <= 2.0 * config.agent_radius
            next_positions[~collision, agent_index] = proposal[~collision, agent_index]
            step_agent_contact |= collision

        obstacle_distances = rectangle_distances(next_positions, config)
        step_wall_contact_by_agent = (
            obstacle_distances.amin(dim=-1) <= config.agent_radius
        )
        positions[~step_wall_contact_by_agent] = next_positions[~step_wall_contact_by_agent]
        velocities = (positions - previous_positions) / config.dt
        positions[..., 0].clamp_(-config.world_width / 2.0, config.world_width / 2.0)
        positions[..., 1].clamp_(-config.world_height / 2.0, config.world_height / 2.0)

        offset = config.wall_width / 2.0 + config.agent_radius
        targets = goals.clone()
        targets[states == 0] = positions.new_tensor([0.0, -offset])
        targets[states == 1] = positions.new_tensor([0.0, offset])
        target_distance = torch.linalg.vector_norm(targets - positions, dim=-1)
        states[states == 3] = 4
        advance = (states < 3) & (target_distance < config.waypoint_tolerance)
        states[advance] += 1
        now_complete = (states == 4).all(dim=1)
        newly_complete = now_complete & ~completed
        first_completion[newly_complete] = step + 1
        completed |= now_complete

        step_wall_contact = step_wall_contact_by_agent.any(dim=1)
        agent_contact |= step_agent_contact
        wall_contact |= step_wall_contact
        minimum_pair = torch.minimum(minimum_pair, _minimum_pair_distance(positions))
        minimum_wall = torch.minimum(
            minimum_wall, rectangle_distances(positions, config).amin((1, 2))
        )
        trajectories.append(positions.clone())
        state_history.append(states.clone())
        agent_contact_history.append(step_agent_contact)
        wall_contact_history.append(step_wall_contact)

    unsafe = agent_contact | wall_contact
    summary = {
        "seed": seed,
        "inference_mode": mode,
        "config": asdict(config),
        "episodes": config.num_envs,
        "complete": int(completed.sum()),
        "attempt_contact_free_complete": int((completed & ~unsafe).sum()),
        "agent_contact_attempt_episodes": int(agent_contact.sum()),
        "wall_contact_attempt_episodes": int(wall_contact.sum()),
        "mean_steps_capped": float(first_completion.float().mean()),
        "minimum_executed_pair_center_distance": float(minimum_pair.min()),
        "minimum_executed_wall_center_distance": float(minimum_wall.min()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    traces = {
        "positions": torch.stack(trajectories, dim=1),
        "goals": goals,
        "states": torch.stack(state_history, dim=1),
        "agent_contact_attempt": torch.stack(agent_contact_history, dim=1),
        "wall_contact_attempt": torch.stack(wall_contact_history, dim=1),
        "completed": completed,
        "first_completion": first_completion,
    }
    return summary, traces

