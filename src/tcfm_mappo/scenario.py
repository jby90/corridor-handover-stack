"""VMAS scenario for task-conditioned continuous formation morphing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List

import torch
from torch import Tensor

from vmas.simulator.core import Agent, Box, Entity, Landmark, Line, Sphere, World
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.sensors import Lidar
from vmas.simulator.utils import Color, ScenarioUtils, LINE_MIN_DIST

from .formation import (
    assigned_slots,
    deform_grid_slots,
    deform_row_count,
    harden_assignment,
    lower_confidence_capacity,
    minimal_column_projection,
    path_crossing_count,
    refine_assignment_by_pair_swaps,
    sinkhorn_assignment,
)
from .reference_benchmark import load_projection_library, lookup_safe_projection
from .safety import contact_safe_funnel_slope, project_cbf_forces, project_qp_cbf_forces


class Scenario(BaseScenario):
    """Sequential waypoint mission with task and geometry formation demands."""

    TEMPLATE_WEDGE = 0
    TEMPLATE_ABREAST = 1
    TEMPLATE_COLUMN = 2
    N_TEMPLATES = 3

    TRAIN_TASK_SEQUENCES = (
        (TEMPLATE_WEDGE, TEMPLATE_COLUMN, TEMPLATE_ABREAST),
        (TEMPLATE_ABREAST, TEMPLATE_COLUMN, TEMPLATE_WEDGE),
        (TEMPLATE_COLUMN, TEMPLATE_WEDGE, TEMPLATE_ABREAST),
        (TEMPLATE_WEDGE, TEMPLATE_ABREAST, TEMPLATE_COLUMN),
    )
    OOD_TASK_SEQUENCES = (
        (TEMPLATE_ABREAST, TEMPLATE_WEDGE, TEMPLATE_COLUMN),
        (TEMPLATE_COLUMN, TEMPLATE_ABREAST, TEMPLATE_WEDGE),
    )
    PASSAGE_TASK_SEQUENCES = (
        (TEMPLATE_WEDGE, TEMPLATE_COLUMN, TEMPLATE_ABREAST),
        (TEMPLATE_ABREAST, TEMPLATE_COLUMN, TEMPLATE_WEDGE),
    )

    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        self.n_agents = kwargs.pop("n_agents", 5)
        self.agent_radius = kwargs.pop("agent_radius", 0.07)
        self.corridor_width = kwargs.pop("corridor_width", 0.34)
        self.corridor_length = kwargs.pop("corridor_length", 1.2)
        self.geometry_split = kwargs.pop("geometry_split", "fixed")
        self.task_sequence_split = kwargs.pop("task_sequence_split", "fixed")
        self.sensor_noise = kwargs.pop("sensor_noise", 0.0)
        self.sensor_dropout = kwargs.pop("sensor_dropout", 0.0)
        self.canonicalize_observation = kwargs.pop(
            "canonicalize_observation", False
        )
        self.initial_stage = kwargs.pop("initial_stage", None)
        self.lidar_range = kwargs.pop("lidar_range", 0.8)
        self.n_lidar_rays = kwargs.pop("n_lidar_rays", 24)
        self.waypoint_radius = kwargs.pop("waypoint_radius", 0.16)
        self.max_speed = kwargs.pop("max_speed", 0.8)
        self.progress_weight = kwargs.pop("progress_weight", 15.0)
        self.formation_weight = kwargs.pop("formation_weight", 2.0)
        self.collision_penalty = kwargs.pop("collision_penalty", -1.0)
        self.waypoint_bonus = kwargs.pop("waypoint_bonus", 10.0)
        self.completion_bonus = kwargs.pop("completion_bonus", 20.0)
        self.time_penalty = kwargs.pop("time_penalty", 0.01)
        self.smoothness_weight = kwargs.pop("smoothness_weight", 0.01)
        self.code_change_weight = kwargs.pop("code_change_weight", 0.02)
        self.task_formation_weight = kwargs.pop("task_formation_weight", 0.15)
        self.feasibility_weight = kwargs.pop("feasibility_weight", 0.25)
        self.absolute_formation_weight = kwargs.pop("absolute_formation_weight", 0.15)
        self.afor_adapt_weight = kwargs.pop("afor_adapt_weight", 1.0)
        self.afor_alpha = kwargs.pop("afor_alpha", 0.6)
        self.projection_clearance = kwargs.pop("projection_clearance", 0.03)
        self.tracking_gain = kwargs.pop("tracking_gain", 0.0)
        self.safety_filter_mode = kwargs.pop("safety_filter_mode", "none")
        self.safety_pair_margin = kwargs.pop("safety_pair_margin", 0.02)
        self.safety_wall_margin = kwargs.pop(
            "safety_wall_margin", self.projection_clearance / 2
        )
        self.safety_lookahead = kwargs.pop("safety_lookahead", 0.30)
        self.safety_funnel_slope = kwargs.pop("safety_funnel_slope", 0.0)
        self.safety_adaptive_funnel = kwargs.pop("safety_adaptive_funnel", False)
        self.safety_contact_aware_funnel = kwargs.pop("safety_contact_aware_funnel", False)
        self.safety_tracking_error_margin = kwargs.pop(
            "safety_tracking_error_margin", 0.0
        )
        self.safety_cbf_k0 = kwargs.pop("safety_cbf_k0", 16.0)
        self.safety_cbf_k1 = kwargs.pop("safety_cbf_k1", 8.0)
        self.safety_projection_iterations = kwargs.pop(
            "safety_projection_iterations", 8
        )
        self.safety_qp_slack_penalty = kwargs.pop(
            "safety_qp_slack_penalty", 400.0
        )
        self.safety_qp_liveness_penalty = kwargs.pop(
            "safety_qp_liveness_penalty", 20.0
        )
        self.safety_qp_liveness_tolerance = kwargs.pop(
            "safety_qp_liveness_tolerance", 0.05
        )
        self.safety_qp_step_scale = kwargs.pop("safety_qp_step_scale", 0.95)
        self.capacity_noise_std = kwargs.pop("capacity_noise_std", 0.0)
        self.capacity_confidence_z = kwargs.pop("capacity_confidence_z", 1.645)
        self.deform_interval = kwargs.pop("deform_interval", 0.18)
        self.cc_mdfp_library_path = kwargs.pop("cc_mdfp_library_path", None)
        self.formation_tolerance = kwargs.pop("formation_tolerance", 0.16)
        self.assignment_mode = kwargs.pop("assignment_mode", "sinkhorn")
        self.sinkhorn_temperature = kwargs.pop("sinkhorn_temperature", 0.08)
        self.assignment_switch_weight = kwargs.pop("assignment_switch_weight", 0.15)
        self.assignment_crossing_weight = kwargs.pop("assignment_crossing_weight", 1.0)
        self.formation_mode = kwargs.pop("formation_mode", "smooth")
        self.code_smoothing = kwargs.pop("code_smoothing", 0.2)
        self.formation_update_interval = kwargs.pop("formation_update_interval", 5)
        self.min_formation_scale = kwargs.pop("min_formation_scale", 0.75)
        self.max_formation_scale = kwargs.pop("max_formation_scale", 1.20)
        self.episode_mode = kwargs.pop("episode_mode", "mission")
        ScenarioUtils.check_kwargs_consumed(kwargs)

        if self.n_agents < 3:
            raise ValueError("The formation task requires at least three agents")
        if self.corridor_width <= 2 * self.agent_radius:
            raise ValueError("corridor_width must exceed the robot diameter")
        if self.assignment_mode not in {"fixed", "sinkhorn", "temporal_ot"}:
            raise ValueError("invalid assignment_mode")
        if self.formation_mode not in {"fixed", "hard", "smooth", "learned", "projected", "deform", "cc_mdfp", "afor"}:
            raise ValueError("invalid formation_mode")
        if self.episode_mode not in {"mission", "subtasks"}:
            raise ValueError("invalid episode_mode")
        if self.initial_stage is not None and self.initial_stage not in {0, 1, 2}:
            raise ValueError("initial_stage must be 0, 1, 2, or None")
        if self.geometry_split not in {"fixed", "train", "id", "ood_narrow", "ood_wide", "ood_angle"}:
            raise ValueError("invalid geometry_split")
        if self.task_sequence_split not in {"fixed", "train", "ood", "passage"}:
            raise ValueError("invalid task_sequence_split")
        if not 0.0 <= self.sensor_dropout <= 1.0 or self.sensor_noise < 0:
            raise ValueError("invalid sensor noise configuration")
        if self.capacity_noise_std < 0 or self.capacity_confidence_z < 0:
            raise ValueError("invalid capacity uncertainty configuration")
        if self.deform_interval <= 0:
            raise ValueError("deform_interval must be positive")
        if self.tracking_gain < 0:
            raise ValueError("tracking_gain must be non-negative")
        if self.afor_adapt_weight < 0 or not 0.0 <= self.afor_alpha <= 1.0:
            raise ValueError("invalid AFOR reward configuration")
        if self.safety_filter_mode not in {"none", "cbf", "qp_cbf"}:
            raise ValueError("invalid safety_filter_mode")
        if min(
            self.safety_pair_margin,
            self.safety_wall_margin,
            self.safety_lookahead,
            self.safety_funnel_slope,
            self.safety_cbf_k0,
            self.safety_cbf_k1,
            self.safety_qp_slack_penalty,
            self.safety_qp_liveness_penalty,
            self.safety_qp_liveness_tolerance,
            self.safety_tracking_error_margin,
        ) < 0 or self.safety_projection_iterations < 1:
            raise ValueError("invalid safety-filter configuration")
        if not 0 < self.safety_qp_step_scale <= 1:
            raise ValueError("safety_qp_step_scale must lie in (0, 1]")

        self.cc_mdfp_libraries = None
        if self.formation_mode == "cc_mdfp":
            library_path = (
                Path(self.cc_mdfp_library_path)
                if self.cc_mdfp_library_path
                else Path(__file__).resolve().parents[2]
                / "results"
                / "sota_reference_v1"
                / "cc_mdfp_library.json"
            )
            if not library_path.exists():
                raise FileNotFoundError(f"CC-MDFP library not found: {library_path}")
            self.cc_mdfp_libraries = {
                task_name: {
                    key: value.to(device=device, dtype=torch.float32)
                    for key, value in load_projection_library(
                        library_path, task_name
                    ).items()
                }
                for task_name in ("wedge", "abreast")
            }
            library_agent_counts = {
                int(library["slots"].shape[1])
                for library in self.cc_mdfp_libraries.values()
            }
            if library_agent_counts != {self.n_agents}:
                raise ValueError(
                    "CC-MDFP library agent count does not match n_agents: "
                    f"library={sorted(library_agent_counts)}, n_agents={self.n_agents}"
                )

        self.x_semidim = 3.0
        self.y_semidim = 3.0
        world = World(batch_dim, device, dim_c=4, x_semidim=self.x_semidim, y_semidim=self.y_semidim, substeps=3)

        def sensed_entity(entity: Entity) -> bool:
            return entity.collide

        for index in range(self.n_agents):
            agent = Agent(
                name=f"agent_{index}", collide=True, shape=Sphere(radius=self.agent_radius),
                color=Color.BLUE if index else Color.ORANGE, max_speed=self.max_speed,
                render_action=True, silent=False,
                sensors=[Lidar(world, n_rays=self.n_lidar_rays, max_range=self.lidar_range, entity_filter=sensed_entity)],
            )
            world.add_agent(agent)

        self.walls: List[Landmark] = []
        self.wall_block_width = self.y_semidim
        for wall_index in range(2):
            wall = Landmark(
                name=f"corridor_wall_{wall_index}", collide=True, movable=False, rotatable=False,
                shape=Box(length=self.corridor_length, width=self.wall_block_width), color=Color.GRAY,
            )
            world.add_landmark(wall)
            self.walls.append(wall)
        for boundary_index in range(2):
            boundary = Landmark(
                name=f"boundary_{boundary_index}", collide=True, movable=False,
                shape=Line(length=2 * self.x_semidim), color=Color.BLACK,
            )
            world.add_landmark(boundary)
            self.walls.append(boundary)

        self.waypoint_marks: List[Landmark] = []
        for waypoint_index in range(3):
            marker = Landmark(
                name=f"waypoint_{waypoint_index}", collide=False, movable=False,
                shape=Sphere(radius=0.045), color=Color.GREEN,
            )
            world.add_landmark(marker)
            self.waypoint_marks.append(marker)

        self.stage = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.step_count = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.previous_center_distance = torch.zeros(batch_dim, device=device)
        self.previous_formation_error = torch.zeros(batch_dim, device=device)
        self.previous_actions = torch.zeros(batch_dim, self.n_agents, 2, device=device)
        self.team_reward = torch.zeros(batch_dim, device=device)
        self.collision_count = torch.zeros(batch_dim, device=device)
        self.agent_collision_count = torch.zeros(batch_dim, device=device)
        self.wall_collision_count = torch.zeros(batch_dim, device=device)
        self.current_formation_error = torch.zeros(batch_dim, device=device)
        self.current_alpha = torch.zeros(batch_dim, device=device)
        self.current_weights = torch.zeros(batch_dim, self.N_TEMPLATES, device=device)
        self.current_scale = torch.ones(batch_dim, device=device)
        self.current_assigned_slots = torch.zeros(
            batch_dim, self.n_agents, 2, device=device
        )
        self.current_reference_slots_local = torch.zeros(
            batch_dim, self.n_agents, 2, device=device
        )
        self.current_geometric_task_distortion = torch.zeros(
            batch_dim, device=device
        )
        self.formation_change = torch.zeros(batch_dim, device=device)
        self.projection_alpha = torch.zeros(batch_dim, device=device)
        self.task_formation_error = torch.zeros(batch_dim, device=device)
        self.physical_task_formation_error = torch.zeros(batch_dim, device=device)
        self.afor_adaptation_reward = torch.zeros(batch_dim, device=device)
        self.feasibility_violation = torch.zeros(batch_dim, device=device)
        self.actual_feasibility_violation = torch.zeros(batch_dim, device=device)
        self.actual_formation_footprint = torch.zeros(batch_dim, device=device)
        self.physical_wall_violation = torch.zeros(batch_dim, device=device)
        self.physical_wall_violation_fraction = torch.zeros(
            batch_dim, device=device
        )
        self.path_crossing_events = torch.zeros(batch_dim, device=device)
        self.minimum_agent_distance = torch.zeros(batch_dim, device=device)
        self.safety_filter_intervention = torch.zeros(batch_dim, device=device)
        self.safety_filter_max_residual = torch.zeros(batch_dim, device=device)
        self.safety_filter_mean_residual = torch.zeros(batch_dim, device=device)
        self.safety_filter_active_constraints = torch.zeros(batch_dim, device=device)
        self.safety_filter_liveness_residual = torch.zeros(
            batch_dim, device=device
        )
        self.safety_filter_funnel_slope = torch.zeros(batch_dim, device=device)
        self.just_reached_waypoint = torch.zeros(batch_dim, dtype=torch.bool, device=device)
        self.episode_terminal_stage = torch.full((batch_dim,), 2, dtype=torch.long, device=device)
        self.episode_completed = torch.zeros(batch_dim, dtype=torch.bool, device=device)
        self.center_distance = torch.zeros(batch_dim, device=device)
        self.team_center_x = torch.zeros(batch_dim, device=device)
        self.previous_slot_indices = torch.arange(self.n_agents, device=device).expand(batch_dim, -1).clone()
        self.assignment_switch_count = torch.zeros(batch_dim, device=device)
        self.corridor_center = torch.zeros(batch_dim, 2, device=device)
        self.corridor_direction = torch.zeros(batch_dim, 2, device=device)
        self.corridor_direction[:, 0] = 1.0
        self.corridor_width_batch = torch.full((batch_dim,), self.corridor_width, device=device)
        self.observed_corridor_width = self.corridor_width_batch.clone()
        self.conservative_corridor_width = self.corridor_width_batch.clone()
        self.waypoint_positions = torch.zeros(batch_dim, 3, 2, device=device)
        self.task_commands = torch.zeros(batch_dim, 3, self.N_TEMPLATES, device=device)
        return world

    def reset_world_at(self, env_index: int | None = None):
        device = self.world.device
        batch = 1 if env_index is not None else self.world.batch_dim
        selector = slice(None) if env_index is None else env_index
        center, direction, width = self._sample_geometry(batch)
        waypoints = self._make_waypoints(center, direction)
        task_commands = self._sample_task_commands(batch)
        if self.initial_stage is not None:
            initial_stage = torch.full(
                (batch,), self.initial_stage, dtype=torch.long, device=device
            )
        elif self.episode_mode == "subtasks":
            initial_stage = torch.randint(0, 3, (batch,), device=device)
        else:
            initial_stage = torch.zeros(batch, dtype=torch.long, device=device)
        start_along = torch.where(
            initial_stage == 0, torch.full((batch,), -2.35, device=device),
            torch.where(initial_stage == 1, torch.full((batch,), -1.25, device=device), torch.full((batch,), 1.05, device=device)),
        )
        start_center = center + start_along.unsqueeze(-1) * direction
        initial_task = task_commands[torch.arange(batch, device=device), initial_stage]
        if self.formation_mode in {"projected", "deform", "cc_mdfp"}:
            observed_width, conservative_width = self._observe_capacity(width)
        if self.formation_mode == "projected":
            initial_weights, initial_scale, initial_projection = self._projected_formation_state(
                start_center,
                initial_task,
                corridor_center=center,
                corridor_direction=direction,
                corridor_width=conservative_width,
            )
            initial_local_slots = self._weighted_local_slots(
                initial_weights, initial_scale
            )
        elif self.formation_mode == "deform":
            (
                initial_weights,
                initial_scale,
                initial_projection,
                initial_local_slots,
            ) = self._deform_formation_state(
                start_center,
                initial_task,
                corridor_center=center,
                corridor_direction=direction,
                corridor_width=observed_width,
            )
            conservative_width = observed_width
        elif self.formation_mode == "cc_mdfp":
            (
                initial_weights,
                initial_scale,
                initial_projection,
                initial_local_slots,
            ) = self._cc_mdfp_formation_state(
                start_center,
                initial_task,
                corridor_center=center,
                corridor_direction=direction,
                corridor_width=conservative_width,
            )
        else:
            initial_weights, initial_scale = self._scripted_formation_state(
                start_center,
                initial_task,
                mode=(
                    "smooth"
                    if self.formation_mode == "learned"
                    else "fixed"
                    if self.formation_mode == "afor"
                    else self.formation_mode
                ),
                corridor_center=center,
                corridor_direction=direction,
            )
            initial_projection = torch.zeros(batch, device=device)
            initial_local_slots = self._weighted_local_slots(
                initial_weights, initial_scale
            )
        start_slots = self._rotate_local_slots(initial_local_slots, direction)
        positions = start_center.unsqueeze(1) + start_slots + torch.empty(batch, self.n_agents, 2, device=device).uniform_(-0.015, 0.015)
        for index, agent in enumerate(self.world.agents):
            agent.set_pos(positions[:, index], batch_index=env_index)
            agent.set_vel(torch.zeros(batch, 2, device=device), batch_index=env_index)

        normal = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
        wall_distance = width / 2 + self.wall_block_width / 2
        for index, sign in enumerate((1.0, -1.0)):
            self.walls[index].set_pos(center + sign * wall_distance.unsqueeze(-1) * normal, batch_index=env_index)
            self.walls[index].set_rot(torch.atan2(direction[:, 1], direction[:, 0]).unsqueeze(-1), batch_index=env_index)
        self.walls[2].set_pos(torch.tensor([0.0, self.y_semidim], device=device), batch_index=env_index)
        self.walls[3].set_pos(torch.tensor([0.0, -self.y_semidim], device=device), batch_index=env_index)
        for index, marker in enumerate(self.waypoint_marks):
            marker.set_pos(waypoints[:, index], batch_index=env_index)

        self.corridor_center[selector] = center
        self.corridor_direction[selector] = direction
        self.corridor_width_batch[selector] = width
        if self.formation_mode in {"projected", "deform", "cc_mdfp"}:
            self.observed_corridor_width[selector] = observed_width
            self.conservative_corridor_width[selector] = conservative_width
        else:
            self.observed_corridor_width[selector] = width
            self.conservative_corridor_width[selector] = width
        self.waypoint_positions[selector] = waypoints
        self.task_commands[selector] = task_commands
        self.stage[selector] = initial_stage
        self.episode_terminal_stage[selector] = initial_stage if self.episode_mode == "subtasks" else 2
        self.episode_completed[selector] = False
        self.step_count[selector] = 0
        self.assignment_switch_count[selector] = 0
        self.previous_actions[selector] = 0
        self.collision_count[selector] = 0
        self.agent_collision_count[selector] = 0
        self.wall_collision_count[selector] = 0
        self.safety_filter_intervention[selector] = 0
        self.safety_filter_max_residual[selector] = 0
        self.safety_filter_mean_residual[selector] = 0
        self.safety_filter_active_constraints[selector] = 0
        self.safety_filter_liveness_residual[selector] = 0
        self.safety_filter_funnel_slope[selector] = 0
        self.path_crossing_events[selector] = 0
        self.just_reached_waypoint[selector] = False
        self.current_weights[selector] = initial_weights
        self.current_scale[selector] = initial_scale
        self.current_reference_slots_local[selector] = initial_local_slots
        self.current_alpha[selector] = initial_weights[:, self.TEMPLATE_COLUMN]
        self.formation_change[selector] = 0
        self.projection_alpha[selector] = initial_projection

        target = waypoints[torch.arange(batch, device=device), initial_stage]
        distance = torch.linalg.vector_norm(target - start_center, dim=-1)
        initial_slot_indices = self._slot_indices(
            positions,
            start_center,
            initial_weights,
            initial_scale,
            direction,
            reference_local_slots=initial_local_slots,
        )
        template_slots = self._rotate_local_slots(initial_local_slots, direction)
        assigned_initial_slots = torch.gather(
            template_slots,
            dim=1,
            index=initial_slot_indices.unsqueeze(-1).expand(-1, -1, 2),
        )
        formation_error = torch.linalg.vector_norm(
            positions - start_center.unsqueeze(1) - assigned_initial_slots,
            dim=-1,
        ).mean(dim=-1)
        self.previous_slot_indices[selector] = initial_slot_indices
        self.current_assigned_slots[selector] = assigned_initial_slots
        self.previous_center_distance[selector] = distance
        self.previous_formation_error[selector] = formation_error
        self.current_formation_error[selector] = formation_error
        self.center_distance[selector] = distance
        self.team_center_x[selector] = start_center[:, 0]
        self.task_formation_error[selector] = self._task_error(initial_weights, task_commands[torch.arange(batch, device=device), initial_stage])
        self.physical_task_formation_error[selector] = formation_error
        self.afor_adaptation_reward[selector] = 0
        self.current_geometric_task_distortion[selector] = self._geometric_task_distortion(
            initial_local_slots, initial_task
        )
        self.feasibility_violation[selector] = 0
        actual_footprint = self._actual_formation_footprint(positions, direction)
        true_capacity = self._required_formation_width(
            start_center,
            initial_task,
            corridor_center=center,
            corridor_direction=direction,
            corridor_width=width,
        )
        self.actual_formation_footprint[selector] = actual_footprint
        self.actual_feasibility_violation[selector] = torch.relu(
            actual_footprint - true_capacity
        )
        wall_violation, wall_violation_fraction = self._physical_wall_violation(
            positions, center, direction, width
        )
        self.physical_wall_violation[selector] = wall_violation
        self.physical_wall_violation_fraction[selector] = wall_violation_fraction
        self.minimum_agent_distance[selector] = self._minimum_distance(positions)

    def _sample_geometry(self, batch: int) -> tuple[Tensor, Tensor, Tensor]:
        device = self.world.device
        if self.geometry_split == "fixed":
            width = torch.full((batch,), self.corridor_width, device=device)
            angle = torch.zeros(batch, device=device)
            center = torch.zeros(batch, 2, device=device)
        else:
            if self.geometry_split in {"train", "id", "ood_angle"}:
                width = torch.empty(batch, device=device).uniform_(0.28, 0.44)
            elif self.geometry_split == "ood_narrow":
                width = torch.empty(batch, device=device).uniform_(0.20, 0.26)
            else:
                width = torch.empty(batch, device=device).uniform_(0.48, 0.58)
            if self.geometry_split == "ood_angle":
                magnitude = torch.empty(batch, device=device).uniform_(30.0, 45.0)
                sign = torch.where(torch.rand(batch, device=device) < 0.5, -1.0, 1.0)
                angle = torch.deg2rad(magnitude * sign)
            else:
                angle = torch.deg2rad(torch.empty(batch, device=device).uniform_(-20.0, 20.0))
            center = torch.empty(batch, 2, device=device)
            center[:, 0].uniform_(-0.10, 0.10)
            center[:, 1].uniform_(-0.15, 0.15)
        return center, torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1), width

    def _sample_task_commands(self, batch: int) -> Tensor:
        if self.task_sequence_split == "fixed":
            sequences = ((self.TEMPLATE_WEDGE, self.TEMPLATE_COLUMN, self.TEMPLATE_WEDGE),)
        elif self.task_sequence_split == "train":
            sequences = self.TRAIN_TASK_SEQUENCES
        elif self.task_sequence_split == "passage":
            sequences = self.PASSAGE_TASK_SEQUENCES
        else:
            sequences = self.OOD_TASK_SEQUENCES
        table = torch.tensor(sequences, device=self.world.device)
        selected = table[torch.randint(0, len(sequences), (batch,), device=self.world.device)]
        return torch.nn.functional.one_hot(selected, num_classes=self.N_TEMPLATES).float()

    @staticmethod
    def _make_waypoints(center: Tensor, direction: Tensor) -> Tensor:
        along = torch.tensor([-1.25, 1.05, 2.25], device=center.device)
        return center[:, None, :] + along[None, :, None] * direction[:, None, :]

    def _current_task_command(self) -> Tensor:
        batch_ids = torch.arange(self.world.batch_dim, device=self.world.device)
        return self.task_commands[batch_ids, self.stage]

    def _geometry_column_weight(self, team_center: Tensor, corridor_center: Tensor | None = None, corridor_direction: Tensor | None = None) -> Tensor:
        corridor_center = self.corridor_center if corridor_center is None else corridor_center
        corridor_direction = self.corridor_direction if corridor_direction is None else corridor_direction
        longitudinal = ((team_center - corridor_center) * corridor_direction).sum(dim=-1)
        half_length = self.corridor_length / 2
        transition = 0.12
        enter = torch.sigmoid((longitudinal - (-half_length - 0.50)) / transition)
        leave = torch.sigmoid((longitudinal - (half_length + 0.50)) / transition)
        return (enter * (1.0 - leave)).clamp(0.0, 1.0)

    def _scripted_formation_state(self, team_center: Tensor, task_command: Tensor, mode: str, corridor_center: Tensor | None = None, corridor_direction: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if mode == "fixed":
            weights = task_command
        else:
            geometry_weight = self._geometry_column_weight(team_center, corridor_center, corridor_direction)
            if mode == "hard":
                geometry_weight = (geometry_weight >= 0.5).float()
            column = torch.zeros_like(task_command)
            column[:, self.TEMPLATE_COLUMN] = 1.0
            weights = (1.0 - geometry_weight.unsqueeze(-1)) * task_command + geometry_weight.unsqueeze(-1) * column
        return weights, torch.ones(team_center.shape[0], device=team_center.device)

    def _projected_formation_state(
        self,
        team_center: Tensor,
        task_command: Tensor,
        corridor_center: Tensor | None = None,
        corridor_direction: Tensor | None = None,
        corridor_width: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        corridor_width = (
            self.corridor_width_batch if corridor_width is None else corridor_width
        )
        scale = torch.ones(team_center.shape[0], device=team_center.device)
        templates = self._base_templates(team_center.shape[0])
        required_width = self._required_formation_width(
            team_center,
            task_command,
            corridor_center,
            corridor_direction,
            corridor_width,
        )
        weights, alpha, _ = minimal_column_projection(
            templates,
            task_command,
            scale,
            required_width,
            self.agent_radius,
            column_index=self.TEMPLATE_COLUMN,
        )
        return weights, scale, alpha

    def _deform_formation_state(
        self,
        team_center: Tensor,
        task_command: Tensor,
        corridor_center: Tensor | None = None,
        corridor_direction: Tensor | None = None,
        corridor_width: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return DEFORM's discrete grid family under its width selector."""
        corridor_width = (
            self.observed_corridor_width if corridor_width is None else corridor_width
        )
        demand = self._geometry_column_weight(
            team_center, corridor_center, corridor_direction
        )
        active = demand >= 0.5
        row_count = deform_row_count(
            corridor_width,
            self.deform_interval,
            self.agent_radius,
            self.projection_clearance,
            self.n_agents,
        )
        grid_slots = deform_grid_slots(
            row_count, self.n_agents, self.deform_interval
        ).to(dtype=team_center.dtype)
        scale = torch.ones(team_center.shape[0], device=team_center.device)
        task_slots = self._weighted_local_slots(task_command, scale)
        reference_slots = torch.where(
            active[:, None, None], grid_slots, task_slots
        )

        alpha = (self.n_agents - row_count).to(team_center.dtype) / max(
            self.n_agents - 1, 1
        )
        alpha = torch.where(active, alpha, torch.zeros_like(alpha))
        column = torch.zeros_like(task_command)
        column[:, self.TEMPLATE_COLUMN] = 1.0
        proxy_weights = (
            (1.0 - alpha.unsqueeze(-1)) * task_command
            + alpha.unsqueeze(-1) * column
        )
        return proxy_weights, scale, alpha, reference_slots

    def _cc_mdfp_formation_state(
        self,
        team_center: Tensor,
        task_command: Tensor,
        corridor_center: Tensor | None = None,
        corridor_direction: Tensor | None = None,
        corridor_width: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return the conservative minimum-distortion safe reference."""
        if self.cc_mdfp_libraries is None:
            raise RuntimeError("CC-MDFP libraries are not loaded")
        corridor_width = (
            self.conservative_corridor_width
            if corridor_width is None
            else corridor_width
        )
        required_width = self._required_formation_width(
            team_center,
            task_command,
            corridor_center,
            corridor_direction,
            corridor_width,
        )
        scale = torch.ones(team_center.shape[0], device=team_center.device)
        task_slots = self._weighted_local_slots(task_command, scale)
        reference_slots = task_slots.clone()
        task_index = task_command.argmax(dim=-1)
        for template_index, task_name in (
            (self.TEMPLATE_WEDGE, "wedge"),
            (self.TEMPLATE_ABREAST, "abreast"),
        ):
            mask = task_index == template_index
            if mask.any():
                reference_slots[mask] = lookup_safe_projection(
                    self.cc_mdfp_libraries[task_name], required_width[mask]
                )

        nominal_width = self._formation_footprint(task_command, scale)
        nominal_span = (nominal_width - 2 * self.agent_radius).clamp_min(1e-8)
        allowed_span = (required_width - 2 * self.agent_radius).clamp_min(0.0)
        alpha = (1.0 - allowed_span / nominal_span).clamp(0.0, 1.0)
        alpha = torch.where(
            task_index == self.TEMPLATE_COLUMN,
            torch.zeros_like(alpha),
            alpha,
        )
        column = torch.zeros_like(task_command)
        column[:, self.TEMPLATE_COLUMN] = 1.0
        proxy_weights = (
            (1.0 - alpha.unsqueeze(-1)) * task_command
            + alpha.unsqueeze(-1) * column
        )
        return proxy_weights, scale, alpha, reference_slots

    def _observe_capacity(self, true_width: Tensor) -> tuple[Tensor, Tensor]:
        observed = true_width
        if self.capacity_noise_std > 0:
            observed = observed + torch.randn_like(observed) * self.capacity_noise_std
        conservative = lower_confidence_capacity(
            observed,
            self.capacity_noise_std,
            self.capacity_confidence_z,
            minimum_width=2 * self.agent_radius,
        )
        return observed, conservative

    def formation_code(self, team_center: Tensor) -> Tensor:
        if self.formation_mode in {"learned", "projected", "deform", "cc_mdfp"}:
            return self.current_weights[:, self.TEMPLATE_COLUMN]
        mode = "fixed" if self.formation_mode == "afor" else self.formation_mode
        weights, _ = self._scripted_formation_state(team_center, self._current_task_command(), mode)
        return weights[:, self.TEMPLATE_COLUMN]

    def _next_formation_state(self, team_center: Tensor) -> tuple[Tensor, Tensor]:
        if self.formation_mode == "cc_mdfp":
            weights, scale, alpha, slots = self._cc_mdfp_formation_state(
                team_center,
                self._current_task_command(),
                corridor_width=self.conservative_corridor_width,
            )
            self.projection_alpha = alpha
            self.current_reference_slots_local = slots
            return weights, scale
        if self.formation_mode == "deform":
            weights, scale, alpha, slots = self._deform_formation_state(
                team_center,
                self._current_task_command(),
                corridor_width=self.observed_corridor_width,
            )
            self.projection_alpha = alpha
            self.current_reference_slots_local = slots
            return weights, scale
        if self.formation_mode == "projected":
            weights, scale, alpha = self._projected_formation_state(
                team_center,
                self._current_task_command(),
                corridor_width=self.conservative_corridor_width,
            )
            self.projection_alpha = alpha
            self.current_reference_slots_local = self._weighted_local_slots(
                weights, scale
            )
            return weights, scale
        if self.formation_mode != "learned":
            mode = "fixed" if self.formation_mode == "afor" else self.formation_mode
            weights, scale = self._scripted_formation_state(
                team_center, self._current_task_command(), mode
            )
            self.current_reference_slots_local = self._weighted_local_slots(
                weights, scale
            )
            return weights, scale
        proposals = torch.stack([agent.action.c for agent in self.world.agents], dim=1).mean(dim=1)
        proposed_weights = torch.softmax(6.0 * (proposals[:, :3] - 0.5), dim=-1)
        proposed_scale = self.min_formation_scale + proposals[:, 3] * (self.max_formation_scale - self.min_formation_scale)
        update = self.step_count.remainder(self.formation_update_interval) == 0
        smoothed_weights = (1.0 - self.code_smoothing) * self.current_weights + self.code_smoothing * proposed_weights
        smoothed_weights = smoothed_weights / smoothed_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        smoothed_scale = (1.0 - self.code_smoothing) * self.current_scale + self.code_smoothing * proposed_scale
        weights = torch.where(
            update.unsqueeze(-1), smoothed_weights, self.current_weights
        )
        scale = torch.where(update, smoothed_scale, self.current_scale)
        self.current_reference_slots_local = self._weighted_local_slots(
            weights, scale
        )
        return weights, scale

    def reward(self, agent: Agent):
        if agent is self.world.agents[0]:
            self._compute_team_reward()
        return self.team_reward

    def _compute_team_reward(self):
        positions = torch.stack([agent.state.pos for agent in self.world.agents], dim=1)
        actions = torch.stack([agent.action.u for agent in self.world.agents], dim=1)
        center = positions.mean(dim=1)
        previous_weights = self.current_weights.clone()
        previous_scale = self.current_scale.clone()
        weights, scale = self._next_formation_state(center)
        geometry_column = self._geometry_column_weight(center)
        task_command = self._current_task_command()
        waypoints = self._waypoints(self.world.batch_dim)
        batch_ids = torch.arange(self.world.batch_dim, device=self.world.device)
        target = waypoints[batch_ids, self.stage]
        center_distance = torch.linalg.vector_norm(target - center, dim=-1)
        formation_error = self._formation_error(positions, center, weights, scale, self.corridor_direction, track_assignment=True)
        task_error = self._task_error(weights, task_command)
        geometric_task_distortion = self._geometric_task_distortion(
            self.current_reference_slots_local, task_command
        )
        feasibility_violation = torch.relu(
            self._reference_footprint(weights, scale)
            - self._required_formation_width(center, task_command)
        )
        actual_footprint = self._actual_formation_footprint(
            positions, self.corridor_direction
        )
        actual_feasibility_violation = torch.relu(
            actual_footprint
            - self._required_formation_width(center, task_command)
        )
        wall_violation, wall_violation_fraction = self._physical_wall_violation(
            positions,
            self.corridor_center,
            self.corridor_direction,
            self.corridor_width_batch,
        )
        physical_task_error = self._physical_task_error(
            positions, center, task_command
        )
        afor_reward = self._afor_reward(positions, task_command)
        progress = self.previous_center_distance - center_distance
        formation_improvement = self.previous_formation_error - formation_error
        action_change = torch.linalg.vector_norm(actions - self.previous_actions, dim=-1).mean(dim=-1)
        code_change = torch.linalg.vector_norm(weights - previous_weights, dim=-1) + (scale - previous_scale).abs()

        agent_collision_count = torch.zeros_like(center_distance)
        wall_collision_count = torch.zeros_like(center_distance)
        for left_index, left in enumerate(self.world.agents):
            for right in self.world.agents[left_index + 1 :]:
                agent_collision_count += self.world.is_overlapping(left, right).float()
            for wall in self.walls:
                wall_collision_count += self.world.is_overlapping(left, wall).float()
        collision_count = agent_collision_count + wall_collision_count
        task_ready = (geometry_column >= 0.5) | (task_error <= 0.35)
        reached = (center_distance <= self.waypoint_radius) & task_ready & (formation_error <= self.formation_tolerance)
        terminal_reached = reached & (self.stage == self.episode_terminal_stage)
        advance = reached & (self.stage < self.episode_terminal_stage)
        self.stage = torch.where(advance, self.stage + 1, self.stage)

        self.team_reward = (
            self.progress_weight * progress
            + self.formation_weight * formation_improvement
            - self.absolute_formation_weight * formation_error
            + self.collision_penalty * collision_count
            - self.smoothness_weight * action_change
            - self.code_change_weight * code_change
            - self.task_formation_weight * (1.0 - geometry_column) * task_error
            - self.feasibility_weight * actual_feasibility_violation
            + self.afor_adapt_weight
            * afor_reward
            * float(self.formation_mode == "afor")
            + self.waypoint_bonus * reached.float()
            + self.completion_bonus * terminal_reached.float()
            - self.time_penalty
        )
        self.previous_center_distance = torch.where(
            advance, torch.linalg.vector_norm(waypoints[batch_ids, self.stage] - center, dim=-1), center_distance
        )
        self.previous_formation_error = formation_error
        self.previous_actions = actions.clone()
        self.collision_count = collision_count
        self.agent_collision_count = agent_collision_count
        self.wall_collision_count = wall_collision_count
        self.current_formation_error = formation_error
        self.center_distance = center_distance
        self.team_center_x = center[:, 0]
        self.formation_change = code_change
        self.current_weights = weights
        self.current_scale = scale
        self.current_alpha = weights[:, self.TEMPLATE_COLUMN]
        self.task_formation_error = task_error
        self.physical_task_formation_error = physical_task_error
        self.afor_adaptation_reward = afor_reward
        self.current_geometric_task_distortion = geometric_task_distortion
        self.feasibility_violation = feasibility_violation
        self.actual_formation_footprint = actual_footprint
        self.actual_feasibility_violation = actual_feasibility_violation
        self.physical_wall_violation = wall_violation
        self.physical_wall_violation_fraction = wall_violation_fraction
        self.minimum_agent_distance = self._minimum_distance(positions)
        self.just_reached_waypoint = reached
        self.episode_completed = terminal_reached
        self.step_count += 1

    def observation(self, agent: Agent):
        positions = torch.stack([other.state.pos for other in self.world.agents], dim=1)
        center = positions.mean(dim=1)
        batch_ids = torch.arange(self.world.batch_dim, device=self.world.device)
        target = self._waypoints(self.world.batch_dim)[batch_ids, self.stage]
        task_command = self._current_task_command()
        slot_targets = self.current_assigned_slots
        agent_index = self.world.agents.index(agent)
        slot_error = slot_targets[:, agent_index] - (agent.state.pos - center)
        lidar = agent.sensors[0].measure()
        if self.sensor_noise > 0:
            lidar = lidar + torch.randn_like(lidar) * self.sensor_noise * self.lidar_range
        if self.sensor_dropout > 0:
            lidar = torch.where(torch.rand_like(lidar) < self.sensor_dropout, torch.full_like(lidar, self.lidar_range), lidar)
        lidar = lidar.clamp(0.0, self.lidar_range) / self.lidar_range
        velocity = agent.state.vel
        target_delta = target - agent.state.pos
        position = agent.state.pos
        if self.canonicalize_observation:
            velocity = self._to_corridor_frame(velocity)
            target_delta = self._to_corridor_frame(target_delta)
            slot_error = self._to_corridor_frame(slot_error)
            position = self._to_corridor_frame(agent.state.pos - self.corridor_center)
            lidar = self._to_corridor_lidar(lidar)
        return {
            "ego": torch.cat([velocity, target_delta, slot_error, task_command, self.current_weights, self.current_scale.unsqueeze(-1)], dim=-1),
            "lidar": lidar,
            "position": position,
            "velocity": velocity,
        }

    def _to_corridor_frame(self, vectors: Tensor) -> Tensor:
        direction = self.corridor_direction
        while direction.ndim < vectors.ndim:
            direction = direction.unsqueeze(1)
        normal = torch.stack([-direction[..., 1], direction[..., 0]], dim=-1)
        return torch.stack(
            [(vectors * direction).sum(dim=-1), (vectors * normal).sum(dim=-1)],
            dim=-1,
        )

    def _from_corridor_frame(self, vectors: Tensor) -> Tensor:
        direction = self.corridor_direction
        while direction.ndim < vectors.ndim:
            direction = direction.unsqueeze(1)
        normal = torch.stack([-direction[..., 1], direction[..., 0]], dim=-1)
        return vectors[..., :1] * direction + vectors[..., 1:] * normal

    def process_action(self, agent: Agent):
        if self.canonicalize_observation:
            agent.action.u = self._from_corridor_frame(agent.action.u)
        if self.tracking_gain > 0:
            positions = torch.stack(
                [other.state.pos for other in self.world.agents], dim=1
            )
            center = positions.mean(dim=1)
            agent_index = self.world.agents.index(agent)
            current_offset = agent.state.pos - center
            tracking_error = (
                self.current_assigned_slots[:, agent_index] - current_offset
            )
            agent.action.u = (
                agent.action.u + self.tracking_gain * tracking_error
            ).clamp(-1.0, 1.0)

    def pre_step(self):
        """Project the complete joint force after all per-agent action processing."""
        if self.safety_filter_mode == "none":
            self.safety_filter_intervention.zero_()
            self.safety_filter_max_residual.zero_()
            self.safety_filter_mean_residual.zero_()
            self.safety_filter_active_constraints.zero_()
            self.safety_filter_liveness_residual.zero_()
            self.safety_filter_funnel_slope.zero_()
            return

        positions = torch.stack(
            [agent.state.pos for agent in self.world.agents], dim=1
        )
        velocities = torch.stack(
            [agent.state.vel for agent in self.world.agents], dim=1
        )
        nominal_forces = torch.stack(
            [agent.state.force for agent in self.world.agents], dim=1
        )
        masses = torch.tensor(
            [agent.mass for agent in self.world.agents],
            device=self.world.device,
            dtype=positions.dtype,
        )
        funnel_slope = self.safety_funnel_slope
        if self.safety_adaptive_funnel:
            task_command = self._current_task_command()
            task_half_span = self._weighted_local_slots(
                task_command,
                torch.ones(self.world.batch_dim, device=positions.device),
            )[..., 1].abs().amax(dim=-1)
            approach_half_span = (
                task_half_span + self.safety_tracking_error_margin
            )
            corridor_half_clearance = (
                self.corridor_width_batch / 2
                - self.agent_radius
                - self.safety_wall_margin
            ).clamp_min(0.0)
            funnel_slope = torch.relu(
                approach_half_span - corridor_half_clearance
            ) / max(self.safety_lookahead, 1e-6)
        if self.safety_contact_aware_funnel:
            funnel_slope = contact_safe_funnel_slope(
                funnel_slope, self.corridor_width_batch, self.agent_radius,
                self.safety_wall_margin, LINE_MIN_DIST,
            )
        self.safety_filter_funnel_slope = torch.as_tensor(
            funnel_slope, device=positions.device, dtype=positions.dtype
        ).expand(self.world.batch_dim)
        common_kwargs = {
            "masses": masses,
            "pair_margin": self.safety_pair_margin,
            "wall_margin": self.safety_wall_margin,
            "lookahead": self.safety_lookahead,
            "funnel_slope": funnel_slope,
            "k0": self.safety_cbf_k0,
            "k1": self.safety_cbf_k1,
            "iterations": self.safety_projection_iterations,
        }
        if hasattr(self, "corridor_center_velocity"):
            common_kwargs.update(
                corridor_center_velocity=self.corridor_center_velocity,
                corridor_angular_velocity=self.corridor_angular_velocity,
                corridor_width_velocity=self.dynamic_wall_speed,
            )
        if self.safety_filter_mode == "qp_cbf":
            batch_ids = torch.arange(self.world.batch_dim, device=positions.device)
            target = self.waypoint_positions[batch_ids, self.stage]
            task_direction = target - positions.mean(dim=1)
            safe_forces, diagnostics = project_qp_cbf_forces(
                positions,
                velocities,
                nominal_forces,
                self.corridor_center,
                self.corridor_direction,
                self.corridor_width_batch,
                self.corridor_length,
                self.agent_radius,
                task_direction=task_direction,
                safety_slack_penalty=self.safety_qp_slack_penalty,
                liveness_slack_penalty=self.safety_qp_liveness_penalty,
                liveness_tolerance=self.safety_qp_liveness_tolerance,
                step_scale=self.safety_qp_step_scale,
                **common_kwargs,
            )
        else:
            safe_forces, diagnostics = project_cbf_forces(
                positions,
                velocities,
                nominal_forces,
                self.corridor_center,
                self.corridor_direction,
                self.corridor_width_batch,
                self.corridor_length,
                self.agent_radius,
                **common_kwargs,
            )
        for agent_index, agent in enumerate(self.world.agents):
            agent.state.force = safe_forces[:, agent_index]
            agent.action.u = safe_forces[:, agent_index]
        self.safety_filter_intervention = diagnostics["mean_intervention"]
        self.safety_filter_max_residual = diagnostics["max_residual"]
        self.safety_filter_mean_residual = diagnostics["mean_residual"]
        self.safety_filter_active_constraints = diagnostics[
            "active_constraints"
        ]
        self.safety_filter_liveness_residual = diagnostics.get(
            "liveness_residual",
            torch.zeros_like(self.safety_filter_intervention),
        )

    def _to_corridor_lidar(self, lidar: Tensor) -> Tensor:
        """Circularly resample world-frame rays into the corridor frame."""
        n_rays = lidar.shape[-1]
        angle = torch.atan2(
            self.corridor_direction[:, 1], self.corridor_direction[:, 0]
        )
        source = (
            torch.arange(n_rays, device=lidar.device, dtype=lidar.dtype)[None]
            + angle[:, None] * n_rays / (2 * math.pi)
        )
        lower = torch.floor(source).long().remainder(n_rays)
        upper = (lower + 1).remainder(n_rays)
        fraction = source - torch.floor(source)
        return torch.gather(lidar, 1, lower) * (1.0 - fraction) + torch.gather(
            lidar, 1, upper
        ) * fraction

    def done(self):
        return self.episode_completed

    def info(self, agent: Agent) -> Dict[str, Tensor]:
        positions = torch.stack(
            [other.state.pos for other in self.world.agents], dim=1
        )
        team_center = positions.mean(dim=1)
        longitudinal = (
            (team_center - self.corridor_center) * self.corridor_direction
        ).sum(dim=-1)
        return {
            "stage": self.stage.float(),
            "formation_alpha": self.current_alpha,
            "formation_scale": self.current_scale,
            "formation_weights": self.current_weights,
            "task_command": self._current_task_command(),
            "geometry_column_demand": self._geometry_column_weight(
                team_center
            ),
            "inside_corridor": (
                longitudinal.abs() <= self.corridor_length / 2
            ).float(),
            "formation_error": self.current_formation_error,
            "task_formation_error": self.task_formation_error,
            "physical_task_formation_error": self.physical_task_formation_error,
            "afor_adaptation_reward": self.afor_adaptation_reward,
            "geometric_task_distortion": self.current_geometric_task_distortion,
            "feasibility_violation": self.feasibility_violation,
            "actual_feasibility_violation": self.actual_feasibility_violation,
            "physical_wall_violation": self.physical_wall_violation,
            "physical_wall_violation_fraction": self.physical_wall_violation_fraction,
            "formation_target_error": (self.current_alpha - self._geometry_column_weight(torch.stack([other.state.pos for other in self.world.agents], dim=1).mean(dim=1))).abs(),
            "formation_change": self.formation_change,
            "projection_alpha": self.projection_alpha,
            "formation_footprint": self._reference_footprint(
                self.current_weights, self.current_scale
            ),
            "actual_formation_footprint": self.actual_formation_footprint,
            "collision_count": self.collision_count,
            "agent_collision_count": self.agent_collision_count,
            "wall_collision_count": self.wall_collision_count,
            "waypoint_reached": self.just_reached_waypoint.float(),
            "success": self.episode_completed.float(),
            "center_distance": self.center_distance,
            "team_center_x": self.team_center_x,
            "assignment_switch_count": self.assignment_switch_count,
            "path_crossing_events": self.path_crossing_events,
            "minimum_agent_distance": self.minimum_agent_distance,
            "safety_filter_intervention": self.safety_filter_intervention,
            "safety_filter_max_residual": self.safety_filter_max_residual,
            "safety_filter_mean_residual": self.safety_filter_mean_residual,
            "safety_filter_active_constraints": self.safety_filter_active_constraints,
            "safety_filter_liveness_residual": self.safety_filter_liveness_residual,
            "safety_filter_funnel_slope": self.safety_filter_funnel_slope,
            "corridor_width": self.corridor_width_batch,
            "observed_corridor_width": self.observed_corridor_width,
            "conservative_corridor_width": self.conservative_corridor_width,
        }

    def _waypoints(self, batch: int) -> Tensor:
        if batch != self.world.batch_dim:
            raise ValueError("waypoint batch must match the environment batch")
        return self.waypoint_positions

    def _base_templates(self, batch: int) -> Tensor:
        indices = torch.arange(self.n_agents, device=self.world.device).float()
        midpoint = (self.n_agents - 1) / 2
        lateral_rank = indices - midpoint
        wedge = torch.stack(
            [-0.16 * lateral_rank.abs(), 0.22 * lateral_rank], dim=-1
        )
        abreast = torch.stack(
            [torch.zeros_like(indices), lateral_rank * 0.18], dim=-1
        )
        column = torch.stack(
            [lateral_rank * 0.20, torch.zeros_like(indices)], dim=-1
        )
        templates = torch.stack([wedge, abreast, column], dim=0)
        templates = templates - templates.mean(dim=1, keepdim=True)
        return templates.unsqueeze(0).expand(batch, -1, -1, -1)

    def _formation_slots(self, weights: Tensor, scale: Tensor, direction: Tensor) -> Tensor:
        local_slots = self._weighted_local_slots(weights, scale)
        return self._rotate_local_slots(local_slots, direction)

    def _weighted_local_slots(self, weights: Tensor, scale: Tensor) -> Tensor:
        templates = self._base_templates(weights.shape[0])
        return (
            (weights[:, :, None, None] * templates).sum(dim=1)
            * scale[:, None, None]
        )

    @staticmethod
    def _rotate_local_slots(local_slots: Tensor, direction: Tensor) -> Tensor:
        cosine, sine = direction[:, 0], direction[:, 1]
        rotation = torch.stack([cosine, -sine, sine, cosine], dim=-1).reshape(-1, 2, 2)
        return local_slots @ rotation.transpose(-1, -2)

    def _reference_slots(
        self,
        weights: Tensor,
        scale: Tensor,
        direction: Tensor,
        reference_local_slots: Tensor | None = None,
    ) -> Tensor:
        if reference_local_slots is None:
            reference_local_slots = (
                self.current_reference_slots_local
                if self.formation_mode in {"deform", "cc_mdfp"}
                else self._weighted_local_slots(weights, scale)
            )
        return self._rotate_local_slots(reference_local_slots, direction)

    def _formation_footprint(self, weights: Tensor, scale: Tensor) -> Tensor:
        slots = self._weighted_local_slots(weights, scale)
        lateral = slots[..., 1]
        return lateral.amax(dim=-1) - lateral.amin(dim=-1) + 2 * self.agent_radius

    def _reference_footprint(self, weights: Tensor, scale: Tensor) -> Tensor:
        slots = (
            self.current_reference_slots_local
            if self.formation_mode in {"deform", "cc_mdfp"}
            else self._weighted_local_slots(weights, scale)
        )
        lateral = slots[..., 1]
        return lateral.amax(dim=-1) - lateral.amin(dim=-1) + 2 * self.agent_radius

    def _actual_formation_footprint(
        self, positions: Tensor, direction: Tensor
    ) -> Tensor:
        normal = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
        lateral = (positions * normal.unsqueeze(1)).sum(dim=-1)
        return (
            lateral.amax(dim=-1)
            - lateral.amin(dim=-1)
            + 2 * self.agent_radius
        )

    def _physical_wall_violation(
        self,
        positions: Tensor,
        corridor_center: Tensor,
        direction: Tensor,
        corridor_width: Tensor,
    ) -> tuple[Tensor, Tensor]:
        relative = positions - corridor_center[:, None, :]
        normal = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
        longitudinal = (relative * direction[:, None, :]).sum(dim=-1)
        lateral = (relative * normal[:, None, :]).sum(dim=-1)
        inside = longitudinal.abs() <= self.corridor_length / 2
        half_clearance = (
            corridor_width[:, None] / 2 - self.agent_radius
        ).clamp_min(0.0)
        penetration = torch.relu(lateral.abs() - half_clearance)
        active_penetration = torch.where(inside, penetration, 0.0)
        return (
            active_penetration.amax(dim=-1),
            ((active_penetration > 1e-6) & inside).float().sum(dim=-1)
            / inside.float().sum(dim=-1).clamp_min(1.0),
        )

    def _required_formation_width(
        self,
        team_center: Tensor,
        task_command: Tensor,
        corridor_center: Tensor | None = None,
        corridor_direction: Tensor | None = None,
        corridor_width: Tensor | None = None,
    ) -> Tensor:
        corridor_width = (
            self.corridor_width_batch if corridor_width is None else corridor_width
        )
        nominal_width = self._formation_footprint(
            task_command, torch.ones(team_center.shape[0], device=team_center.device)
        )
        demand = self._geometry_column_weight(
            team_center, corridor_center, corridor_direction
        )
        safe_corridor_width = corridor_width - self.projection_clearance
        return nominal_width + demand * (safe_corridor_width - nominal_width)

    def _template_slots(self, alpha: Tensor) -> Tensor:
        weights = torch.zeros(alpha.shape[0], self.N_TEMPLATES, device=alpha.device)
        weights[:, self.TEMPLATE_WEDGE] = 1.0 - alpha
        weights[:, self.TEMPLATE_COLUMN] = alpha
        direction = torch.zeros(alpha.shape[0], 2, device=alpha.device)
        direction[:, 0] = 1.0
        return self._formation_slots(weights, torch.ones_like(alpha), direction)

    @staticmethod
    def _task_error(weights: Tensor, task_command: Tensor) -> Tensor:
        return 0.5 * (weights - task_command).abs().sum(dim=-1)

    def _task_assigned_slots(
        self, positions: Tensor, center: Tensor, task_command: Tensor
    ) -> Tensor:
        """Match the commanded task slots without altering controller state."""
        centered = positions - center.unsqueeze(1)
        scale = torch.ones(task_command.shape[0], device=task_command.device)
        task_slots_local = self._weighted_local_slots(task_command, scale)
        task_slots = self._reference_slots(
            task_command,
            scale,
            self.corridor_direction,
            reference_local_slots=task_slots_local,
        )
        assignment = harden_assignment(
            sinkhorn_assignment(
                centered, task_slots, temperature=self.sinkhorn_temperature
            ),
            straight_through=False,
        )
        return assigned_slots(assignment, task_slots)

    def _physical_task_error(
        self, positions: Tensor, center: Tensor, task_command: Tensor
    ) -> Tensor:
        assigned = self._task_assigned_slots(positions, center, task_command)
        centered = positions - center.unsqueeze(1)
        return torch.linalg.vector_norm(centered - assigned, dim=-1).mean(dim=-1)

    def _afor_reward(self, positions: Tensor, task_command: Tensor) -> Tensor:
        """Normalized spring-damper reward from the AFOR formulation."""
        center = positions.mean(dim=1)
        assigned = self._task_assigned_slots(positions, center, task_command)
        velocities = torch.stack(
            [agent.state.vel for agent in self.world.agents], dim=1
        )
        actual_distance = torch.cdist(positions, positions)
        desired_distance = torch.cdist(assigned, assigned)
        relative_speed = torch.cdist(velocities, velocities)
        pair_mask = torch.triu(
            torch.ones(
                self.n_agents,
                self.n_agents,
                dtype=torch.bool,
                device=positions.device,
            ),
            diagonal=1,
        )
        spring = (actual_distance - desired_distance).abs()[:, pair_mask].mean(dim=-1)
        damper = relative_speed[:, pair_mask].mean(dim=-1)
        return -(self.afor_alpha * spring + (1.0 - self.afor_alpha) * damper)

    def _geometric_task_distortion(
        self, reference_slots: Tensor, task_command: Tensor
    ) -> Tensor:
        task_slots = self._weighted_local_slots(
            task_command,
            torch.ones(task_command.shape[0], device=task_command.device),
        )
        assignment = harden_assignment(
            sinkhorn_assignment(reference_slots, task_slots),
            straight_through=False,
        )
        matched_task_slots = assigned_slots(assignment, task_slots)
        error = torch.linalg.vector_norm(
            reference_slots - matched_task_slots, dim=-1
        ).mean(dim=-1)
        normalizer = torch.sqrt(
            task_slots.square().sum(dim=-1).mean(dim=-1)
        )
        return error / normalizer.clamp_min(1e-6)

    @staticmethod
    def _minimum_distance(positions: Tensor) -> Tensor:
        pairwise = torch.cdist(positions, positions)
        diagonal = torch.eye(positions.shape[1], dtype=torch.bool, device=positions.device).unsqueeze(0)
        return pairwise.masked_fill(diagonal, math.inf).amin(dim=(-2, -1))

    def _formation_error(self, positions: Tensor, center: Tensor, weights: Tensor, scale: Tensor, direction: Tensor, track_assignment: bool = False) -> Tensor:
        centered = positions - center.unsqueeze(1)
        slots = self._assigned_slot_offsets(positions, center, weights, scale, direction, track_assignment=track_assignment)
        self.current_assigned_slots = slots
        return torch.linalg.vector_norm(centered - slots, dim=-1).mean(dim=-1)

    def _assigned_slot_offsets(self, positions: Tensor, center: Tensor, weights: Tensor, scale: Tensor, direction: Tensor, track_assignment: bool = False) -> Tensor:
        centered = positions - center.unsqueeze(1)
        slots = self._reference_slots(weights, scale, direction)
        if self.assignment_mode == "fixed":
            if track_assignment:
                self.assignment_switch_count.zero_()
                self.path_crossing_events = path_crossing_count(
                    centered, slots, safety_distance=2 * self.agent_radius + 0.02
                )
            return slots
        assignment = sinkhorn_assignment(
            centered, slots, temperature=self.sinkhorn_temperature
        )
        assignment = harden_assignment(assignment)
        if self.assignment_mode == "temporal_ot":
            assignment = refine_assignment_by_pair_swaps(
                centered,
                slots,
                assignment,
                self.previous_slot_indices,
                switch_weight=self.assignment_switch_weight,
                crossing_weight=self.assignment_crossing_weight,
                safety_distance=2.2 * self.agent_radius,
            )
        assigned = assigned_slots(assignment, slots)
        if track_assignment:
            slot_indices = assignment.argmax(dim=-1)
            self.assignment_switch_count = (slot_indices != self.previous_slot_indices).float().sum(dim=-1)
            self.previous_slot_indices = slot_indices
            self.path_crossing_events = path_crossing_count(centered, assigned, safety_distance=2.2 * self.agent_radius)
        return assigned

    def _slot_indices(
        self,
        positions: Tensor,
        center: Tensor,
        weights: Tensor,
        scale: Tensor,
        direction: Tensor,
        reference_local_slots: Tensor | None = None,
    ) -> Tensor:
        if self.assignment_mode == "fixed":
            return torch.arange(self.n_agents, device=self.world.device).expand(positions.shape[0], -1)
        centered = positions - center.unsqueeze(1)
        slots = self._reference_slots(
            weights, scale, direction, reference_local_slots
        )
        assignment = sinkhorn_assignment(
            centered, slots, temperature=self.sinkhorn_temperature
        )
        return harden_assignment(assignment, straight_through=False).argmax(dim=-1)
