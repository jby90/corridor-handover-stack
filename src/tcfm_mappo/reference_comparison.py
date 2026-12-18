"""Separate reference-layer experiment with method-independent physical task gates.

This does not change the historical Scenario's reset or acceptance definition.
All arms start at identical canonical task slots and use the same PD/CBF pair.
"""

import torch

from .scenario import Scenario
from .recovery import RecoveryConfig, RecoveryControl
from .reference_benchmark import (
    all_permutations,
    optimal_assignment_distance,
    optimal_assignment_distance_dp,
)

METHODS = ("cc_mdfp", "tc_cfrg", "deform_bound", "deform_observed", "nominal")


class ReferenceComparisonScenario(Scenario):
    def __init__(self, reference_method):
        super().__init__()
        if reference_method not in METHODS:
            raise ValueError("Unknown reference method")
        self.reference_method = reference_method

    def make_world(self, batch_dim, device, **kwargs):
        if kwargs.get("formation_mode") != "cc_mdfp":
            raise ValueError("Common initialization must load the CC-MDFP library in every arm")
        world = super().make_world(batch_dim, device, **kwargs)
        self.exact_task_error = torch.zeros(batch_dim, device=device)
        self.stage_before = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.permutations = (
            all_permutations(self.n_agents, device) if self.n_agents <= 6 else None
        )
        self.pd = RecoveryControl(RecoveryConfig(mode="pure_pd"), batch_dim, device)
        return world

    def exact_error(self, positions, command):
        local = self._to_corridor_frame(positions - positions.mean(dim=1, keepdim=True))
        templates = self._base_templates(positions.shape[0])[0]
        result = torch.zeros(positions.shape[0], device=positions.device)
        for index in range(self.N_TEMPLATES):
            mask = command.argmax(dim=-1) == index
            if mask.any():
                if self.permutations is None:
                    result[mask] = optimal_assignment_distance_dp(
                        local[mask], templates[index]
                    )
                else:
                    result[mask] = optimal_assignment_distance(
                        local[mask], templates[index], self.permutations
                    )
        return result

    def prepare_common_initial_state(self):
        """Call after a full reset, before the first action; partial reset is not used."""
        if self.step_count.any() or self.stage.any():
            raise ValueError("Common initialization requires a fresh complete mission")
        command = self._current_task_command()
        nominal = self._weighted_local_slots(command, torch.ones_like(self.current_scale))
        shift = self._rotate_local_slots(nominal - self.current_reference_slots_local, self.corridor_direction)
        for index, agent in enumerate(self.world.agents):
            agent.set_pos(agent.state.pos + shift[:, index], batch_index=None)
        positions = torch.stack([a.state.pos for a in self.world.agents], dim=1)
        center = positions.mean(dim=1)
        weights, scale = self._next_formation_state(center)
        self.current_weights = weights
        self.current_scale = scale
        self.current_alpha = weights[:, self.TEMPLATE_COLUMN]
        self.current_formation_error = self._formation_error(positions, center, weights, scale,
            self.corridor_direction, track_assignment=True)
        self.previous_formation_error = self.current_formation_error.clone()
        batch = torch.arange(self.world.batch_dim, device=positions.device)
        self.center_distance = torch.linalg.vector_norm(self.waypoint_positions[batch, self.stage] - center, dim=-1)
        self.previous_center_distance = self.center_distance.clone()
        self.exact_task_error = self.exact_error(positions, command)
        self.physical_task_formation_error = self.exact_task_error.clone()
        self.assignment_switch_count.zero_()

    def _next_formation_state(self, center):
        command = self._current_task_command()
        if self.reference_method == "cc_mdfp":
            return super()._next_formation_state(center)
        if self.reference_method == "tc_cfrg":
            weights, scale, alpha = self._projected_formation_state(center, command,
                corridor_width=self.conservative_corridor_width)
            slots = self._weighted_local_slots(weights, scale)
        elif self.reference_method.startswith("deform"):
            width = self.conservative_corridor_width if self.reference_method == "deform_bound" else self.observed_corridor_width
            weights, scale, alpha, slots = self._deform_formation_state(center, command, corridor_width=width)
        else:
            weights = command
            scale = torch.ones(self.world.batch_dim, device=center.device)
            alpha = torch.zeros_like(scale)
            slots = self._weighted_local_slots(weights, scale)
        self.projection_alpha = alpha
        self.current_reference_slots_local = slots
        return weights, scale

    def pre_step(self):
        positions = torch.stack([a.state.pos for a in self.world.agents], dim=1)
        velocities = torch.stack([a.state.vel for a in self.world.agents], dim=1)
        batch = torch.arange(self.world.batch_dim, device=positions.device)
        target = self.waypoint_positions[batch, self.stage]
        candidate = self.pd.forces(positions, velocities, self.current_assigned_slots, target)
        for index, agent in enumerate(self.world.agents):
            agent.state.force = candidate[:, index]
        super().pre_step()

    def _compute_team_reward(self):
        # The parent computes dynamics diagnostics for the old stage; replace only
        # its acceptance transition, completion bonuses and next-target bookkeeping.
        self.stage_before = self.stage.clone()
        command = self._current_task_command().clone()
        super()._compute_team_reward()
        old_reached = self.just_reached_waypoint.clone()
        old_complete = self.episode_completed.clone()
        positions = torch.stack([a.state.pos for a in self.world.agents], dim=1)
        self.exact_task_error = self.exact_error(positions, command)
        reached = (self.center_distance <= self.waypoint_radius) & (self.exact_task_error <= self.formation_tolerance)
        advance = reached & (self.stage_before < self.episode_terminal_stage)
        complete = reached & (self.stage_before == self.episode_terminal_stage)
        self.stage = self.stage_before + advance.long()
        self.just_reached_waypoint = reached
        self.episode_completed = complete
        self.team_reward += self.waypoint_bonus * (reached.float() - old_reached.float())
        self.team_reward += self.completion_bonus * (complete.float() - old_complete.float())
        batch = torch.arange(self.world.batch_dim, device=positions.device)
        next_distance = torch.linalg.vector_norm(self.waypoint_positions[batch, self.stage] - positions.mean(dim=1), dim=-1)
        self.previous_center_distance = torch.where(advance, next_distance, self.center_distance)

    def info(self, agent):
        return {**super().info(agent), "exact_physical_task_error": self.exact_task_error,
                "stage_before_acceptance": self.stage_before.float()}
