"""Action-driven A/B/C training with common initialization, reward and task gates.

This is a learning adapter, not a new controller. Historical PD experiments are
left unchanged. Reference-dependent observations are the intended intervention.
"""

import torch

from .reference_comparison import ReferenceComparisonScenario
from .scenario import Scenario


class PhysicalLearningScenario(ReferenceComparisonScenario):
    def __init__(self, reference_method="nominal"):
        if reference_method not in ("nominal", "cc_mdfp"):
            raise ValueError("This learning contract supports nominal and cc_mdfp only")
        super().__init__(reference_method)

    def make_world(self, batch_dim, device, **kwargs):
        if kwargs.get("tracking_gain", 0) != 0:
            raise ValueError("The action-driven contract disallows hidden tracking assistance")
        if kwargs.get("assignment_mode", "sinkhorn") not in ("fixed", "sinkhorn"):
            raise ValueError("This reset contract supports fixed or sinkhorn assignment")
        world = super().make_world(batch_dim, device, **kwargs)
        self.previous_task_potential = torch.zeros(batch_dim, device=device)
        return world

    def _indices(self, env_index):
        if env_index is None:
            return torch.arange(self.world.batch_dim, device=self.world.device)
        return torch.tensor([env_index], device=self.world.device)

    def _refresh_reference(self, indices):
        positions = torch.stack([a.state.pos[indices] for a in self.world.agents], 1)
        center = positions.mean(1)
        command = self._current_task_command()[indices]
        direction = self.corridor_direction[indices]
        scale = torch.ones(len(indices), device=self.world.device)
        if self.reference_method == "nominal":
            weights, alpha = command, torch.zeros_like(scale)
            local = self._weighted_local_slots(weights, scale)
        else:
            weights, scale, alpha, local = self._cc_mdfp_formation_state(
                center, command, corridor_center=self.corridor_center[indices],
                corridor_direction=direction, corridor_width=self.conservative_corridor_width[indices])
        slot_indices = self._slot_indices(positions, center, weights, scale, direction, local)
        rotated = self._rotate_local_slots(local, direction)
        assigned = torch.gather(rotated, 1, slot_indices[..., None].expand(-1, -1, 2))
        error = torch.linalg.vector_norm(positions - center[:, None] - assigned, dim=-1).mean(-1)
        self.current_reference_slots_local[indices] = local
        self.current_weights[indices] = weights
        self.current_scale[indices] = scale
        self.current_alpha[indices] = weights[:, self.TEMPLATE_COLUMN]
        self.projection_alpha[indices] = alpha
        self.current_assigned_slots[indices] = assigned
        self.previous_slot_indices[indices] = slot_indices
        self.current_formation_error[indices] = error
        self.previous_formation_error[indices] = error
        self.task_formation_error[indices] = self._task_error(weights, command)
        self.current_geometric_task_distortion[indices] = self._geometric_task_distortion(local, command)

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        indices = self._indices(env_index)
        command = self._current_task_command()[indices]
        nominal = self._weighted_local_slots(command, torch.ones(len(indices), device=self.world.device))
        shift = self._rotate_local_slots(nominal - self.current_reference_slots_local[indices],
                                        self.corridor_direction[indices])
        for i, agent in enumerate(self.world.agents):
            agent.set_pos(agent.state.pos[indices] + shift[:, i], batch_index=env_index)
        self._refresh_reference(indices)
        all_positions = torch.stack([a.state.pos for a in self.world.agents], 1)
        positions = all_positions[indices]
        center = positions.mean(1)
        exact = self.exact_error(all_positions, self._current_task_command())[indices]
        distance = torch.linalg.vector_norm(self.waypoint_positions[indices, self.stage[indices]] - center, dim=-1)
        demand = self._geometry_column_weight(center, self.corridor_center[indices], self.corridor_direction[indices])
        self.previous_task_potential[indices] = (1 - demand) * exact
        self.exact_task_error[indices] = exact
        self.physical_task_formation_error[indices] = exact
        self.stage_before[indices] = self.stage[indices]
        self.previous_center_distance[indices] = distance
        self.center_distance[indices] = distance
        self.team_center_x[indices] = center[:, 0]
        self.team_reward[indices] = 0
        footprint = self._actual_formation_footprint(positions, self.corridor_direction[indices])
        required = self._required_formation_width(center, command, self.corridor_center[indices],
                                                 self.corridor_direction[indices], self.corridor_width_batch[indices])
        self.actual_formation_footprint[indices] = footprint
        self.actual_feasibility_violation[indices] = torch.relu(footprint - required)
        violation, fraction = self._physical_wall_violation(positions, self.corridor_center[indices],
            self.corridor_direction[indices], self.corridor_width_batch[indices])
        self.physical_wall_violation[indices] = violation
        self.physical_wall_violation_fraction[indices] = fraction
        self.minimum_agent_distance[indices] = self._minimum_distance(positions)

    def prepare_common_initial_state(self):
        raise RuntimeError("PhysicalLearningScenario initializes each reset automatically")

    def observation(self, agent):
        result = super().observation(agent)
        result["capacity"] = torch.stack((self.observed_corridor_width, self.conservative_corridor_width), -1)
        return result

    def process_action(self, agent):
        super().process_action(agent)
        agent.action.u = agent.action.u.clamp(-1., 1.)

    def pre_step(self):
        # Bypass the PD override deliberately; retain only the declared safety layer.
        Scenario.pre_step(self)

    def _compute_team_reward(self):
        previous_distance = self.previous_center_distance.clone()
        previous_actions = self.previous_actions.clone()
        super()._compute_team_reward()
        positions = torch.stack([a.state.pos for a in self.world.agents], 1)
        actions = torch.stack([a.action.u for a in self.world.agents], 1)
        center = positions.mean(1)
        demand = self._geometry_column_weight(center)
        potential = (1 - demand) * self.exact_task_error
        action_change = torch.linalg.vector_norm(actions - previous_actions, dim=-1).mean(-1)
        # Identical physical reward in both arms; no reference-proxy rewards.
        self.team_reward = (
            self.progress_weight * (previous_distance - self.center_distance)
            + self.formation_weight * (self.previous_task_potential - potential)
            - self.absolute_formation_weight * potential
            + self.collision_penalty * self.collision_count
            - self.smoothness_weight * action_change
            - self.feasibility_weight * self.actual_feasibility_violation
            + self.waypoint_bonus * self.just_reached_waypoint.float()
            + self.completion_bonus * self.episode_completed.float()
            - self.time_penalty
        )
        self.previous_task_potential = potential
        advance = self.stage != self.stage_before
        if advance.any():
            # Reset potential to the new command, avoiding a false next-step jump.
            next_error = self.exact_error(positions, self._current_task_command())
            self.previous_task_potential[advance] = ((1 - demand) * next_error)[advance]
            self._refresh_reference(torch.where(advance)[0])
