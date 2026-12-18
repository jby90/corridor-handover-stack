"""Dynamic-aperture extension of the physical A/B/C mission."""

from __future__ import annotations

import torch

from .formation import lower_confidence_capacity
from .physical_learning import PhysicalLearningScenario


class DynamicCorridorScenario(PhysicalLearningScenario):
    """Close and reopen the corridor smoothly after waypoint A.

    The policy observes the updated capacity after each environment step, so
    control at the next step has a one-step sensing delay. The wall schedule is
    sampled once at reset and is independent of the controller.
    """

    def make_world(self, batch_dim, device, **kwargs):
        self.dynamic_start_width_low = kwargs.pop("dynamic_start_width_low", 0.44)
        self.dynamic_start_width_high = kwargs.pop("dynamic_start_width_high", 0.50)
        self.dynamic_min_width_low = kwargs.pop("dynamic_min_width_low", 0.20)
        self.dynamic_min_width_high = kwargs.pop("dynamic_min_width_high", 0.26)
        self.dynamic_close_start_low = kwargs.pop("dynamic_close_start_low", 45)
        self.dynamic_close_start_high = kwargs.pop("dynamic_close_start_high", 65)
        self.dynamic_close_duration = kwargs.pop("dynamic_close_duration", 80)
        self.dynamic_hold_duration = kwargs.pop("dynamic_hold_duration", 80)
        self.dynamic_reopen_duration = kwargs.pop("dynamic_reopen_duration", 60)
        if not 0 < self.dynamic_start_width_low <= self.dynamic_start_width_high:
            raise ValueError("invalid dynamic start-width range")
        if not 0 < self.dynamic_min_width_low <= self.dynamic_min_width_high:
            raise ValueError("invalid dynamic minimum-width range")
        if self.dynamic_min_width_high >= self.dynamic_start_width_low:
            raise ValueError("dynamic minimum width must be below the start width")
        if self.dynamic_close_start_low < 1 or self.dynamic_close_start_low > self.dynamic_close_start_high:
            raise ValueError("invalid dynamic close-start range")
        if min(self.dynamic_close_duration, self.dynamic_hold_duration, self.dynamic_reopen_duration) < 1:
            raise ValueError("dynamic phase durations must be positive")
        world = super().make_world(batch_dim, device, **kwargs)
        self.dynamic_start_width = torch.zeros(batch_dim, device=device)
        self.dynamic_min_width = torch.zeros(batch_dim, device=device)
        self.dynamic_close_start = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.dynamic_capacity_bias = torch.zeros(batch_dim, device=device)
        self.dynamic_previous_width = torch.zeros(batch_dim, device=device)
        self.dynamic_wall_speed = torch.zeros(batch_dim, device=device)
        self.requested_world_force = torch.zeros(batch_dim, self.n_agents, 2, device=device)
        self.applied_world_force = torch.zeros_like(self.requested_world_force)
        return world

    def _sample_geometry(self, batch):
        center, direction, _ = super()._sample_geometry(batch)
        width = torch.empty(batch, device=self.world.device).uniform_(
            self.dynamic_start_width_low, self.dynamic_start_width_high
        )
        return center, direction, width

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        indices = self._indices(env_index)
        selector = slice(None) if env_index is None else env_index
        batch = len(indices)
        start_width = self.corridor_width_batch[indices].clone()
        minimum = torch.empty(batch, device=self.world.device).uniform_(
            self.dynamic_min_width_low, self.dynamic_min_width_high
        )
        minimum = torch.minimum(minimum, start_width - 0.02)
        minimum = minimum.clamp_min(2 * self.agent_radius + 0.01)
        close_start = torch.randint(
            self.dynamic_close_start_low,
            self.dynamic_close_start_high + 1,
            (batch,),
            device=self.world.device,
        )
        self.dynamic_start_width[selector] = start_width
        self.dynamic_min_width[selector] = minimum
        self.dynamic_close_start[selector] = close_start
        self.dynamic_capacity_bias[selector] = self.observed_corridor_width[indices] - start_width
        self.dynamic_previous_width[selector] = start_width
        self.dynamic_wall_speed[selector] = 0
        self.requested_world_force[selector] = 0
        self.applied_world_force[selector] = 0

    @staticmethod
    def _smoothstep(value):
        value = value.clamp(0.0, 1.0)
        return value * value * (3.0 - 2.0 * value)

    def scheduled_width(self):
        step = self.step_count.float()
        close_start = self.dynamic_close_start.float()
        close_end = close_start + self.dynamic_close_duration
        reopen_start = close_end + self.dynamic_hold_duration
        close_fraction = self._smoothstep(
            (step - close_start) / self.dynamic_close_duration
        )
        reopen_fraction = self._smoothstep(
            (step - reopen_start) / self.dynamic_reopen_duration
        )
        closed = self.dynamic_start_width + close_fraction * (
            self.dynamic_min_width - self.dynamic_start_width
        )
        return closed + reopen_fraction * (
            self.dynamic_start_width - self.dynamic_min_width
        )

    def _apply_dynamic_width(self, width):
        normal = torch.stack(
            [-self.corridor_direction[:, 1], self.corridor_direction[:, 0]], dim=-1
        )
        wall_distance = width / 2 + self.wall_block_width / 2
        rotation = torch.atan2(
            self.corridor_direction[:, 1], self.corridor_direction[:, 0]
        ).unsqueeze(-1)
        for index, sign in enumerate((1.0, -1.0)):
            self.walls[index].set_pos(
                self.corridor_center + sign * wall_distance[:, None] * normal,
                batch_index=None,
            )
            self.walls[index].set_rot(rotation, batch_index=None)
        self.corridor_width_batch = width
        self.observed_corridor_width = width + self.dynamic_capacity_bias
        self.conservative_corridor_width = lower_confidence_capacity(
            self.observed_corridor_width,
            self.capacity_noise_std,
            self.capacity_confidence_z,
            minimum_width=2 * self.agent_radius,
        )

    def pre_step(self):
        current_width = self.scheduled_width()
        self.dynamic_wall_speed = (
            current_width - self.dynamic_previous_width
        ) / self.world.dt
        self.dynamic_previous_width = current_width.clone()
        self._apply_dynamic_width(current_width)
        self.requested_world_force = torch.stack(
            [agent.state.force.clone() for agent in self.world.agents], dim=1
        )
        super().pre_step()
        self.applied_world_force = torch.stack(
            [agent.action.u.clone() for agent in self.world.agents], dim=1
        )
