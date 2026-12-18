"""Task-preserving dynamic bottlenecks with time-varying pose and width."""

from __future__ import annotations

import math

import torch

from .task_preserving_dynamic import TaskPreservingDynamicScenario


class AffineBottleneckScenario(TaskPreservingDynamicScenario):
    """Translate or rotate the physical passage without changing task labels."""

    CHALLENGE_KINDS = ("straight", "translate", "rotate", "affine")

    def __init__(self, reference_mode: str = "continuous", challenge_kind: str = "affine"):
        if challenge_kind not in self.CHALLENGE_KINDS:
            raise ValueError(f"invalid challenge kind: {challenge_kind}")
        self.challenge_kind = challenge_kind
        super().__init__(reference_mode)

    def make_world(self, batch_dim, device, **kwargs):
        self.challenge_shift_low = kwargs.pop("challenge_shift_low", 0.10)
        self.challenge_shift_high = kwargs.pop("challenge_shift_high", 0.18)
        self.challenge_angle_low_deg = kwargs.pop("challenge_angle_low_deg", 4.0)
        self.challenge_angle_high_deg = kwargs.pop("challenge_angle_high_deg", 10.0)
        if not 0 <= self.challenge_shift_low <= self.challenge_shift_high:
            raise ValueError("invalid challenge shift range")
        if not 0 <= self.challenge_angle_low_deg <= self.challenge_angle_high_deg < 45:
            raise ValueError("invalid challenge angle range")
        world = super().make_world(batch_dim, device, **kwargs)
        self.base_corridor_center = torch.zeros(batch_dim, 2, device=device)
        self.base_corridor_direction = torch.zeros(batch_dim, 2, device=device)
        self.challenge_shift = torch.zeros(batch_dim, device=device)
        self.challenge_angle = torch.zeros(batch_dim, device=device)
        self.challenge_pose_phase = torch.zeros(batch_dim, device=device)
        self.corridor_center_velocity = torch.zeros(batch_dim, 2, device=device)
        self.corridor_angular_velocity = torch.zeros(batch_dim, device=device)
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        indices = self._indices(env_index)
        selector = slice(None) if env_index is None else env_index
        batch = len(indices)
        self.base_corridor_center[selector] = self.corridor_center[indices]
        self.base_corridor_direction[selector] = self.corridor_direction[indices]
        signs = torch.where(
            torch.randint(0, 2, (batch,), device=self.world.device).bool(),
            1.0,
            -1.0,
        )
        shift = torch.empty(batch, device=self.world.device).uniform_(
            self.challenge_shift_low, self.challenge_shift_high
        ) * signs
        angle_signs = torch.where(
            torch.randint(0, 2, (batch,), device=self.world.device).bool(),
            1.0,
            -1.0,
        )
        angle = torch.empty(batch, device=self.world.device).uniform_(
            math.radians(self.challenge_angle_low_deg),
            math.radians(self.challenge_angle_high_deg),
        ) * angle_signs
        if self.challenge_kind == "straight":
            shift.zero_()
            angle.zero_()
        elif self.challenge_kind == "translate":
            angle.zero_()
        elif self.challenge_kind == "rotate":
            shift.zero_()
        self.challenge_shift[selector] = shift
        self.challenge_angle[selector] = angle
        self.challenge_pose_phase[selector] = 0
        self.corridor_center_velocity[selector] = 0
        self.corridor_angular_velocity[selector] = 0

    def scheduled_pose_phase(self):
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
        return close_fraction * (1.0 - reopen_fraction)

    def _apply_challenge_pose(self):
        previous_center = self.corridor_center.clone()
        previous_direction = self.corridor_direction.clone()
        phase = self.scheduled_pose_phase()
        base_direction = self.base_corridor_direction
        base_normal = torch.stack(
            (-base_direction[:, 1], base_direction[:, 0]), dim=-1
        )
        center = (
            self.base_corridor_center
            + phase[:, None] * self.challenge_shift[:, None] * base_normal
        )
        angle = phase * self.challenge_angle
        cosine, sine = torch.cos(angle), torch.sin(angle)
        direction = torch.stack(
            (
                cosine * base_direction[:, 0] - sine * base_direction[:, 1],
                sine * base_direction[:, 0] + cosine * base_direction[:, 1],
            ),
            dim=-1,
        )
        self.corridor_center = center
        self.corridor_direction = direction
        self.challenge_pose_phase = phase
        self.corridor_center_velocity = (center - previous_center) / self.world.dt
        cross = (
            previous_direction[:, 0] * direction[:, 1]
            - previous_direction[:, 1] * direction[:, 0]
        )
        dot = (previous_direction * direction).sum(dim=-1)
        self.corridor_angular_velocity = torch.atan2(cross, dot) / self.world.dt

    def pre_step(self):
        self._apply_challenge_pose()
        super().pre_step()
