"""First-order lead compensation for identified post-CBF actuation delay."""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch
from torch import Tensor

from .affine_bottleneck import AffineBottleneckScenario
from .delay_estimated_execution import (
    DELAY_ESTIMATED_FORK_MODES, DelayEstimatedForkEnv,
    FrozenForkDelayCapacityScenario,
)


def lead_compensated_command(
    safe_target: Tensor,
    previous_safe_target: Tensor,
    gains: Tensor,
    delays: Tensor,
    *,
    lead_scale: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """Predict the delayed target with a first-order hold and invert gain."""
    if safe_target.shape != previous_safe_target.shape or safe_target.ndim != 3:
        raise ValueError("safe targets must have shape [batch, agents, 2]")
    if gains.shape != safe_target.shape[:2] or delays.shape != gains.shape:
        raise ValueError("gain or delay shape mismatch")
    if lead_scale < 0 or (gains <= 0).any():
        raise ValueError("lead_scale and gains must be positive")
    predicted = safe_target + (
        lead_scale * delays.to(safe_target.dtype)[..., None]
        * (safe_target - previous_safe_target)
    )
    raw = predicted / gains[..., None]
    clipped = raw.clamp(-1.0, 1.0)
    saturated = (raw.abs() > 1.0).any(dim=-1)
    return clipped, saturated


class DelayLeadCompensatedScenario(FrozenForkDelayCapacityScenario):
    """Apply causal gain-delay pre-compensation after the shared CBF target."""

    def __init__(self, *args, lead_scale: float = 1.0, **kwargs):
        self.compensation_mode = "nominal"
        self.lead_scale = lead_scale
        super().__init__(*args, **kwargs)

    def make_world(self, batch_dim, device, **kwargs):
        world = super().make_world(batch_dim, device, **kwargs)
        self._previous_safe_target = None
        self.lead_compensation_trace: list[dict[str, Tensor]] = []
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        if env_index is None:
            self._previous_safe_target = None
            if hasattr(self, "lead_compensation_trace"):
                self.lead_compensation_trace = []

    def configure_real_compensation(self, mode: str) -> None:
        if mode not in DELAY_ESTIMATED_FORK_MODES:
            raise ValueError(f"invalid compensation mode: {mode}")
        self.compensation_mode = mode

    def configure_delay_estimated_fork(self, mode: str) -> None:
        super().configure_delay_estimated_fork(mode)
        self.compensation_mode = mode
        self.lead_compensation_trace = []

    def _compensation_parameters(self) -> tuple[Tensor, Tensor]:
        channel = self.heterogeneous_channel
        if self.compensation_mode == "nominal":
            return torch.ones_like(channel.base_gains), torch.zeros_like(channel.base_delays)
        if self.compensation_mode == "oracle":
            return channel.base_gains, channel.base_delays
        gains = torch.where(
            self.capacity_identified,
            self.capacity_mean_gain.clamp(0.2, 1.0),
            torch.ones_like(self.capacity_mean_gain),
        )
        delays = torch.where(
            self.capacity_identified,
            self.capacity_delay,
            torch.zeros_like(self.capacity_delay),
        )
        if self.compensation_mode == "estimated_permuted":
            gains, delays = gains.roll(1, dims=1), delays.roll(1, dims=1)
        return gains, delays

    def pre_step(self):
        current_velocity = torch.stack(
            [agent.state.vel.clone() for agent in self.world.agents], dim=1
        )
        self._update_delay_capacity(current_velocity)
        # Run geometry update and the unchanged shared CBF, bypassing only the
        # parent heterogeneous channel so compensation can be inserted first.
        AffineBottleneckScenario.pre_step(self)
        safe_target = torch.stack(
            [agent.state.force.clone() for agent in self.world.agents], dim=1
        )
        previous = (
            safe_target if self._previous_safe_target is None
            else self._previous_safe_target
        )
        gains, delays = self._compensation_parameters()
        command, saturated = lead_compensated_command(
            safe_target, previous, gains, delays, lead_scale=self.lead_scale
        )
        delivered, diagnostics = self.heterogeneous_channel.apply(command)
        for index, agent in enumerate(self.world.agents):
            agent.state.force = delivered[:, index]
            agent.action.u = delivered[:, index]
        self.applied_world_force = delivered.clone()
        self.post_cbf_intended_force = command
        self.post_cbf_delivered_force = delivered
        row = {
            "intended": command.detach().clone(),
            "delivered": delivered.detach().clone(),
            **{key: value.detach().clone() for key, value in diagnostics.items()},
        }
        self.heterogeneous_trace.append(row)
        self.lead_compensation_trace.append({
            "safe_target": safe_target.detach().clone(),
            "command": command.detach().clone(),
            "assumed_gain": gains.detach().clone(),
            "assumed_delay": delays.detach().clone(),
            "saturated": saturated.detach().clone(),
        })
        self._previous_safe_target = safe_target.detach().clone()
        self._previous_estimation_command = command.detach().clone()
        self._previous_estimation_velocity = current_velocity


class PreCBFDelayLeadCompensatedScenario(DelayLeadCompensatedScenario):
    """Pre-compensate the requested force and let the shared CBF re-project it."""

    def pre_step(self):
        current_velocity = torch.stack(
            [agent.state.vel.clone() for agent in self.world.agents], dim=1
        )
        self._update_delay_capacity(current_velocity)
        requested_target = torch.stack(
            [agent.state.force.clone() for agent in self.world.agents], dim=1
        )
        previous = (
            requested_target if self._previous_safe_target is None
            else self._previous_safe_target
        )
        gains, delays = self._compensation_parameters()
        pre_cbf_command, saturated = lead_compensated_command(
            requested_target, previous, gains, delays, lead_scale=self.lead_scale
        )
        for index, agent in enumerate(self.world.agents):
            agent.state.force = pre_cbf_command[:, index]
            agent.action.u = pre_cbf_command[:, index]
        AffineBottleneckScenario.pre_step(self)
        post_cbf_command = torch.stack(
            [agent.state.force.clone() for agent in self.world.agents], dim=1
        )
        delivered, diagnostics = self.heterogeneous_channel.apply(post_cbf_command)
        for index, agent in enumerate(self.world.agents):
            agent.state.force = delivered[:, index]
            agent.action.u = delivered[:, index]
        self.applied_world_force = delivered.clone()
        self.post_cbf_intended_force = post_cbf_command
        self.post_cbf_delivered_force = delivered
        self.heterogeneous_trace.append({
            "intended": post_cbf_command.detach().clone(),
            "delivered": delivered.detach().clone(),
            **{key: value.detach().clone() for key, value in diagnostics.items()},
        })
        self.lead_compensation_trace.append({
            "safe_target": requested_target.detach().clone(),
            "command": post_cbf_command.detach().clone(),
            "assumed_gain": gains.detach().clone(),
            "assumed_delay": delays.detach().clone(),
            "saturated": saturated.detach().clone(),
        })
        self._previous_safe_target = requested_target.detach().clone()
        self._previous_estimation_command = post_cbf_command.detach().clone()
        self._previous_estimation_velocity = current_velocity


class LeadCompensationForkEnvFactory:
    def __init__(self, make_env: Callable, fork_mode: str) -> None:
        self.make_env = make_env
        self.fork_mode = fork_mode
        self.instances: list[DelayEstimatedForkEnv] = []

    def __call__(self, *args, **kwargs):
        base = self.make_env(*args, **kwargs)
        base.scenario.configure_real_compensation(self.fork_mode)
        wrapped = DelayEstimatedForkEnv(base, self.fork_mode)
        self.instances.append(wrapped)
        return wrapped


def lead_compensation_trace(scenario: DelayLeadCompensatedScenario) -> dict[str, Tensor]:
    if not scenario.lead_compensation_trace:
        raise RuntimeError("lead-compensation scenario has not stepped")
    keys = ("safe_target", "command", "assumed_gain", "assumed_delay", "saturated")
    return {
        key: torch.stack([row[key] for row in scenario.lead_compensation_trace], dim=1)
        for key in keys
    }
