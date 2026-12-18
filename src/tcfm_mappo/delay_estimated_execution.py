"""Causal estimated-dynamics forks for heterogeneous C3MR evaluation."""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch

from .delay_online_scenario import OnlineDelayCapacityScenario


DELAY_ESTIMATED_FORK_MODES = (
    "nominal", "estimated", "estimated_permuted", "oracle",
)


class FrozenForkDelayCapacityScenario(OnlineDelayCapacityScenario):
    """Freeze online identification inside imagined counterfactual rollouts."""

    def __init__(self, *args, **kwargs):
        self.delay_capacity_updates_enabled = True
        super().__init__(*args, **kwargs)

    def _update_delay_capacity(self, current_velocity):
        if self.delay_capacity_updates_enabled:
            super()._update_delay_capacity(current_velocity)

    def configure_delay_estimated_fork(self, mode: str) -> None:
        if mode not in DELAY_ESTIMATED_FORK_MODES:
            raise ValueError(f"invalid delay-estimated fork mode: {mode}")
        self.delay_capacity_updates_enabled = False
        channel = self.heterogeneous_channel
        if mode == "nominal":
            channel.enabled = False
            channel.gains = torch.ones_like(channel.base_gains)
            channel.delays = torch.zeros_like(channel.base_delays)
        elif mode == "oracle":
            channel.enabled = True
            channel.gains = channel.base_gains.clone()
            channel.delays = channel.base_delays.clone()
        else:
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
            channel.enabled = True
            channel.gains = gains if mode == "estimated" else gains.roll(1, dims=1)
            channel.delays = delays if mode == "estimated" else delays.roll(1, dims=1)
        # Counterfactual branches know no future random hold/noise realization.
        channel.force_noise.zero_()
        channel.hold_table.zero_()
        self.heterogeneous_trace = []
        self.delay_capacity_trace = []


class DelayEstimatedForkEnv:
    def __init__(self, base_env, fork_mode: str) -> None:
        if fork_mode not in DELAY_ESTIMATED_FORK_MODES:
            raise ValueError(f"invalid fork mode: {fork_mode}")
        self._base_env = base_env
        self.fork_mode = fork_mode

    def __getattr__(self, name):
        return getattr(self._base_env, name)

    def reset(self, *args, **kwargs):
        return self._base_env.reset(*args, **kwargs)

    def step(self, actions):
        return self._base_env.step(actions)

    def __deepcopy__(self, memo):
        fork = copy.deepcopy(self._base_env, memo)
        fork.scenario.configure_delay_estimated_fork(self.fork_mode)
        return fork


class DelayEstimatedForkEnvFactory:
    def __init__(self, make_env: Callable, fork_mode: str) -> None:
        self.make_env = make_env
        self.fork_mode = fork_mode
        self.instances: list[DelayEstimatedForkEnv] = []

    def __call__(self, *args, **kwargs):
        wrapped = DelayEstimatedForkEnv(
            self.make_env(*args, **kwargs), self.fork_mode
        )
        self.instances.append(wrapped)
        return wrapped
