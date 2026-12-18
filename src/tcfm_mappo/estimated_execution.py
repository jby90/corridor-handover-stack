"""Nominal, estimated, permuted, and oracle forks for online C3MR probes."""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch

from .online_capacity_scenario import OnlineCapacityScenario


ESTIMATED_FORK_MODES = ("nominal", "estimated", "estimated_permuted", "oracle")


class FrozenForkOnlineCapacityScenario(OnlineCapacityScenario):
    """Freeze capacity learning inside imagined rollouts, not real execution."""

    def __init__(self, *args, **kwargs):
        self.capacity_updates_enabled = True
        super().__init__(*args, **kwargs)

    def _update_capacity_belief(self, current_velocity):
        if self.capacity_updates_enabled:
            super()._update_capacity_belief(current_velocity)

    def configure_estimated_fork(self, mode: str) -> None:
        if mode not in ESTIMATED_FORK_MODES:
            raise ValueError(f"invalid estimated fork mode: {mode}")
        self.capacity_updates_enabled = False
        if mode == "nominal":
            self.post_cbf_fault_enabled = False
            self.branch_fault_gains = torch.ones_like(self.base_fault_gains)
        elif mode == "oracle":
            self.post_cbf_fault_enabled = True
            self.branch_fault_gains = self.base_fault_gains.clone()
        else:
            identified_mean = torch.where(
                self.capacity_identified,
                self.capacity_mean_gain.clamp(0.2, 1.0),
                torch.ones_like(self.capacity_mean_gain),
            )
            self.post_cbf_fault_enabled = True
            self.branch_fault_gains = (
                identified_mean
                if mode == "estimated"
                else identified_mean.roll(1, dims=1)
            )
        self.post_cbf_trace = []
        self.capacity_trace = []


class EstimatedForkEnv:
    def __init__(self, base_env, fork_mode: str) -> None:
        if fork_mode not in ESTIMATED_FORK_MODES:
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
        fork.scenario.configure_estimated_fork(self.fork_mode)
        return fork


class EstimatedForkEnvFactory:
    def __init__(self, make_env: Callable, fork_mode: str) -> None:
        self.make_env = make_env
        self.fork_mode = fork_mode
        self.instances: list[EstimatedForkEnv] = []

    def __call__(self, *args, **kwargs):
        wrapped = EstimatedForkEnv(
            self.make_env(*args, **kwargs), self.fork_mode
        )
        self.instances.append(wrapped)
        return wrapped
