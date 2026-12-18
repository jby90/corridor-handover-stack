"""Component ablations for identity-aware gain-delay compensation."""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch
from torch import Tensor

from .delay_estimated_execution import DelayEstimatedForkEnv
from .delay_lead_compensation import PreCBFDelayLeadCompensatedScenario


ABLATION_MODES = (
    "nominal", "gain_only", "delay_only", "full", "full_nominal_fork",
)


def ablation_parameters(
    mode: str, estimated_gains: Tensor, estimated_delays: Tensor,
) -> tuple[Tensor, Tensor]:
    """Select the identified dynamics used by one component ablation."""
    if mode not in ABLATION_MODES:
        raise ValueError(f"invalid ablation mode: {mode}")
    if estimated_gains.shape != estimated_delays.shape:
        raise ValueError("gain and delay shapes must match")
    gains = torch.ones_like(estimated_gains)
    delays = torch.zeros_like(estimated_delays)
    if mode in ("gain_only", "full", "full_nominal_fork"):
        gains = estimated_gains
    if mode in ("delay_only", "full", "full_nominal_fork"):
        delays = estimated_delays
    return gains, delays


class DelayLeadAblationScenario(PreCBFDelayLeadCompensatedScenario):
    """Expose gain inversion, delay lead, and branch-model components separately."""

    def __init__(self, *args, **kwargs):
        self.ablation_mode = "nominal"
        super().__init__(*args, **kwargs)

    def configure_real_ablation(self, mode: str) -> None:
        if mode not in ABLATION_MODES:
            raise ValueError(f"invalid ablation mode: {mode}")
        self.ablation_mode = mode
        self.compensation_mode = "nominal" if mode == "nominal" else "estimated"

    def configure_ablation_fork(self, mode: str) -> None:
        if mode not in ABLATION_MODES:
            raise ValueError(f"invalid ablation mode: {mode}")
        fork_mode = (
            "nominal" if mode in ("nominal", "full_nominal_fork") else "estimated"
        )
        super().configure_delay_estimated_fork(fork_mode)
        self.ablation_mode = mode
        self.compensation_mode = "nominal" if mode == "nominal" else "estimated"

    def _compensation_parameters(self) -> tuple[Tensor, Tensor]:
        if self.ablation_mode == "nominal":
            channel = self.heterogeneous_channel
            estimated_gains = torch.ones_like(channel.base_gains)
            estimated_delays = torch.zeros_like(channel.base_delays)
        else:
            estimated_gains, estimated_delays = super()._compensation_parameters()
        return ablation_parameters(
            self.ablation_mode, estimated_gains, estimated_delays
        )


class DelayLeadAblationForkEnv(DelayEstimatedForkEnv):
    def __init__(self, base_env, ablation_mode: str) -> None:
        if ablation_mode not in ABLATION_MODES:
            raise ValueError(f"invalid ablation mode: {ablation_mode}")
        self._base_env = base_env
        self.fork_mode = ablation_mode

    def __deepcopy__(self, memo):
        fork = copy.deepcopy(self._base_env, memo)
        fork.scenario.configure_ablation_fork(self.fork_mode)
        return fork


class DelayLeadAblationForkEnvFactory:
    def __init__(self, make_env: Callable, ablation_mode: str) -> None:
        self.make_env = make_env
        self.ablation_mode = ablation_mode
        self.instances: list[DelayLeadAblationForkEnv] = []

    def __call__(self, *args, **kwargs):
        base = self.make_env(*args, **kwargs)
        base.scenario.configure_real_ablation(self.ablation_mode)
        wrapped = DelayLeadAblationForkEnv(base, self.ablation_mode)
        self.instances.append(wrapped)
        return wrapped
