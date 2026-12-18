"""Robot-specific post-CBF gain, delay, noise, and intermittent hold faults."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .affine_bottleneck import AffineBottleneckScenario
HETEROGENEOUS_FORK_MODES = ("nominal", "oracle", "permuted")


@dataclass(frozen=True)
class HeterogeneousFaultCondition:
    name: str
    failed_gain: float
    failed_delay: int
    noise_std: float = 0.0
    hold_probability: float = 0.0
    onset_step: int = 0
    failed_count: int = 1

    def __post_init__(self) -> None:
        if not 0 < self.failed_gain <= 1:
            raise ValueError("failed_gain must be in (0, 1]")
        if not 0 <= self.failed_delay <= 3:
            raise ValueError("failed_delay must be in [0, 3]")
        if self.noise_std < 0 or not 0 <= self.hold_probability <= 1:
            raise ValueError("invalid noise or hold probability")
        if self.onset_step < 0:
            raise ValueError("onset_step must be non-negative")
        if self.failed_count < 1:
            raise ValueError("failed_count must be positive")


FAULT_CONDITIONS = {
    "gain_delay": HeterogeneousFaultCondition(
        "gain_delay", failed_gain=0.55, failed_delay=2
    ),
    "intermittent": HeterogeneousFaultCondition(
        "intermittent", failed_gain=0.80, failed_delay=1,
        noise_std=0.02, hold_probability=0.10,
    ),
    "mixed_severe": HeterogeneousFaultCondition(
        "mixed_severe", failed_gain=0.40, failed_delay=3,
        noise_std=0.04, hold_probability=0.15,
    ),
    "dual_mixed": HeterogeneousFaultCondition(
        "dual_mixed", failed_gain=0.40, failed_delay=3,
        noise_std=0.04, hold_probability=0.15, failed_count=2,
    ),
}


class HeterogeneousActuationChannel:
    """Apply a reproducible robot-indexed fault after the shared safety filter."""

    def __init__(
        self,
        condition: HeterogeneousFaultCondition,
        horizon: int,
        batch_size: int,
        n_agents: int,
        *,
        seed: int,
        identity_offset: int = 0,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if min(horizon, batch_size, n_agents) < 1:
            raise ValueError("horizon, batch_size, and n_agents must be positive")
        if condition.failed_count > n_agents:
            raise ValueError("failed_count cannot exceed n_agents")
        self.condition = condition
        self.horizon = horizon
        self.batch_size = batch_size
        self.n_agents = n_agents
        self.device = torch.device(device)
        self.dtype = dtype
        primary = torch.arange(batch_size, device=self.device) + identity_offset
        stride = max(1, n_agents // condition.failed_count)
        self.failed_identities = torch.stack([
            (primary + index * stride).remainder(n_agents)
            for index in range(condition.failed_count)
        ], dim=1)
        self.failed_identity = self.failed_identities[:, 0]
        failed_mask = torch.zeros(
            batch_size, n_agents, dtype=torch.bool, device=self.device
        )
        failed_mask.scatter_(1, self.failed_identities, True)
        self.failed_mask = failed_mask
        self.base_gains = torch.ones(
            batch_size, n_agents, dtype=dtype, device=device
        )
        self.base_gains[failed_mask] = condition.failed_gain
        self.base_delays = torch.zeros(
            batch_size, n_agents, dtype=torch.long, device=device
        )
        self.base_delays[failed_mask] = condition.failed_delay
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        noise = torch.randn(
            horizon, batch_size, n_agents, 2, generator=generator, dtype=dtype
        ) * condition.noise_std
        holds = torch.rand(
            horizon, batch_size, n_agents, generator=generator
        ) < condition.hold_probability
        cpu_failed_mask = failed_mask.cpu()
        self.force_noise = (noise * cpu_failed_mask[None, ..., None]).to(device)
        self.hold_table = (holds & cpu_failed_mask[None]).to(device)
        self.gains = self.base_gains.clone()
        self.delays = self.base_delays.clone()
        self.enabled = True
        self.command_history: list[Tensor] = []
        self.previous_delivered = torch.zeros(
            batch_size, n_agents, 2, device=device, dtype=dtype
        )
        self.step_index = 0

    def reset(self) -> None:
        self.command_history = []
        self.previous_delivered.zero_()
        self.step_index = 0

    def configure_counterfactual(self, mode: str) -> None:
        if mode not in HETEROGENEOUS_FORK_MODES:
            raise ValueError(f"invalid heterogeneous fork mode: {mode}")
        self.enabled = mode != "nominal"
        self.gains = (
            self.base_gains.clone()
            if mode != "permuted" else self.base_gains.roll(1, dims=1)
        )
        self.delays = (
            self.base_delays.clone()
            if mode != "permuted" else self.base_delays.roll(1, dims=1)
        )
        # Branches use the declared mean dynamics and cannot read future shocks.
        self.force_noise.zero_()
        self.hold_table.zero_()

    def apply(self, intended: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        expected = (self.batch_size, self.n_agents, 2)
        if intended.shape != expected:
            raise ValueError(f"intended force must have shape {expected}")
        if self.step_index >= self.horizon:
            raise RuntimeError("heterogeneous channel exceeded its horizon")
        self.command_history.append(intended.detach().clone())
        if len(self.command_history) > 4:
            self.command_history.pop(0)
        delayed = torch.zeros_like(intended)
        for delay in range(4):
            source = (
                self.command_history[-1 - delay]
                if len(self.command_history) > delay else torch.zeros_like(intended)
            )
            delayed = torch.where(
                (self.delays == delay)[..., None], source, delayed
            )
        active = self.enabled and self.step_index >= self.condition.onset_step
        gains = self.gains if active else torch.ones_like(self.gains)
        delays = self.delays if active else torch.zeros_like(self.delays)
        if not active:
            delayed = intended
        noisy = gains[..., None] * delayed
        if active:
            noisy = noisy + self.force_noise[self.step_index]
        held = self.hold_table[self.step_index] if active else torch.zeros_like(
            self.hold_table[self.step_index]
        )
        delivered = torch.where(
            held[..., None], self.previous_delivered, noisy
        ).clamp(-1.0, 1.0)
        self.previous_delivered = delivered.detach().clone()
        diagnostics = {
            "gains": gains.clone(), "delays": delays.clone(),
            "held": held.clone(), "noise": (
                self.force_noise[self.step_index].clone()
                if active else torch.zeros_like(intended)
            ),
            "delayed": delayed.clone(),
        }
        self.step_index += 1
        return delivered, diagnostics


class PostCBFHeterogeneousScenario(AffineBottleneckScenario):
    """Inject a heterogeneous channel between CBF projection and integration."""

    def __init__(
        self,
        reference_mode: str = "continuous",
        challenge_kind: str = "affine",
        *,
        fault_condition: HeterogeneousFaultCondition = FAULT_CONDITIONS["gain_delay"],
        fault_seed: int = 0,
        fault_horizon: int = 1000,
        identity_offset: int = 0,
    ) -> None:
        self.fault_condition = fault_condition
        self.fault_seed = fault_seed
        self.fault_horizon = fault_horizon
        self.identity_offset = identity_offset
        super().__init__(reference_mode, challenge_kind)

    def make_world(self, batch_dim, device, **kwargs):
        world = super().make_world(batch_dim, device, **kwargs)
        self.heterogeneous_channel = HeterogeneousActuationChannel(
            self.fault_condition, self.fault_horizon, batch_dim, self.n_agents,
            seed=self.fault_seed, identity_offset=self.identity_offset,
            device=device,
        )
        self.heterogeneous_trace: list[dict[str, Tensor]] = []
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        if env_index is None and hasattr(self, "heterogeneous_channel"):
            self.heterogeneous_channel.reset()
            self.heterogeneous_trace = []

    def configure_heterogeneous_fork(self, mode: str) -> None:
        self.heterogeneous_channel.configure_counterfactual(mode)
        self.heterogeneous_trace = []

    def pre_step(self):
        super().pre_step()
        intended = torch.stack(
            [agent.state.force.clone() for agent in self.world.agents], dim=1
        )
        delivered, diagnostics = self.heterogeneous_channel.apply(intended)
        for index, agent in enumerate(self.world.agents):
            agent.state.force = delivered[:, index]
            agent.action.u = delivered[:, index]
        self.applied_world_force = delivered.clone()
        self.post_cbf_intended_force = intended
        self.post_cbf_delivered_force = delivered
        self.heterogeneous_trace.append({
            "intended": intended.detach().clone(),
            "delivered": delivered.detach().clone(),
            **{key: value.detach().clone() for key, value in diagnostics.items()},
        })


class HeterogeneousForkEnv:
    def __init__(self, base_env, fork_mode: str) -> None:
        if fork_mode not in HETEROGENEOUS_FORK_MODES:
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
        fork.scenario.configure_heterogeneous_fork(self.fork_mode)
        return fork


class HeterogeneousForkEnvFactory:
    def __init__(self, make_env: Callable, fork_mode: str) -> None:
        self.make_env = make_env
        self.fork_mode = fork_mode
        self.instances: list[HeterogeneousForkEnv] = []

    def __call__(self, *args, **kwargs):
        wrapped = HeterogeneousForkEnv(
            self.make_env(*args, **kwargs), self.fork_mode
        )
        self.instances.append(wrapped)
        return wrapped


def heterogeneous_execution_trace(
    scenario: PostCBFHeterogeneousScenario,
) -> dict[str, Tensor]:
    if not scenario.heterogeneous_trace:
        raise RuntimeError("heterogeneous scenario has not stepped")
    keys = ("intended", "delivered", "gains", "delays", "held", "noise", "delayed")
    return {
        key: torch.stack([row[key] for row in scenario.heterogeneous_trace], dim=1)
        for key in keys
    }
