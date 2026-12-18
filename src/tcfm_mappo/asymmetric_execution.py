"""Robot-specific post-CBF actuation faults for causal counterfactual probes."""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch
from torch import Tensor

from .affine_bottleneck import AffineBottleneckScenario


FORK_MODES = ("nominal", "oracle", "permuted")


def robot_gain_matrix(
    batch_size: int,
    n_agents: int,
    failed_gain: float,
    *,
    identity_offset: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Assign one failed robot per episode with balanced rotating identities."""
    if min(batch_size, n_agents) < 1:
        raise ValueError("batch_size and n_agents must be positive")
    if not 0 < failed_gain <= 1:
        raise ValueError("failed_gain must be in (0, 1]")
    gains = torch.ones(batch_size, n_agents, device=device, dtype=dtype)
    episodes = torch.arange(batch_size, device=device)
    failed = (episodes + identity_offset) % n_agents
    gains[episodes, failed] = failed_gain
    return gains


class PostCBFAsymmetricScenario(AffineBottleneckScenario):
    """Apply hidden robot gains after the shared CBF and before integration."""

    def __init__(
        self,
        reference_mode: str = "continuous",
        challenge_kind: str = "affine",
        *,
        failed_gain: float = 0.25,
        identity_offset: int = 0,
        fault_onset_step: int = 0,
    ) -> None:
        if fault_onset_step < 0:
            raise ValueError("fault_onset_step must be non-negative")
        self.failed_gain = failed_gain
        self.identity_offset = identity_offset
        self.fault_onset_step = fault_onset_step
        self.post_cbf_fault_enabled = True
        super().__init__(reference_mode, challenge_kind)

    def make_world(self, batch_dim, device, **kwargs):
        world = super().make_world(batch_dim, device, **kwargs)
        self.base_fault_gains = robot_gain_matrix(
            batch_dim,
            self.n_agents,
            self.failed_gain,
            identity_offset=self.identity_offset,
            device=device,
        )
        self.branch_fault_gains = self.base_fault_gains.clone()
        self.post_cbf_intended_force = torch.zeros(
            batch_dim, self.n_agents, 2, device=device
        )
        self.post_cbf_delivered_force = torch.zeros_like(
            self.post_cbf_intended_force
        )
        self.post_cbf_active_gains = torch.ones(
            batch_dim, self.n_agents, device=device
        )
        self.post_cbf_trace: list[dict[str, Tensor]] = []
        return world

    def configure_counterfactual_fault(self, mode: str) -> None:
        if mode not in FORK_MODES:
            raise ValueError(f"invalid counterfactual fault mode: {mode}")
        self.post_cbf_fault_enabled = mode != "nominal"
        self.branch_fault_gains = (
            self.base_fault_gains.clone()
            if mode != "permuted"
            else self.base_fault_gains.roll(1, dims=1)
        )
        self.post_cbf_trace = []

    def pre_step(self):
        super().pre_step()
        intended = torch.stack(
            [agent.state.force.clone() for agent in self.world.agents], dim=1
        )
        onset = (self.step_count >= self.fault_onset_step)[:, None]
        gains = torch.where(
            onset & self.post_cbf_fault_enabled,
            self.branch_fault_gains,
            torch.ones_like(self.branch_fault_gains),
        )
        delivered = intended * gains[..., None]
        for index, agent in enumerate(self.world.agents):
            agent.state.force = delivered[:, index]
            agent.action.u = delivered[:, index]
        self.post_cbf_intended_force = intended
        self.post_cbf_delivered_force = delivered
        self.post_cbf_active_gains = gains
        self.applied_world_force = delivered.clone()
        self.post_cbf_trace.append(
            {
                "intended": intended.detach().clone(),
                "delivered": delivered.detach().clone(),
                "gains": gains.detach().clone(),
            }
        )


class CounterfactualFaultEnv:
    """Keep real post-CBF faults while controlling only the deepcopy model."""

    def __init__(self, base_env, fork_mode: str) -> None:
        if fork_mode not in FORK_MODES:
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
        fork.scenario.configure_counterfactual_fault(self.fork_mode)
        return fork


class CounterfactualFaultEnvFactory:
    """Wrap each VMAS environment with one declared deepcopy fault mode."""

    def __init__(self, make_env: Callable, fork_mode: str) -> None:
        self.make_env = make_env
        self.fork_mode = fork_mode
        self.instances: list[CounterfactualFaultEnv] = []

    def __call__(self, *args, **kwargs):
        wrapped = CounterfactualFaultEnv(
            self.make_env(*args, **kwargs), self.fork_mode
        )
        self.instances.append(wrapped)
        return wrapped


def post_cbf_execution_trace(scenario: PostCBFAsymmetricScenario) -> dict[str, Tensor]:
    if not scenario.post_cbf_trace:
        raise RuntimeError("post-CBF scenario has not stepped")
    return {
        key: torch.stack([row[key] for row in scenario.post_cbf_trace], dim=1)
        for key in ("intended", "delivered", "gains")
    }
