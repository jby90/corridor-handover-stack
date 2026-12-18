"""Execution-only actuation disturbance with nominal counterfactual forks."""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch

from tcfm_mappo.actuation import ActuationChannel, ActuationCondition


class NominalForkActuatedEnv:
    """Apply disturbances on real steps while deepcopy returns a nominal VMAS env."""

    def __init__(self, base_env, channel: ActuationChannel) -> None:
        self._base_env = base_env
        self.channel = channel
        self.intended_actions: list[torch.Tensor] = []
        self.delivered_actions: list[torch.Tensor] = []

    def __getattr__(self, name):
        return getattr(self._base_env, name)

    def reset(self, *args, **kwargs):
        return self._base_env.reset(*args, **kwargs)

    def step(self, actions):
        intended = torch.stack(list(actions), dim=1)
        delivered = self.channel.apply(intended)
        self.intended_actions.append(intended.detach().clone())
        self.delivered_actions.append(delivered.detach().clone())
        return self._base_env.step(list(delivered.unbind(1)))

    def __deepcopy__(self, memo):
        # Counterfactual rollouts use the nominal plant and cannot access future noise.
        return copy.deepcopy(self._base_env, memo)


class ActuatedEnvFactory:
    """Wrap one or more newly created environments with a matched disturbance."""

    def __init__(
        self,
        make_env: Callable,
        condition: ActuationCondition,
        *,
        disturbance_seed: int,
        horizon: int,
    ) -> None:
        self.make_env = make_env
        self.condition = condition
        self.disturbance_seed = disturbance_seed
        self.horizon = horizon
        self.instances: list[NominalForkActuatedEnv] = []

    def __call__(self, *args, **kwargs):
        base = self.make_env(*args, **kwargs)
        channel = ActuationChannel(
            self.condition,
            self.horizon,
            base.num_envs,
            len(base.agents),
            seed=self.disturbance_seed,
            device=base.device,
        )
        wrapped = NominalForkActuatedEnv(base, channel)
        self.instances.append(wrapped)
        return wrapped


def execution_trace(env: NominalForkActuatedEnv) -> dict[str, torch.Tensor]:
    """Return the complete disturbance and delivered-command provenance."""
    if not env.intended_actions:
        raise RuntimeError("actuated environment has not stepped")
    return {
        "force_noise": env.channel.force_noise.clone(),
        "intended_action": torch.stack(env.intended_actions, dim=1),
        "delivered_action": torch.stack(env.delivered_actions, dim=1),
    }

