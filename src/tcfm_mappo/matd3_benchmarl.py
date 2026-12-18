"""BenchMARL-compatible multi-agent TD3 with an exact delayed-update loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple, Type

import torch
from tensordict import TensorDictBase
from tensordict.nn import TensorDictModule
from torchrl.objectives import LossModule, TD3Loss, ValueEstimators

from benchmarl.algorithms.maddpg import Maddpg, MaddpgConfig
from benchmarl.experiment import Experiment


class Matd3(Maddpg):
    """MATD3: decentralized actors and twin centralized action-value critics."""

    def __init__(
        self,
        policy_noise: float,
        noise_clip: float,
        policy_delay: int,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if policy_delay < 1:
            raise ValueError("policy_delay must be positive")
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay

    def _get_loss(
        self, group: str, policy_for_loss: TensorDictModule, continuous: bool
    ) -> Tuple[LossModule, bool]:
        if not continuous:
            raise NotImplementedError("MATD3 requires continuous actions")
        loss_module = TD3Loss(
            actor_network=policy_for_loss,
            qvalue_network=self.get_value_module(group),
            action_spec=self.action_spec[group, "action"],
            num_qvalue_nets=2,
            policy_noise=self.policy_noise,
            noise_clip=self.noise_clip,
            loss_function=self.loss_function,
            delay_actor=True,
            delay_qvalue=True,
        )
        loss_module.set_keys(
            action=(group, "action"),
            state_action_value=(group, "state_action_value"),
            reward=(group, "reward"),
            priority=(group, "td_error"),
            done=(group, "done"),
            terminated=(group, "terminated"),
        )
        loss_module.make_value_estimator(
            ValueEstimators.TD0, gamma=self.experiment_config.gamma
        )
        return loss_module, True

    def _get_parameters(self, group: str, loss: LossModule) -> Dict[str, Iterable]:
        return {
            "loss_actor": list(loss.actor_network_params.flatten_keys().values()),
            "loss_qvalue": list(loss.qvalue_network_params.flatten_keys().values()),
        }


@dataclass
class Matd3Config(MaddpgConfig):
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2

    @staticmethod
    def associated_class() -> Type[Matd3]:
        return Matd3


class Matd3Experiment(Experiment):
    """Run critic updates every step and actor/target updates every d steps."""

    def _setup_algorithm(self) -> None:
        super()._setup_algorithm()
        self._matd3_optimizer_steps = {group: 0 for group in self.group_map}

    def _optimizer_loop(self, group: str) -> TensorDictBase:
        subdata = self.replay_buffers[group].sample().to(self.config.train_device)
        loss_vals = self.losses[group](subdata)
        training_td = loss_vals.detach()
        step = self._matd3_optimizer_steps[group]
        delayed_update = step % self.algorithm.policy_delay == 0

        for loss_name, loss_value in loss_vals.items():
            if loss_name not in self.optimizers[group]:
                continue
            if loss_name == "loss_actor" and not delayed_update:
                continue
            optimizer = self.optimizers[group][loss_name]
            loss_value.backward()
            grad_norm = self._grad_clip(optimizer)
            training_td.set(
                f"grad_norm_{loss_name}",
                torch.tensor(grad_norm, device=self.config.train_device),
            )
            optimizer.step()
            optimizer.zero_grad()

        if not delayed_update:
            training_td.set(
                "grad_norm_loss_actor",
                torch.zeros((), device=self.config.train_device),
            )

        self.replay_buffers[group].update_tensordict_priority(subdata)
        if delayed_update and self.target_updaters[group] is not None:
            self.target_updaters[group].step()
        self._matd3_optimizer_steps[group] = step + 1

        callback_loss = self._on_train_step(subdata, group)
        if callback_loss is not None:
            training_td.update(callback_loss)
        training_td.set(
            "matd3_delayed_actor_update",
            torch.tensor(float(delayed_update), device=self.config.train_device),
        )
        return training_td
