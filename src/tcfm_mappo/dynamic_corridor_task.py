"""BenchMARL task adapter for dynamic-aperture physical learning."""

import copy
from enum import Enum

from benchmarl.environments.common import Task
from torchrl.envs.libs.vmas import VmasEnv

from .benchmarl_task import TcfmVmasClass
from .dynamic_corridor import DynamicCorridorScenario
from .physical_learning_task import make_physical_learning_task


class DynamicPhysicalLearningClass(TcfmVmasClass):
    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        config = copy.deepcopy(self.config)
        max_steps = config.pop("max_steps")
        reference_method = config.pop("reference_method")
        return lambda: VmasEnv(
            scenario=DynamicCorridorScenario(reference_method),
            num_envs=num_envs,
            continuous_actions=continuous_actions,
            seed=seed,
            device=device,
            categorical_actions=True,
            clamp_actions=True,
            max_steps=max_steps,
            **config,
        )

    @staticmethod
    def env_name():
        return "dynamic_physical_formation_v1"


class DynamicPhysicalLearningTask(Task, Enum):
    MISSION = None

    @staticmethod
    def associated_class():
        return DynamicPhysicalLearningClass


def make_dynamic_physical_learning_task(**overrides):
    config = copy.deepcopy(make_physical_learning_task().config)
    config.update(
        dynamic_start_width_low=0.44,
        dynamic_start_width_high=0.50,
        dynamic_min_width_low=0.20,
        dynamic_min_width_high=0.26,
        dynamic_close_start_low=45,
        dynamic_close_start_high=65,
        dynamic_close_duration=80,
        dynamic_hold_duration=80,
        dynamic_reopen_duration=60,
    )
    config.update(overrides)
    return DynamicPhysicalLearningTask.MISSION.get_task(config=config)
