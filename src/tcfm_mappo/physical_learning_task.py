"""Explicit episode-mode BenchMARL adapter for the physical learning contract."""

import copy
from enum import Enum

from benchmarl.environments.common import Task
from torchrl.envs.libs.vmas import VmasEnv

from .benchmarl_task import TcfmVmasClass, make_task
from .physical_learning import PhysicalLearningScenario


class PhysicalLearningClass(TcfmVmasClass):
    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        config = copy.deepcopy(self.config)
        max_steps = config.pop("max_steps")
        reference_method = config.pop("reference_method")
        return lambda: VmasEnv(scenario=PhysicalLearningScenario(reference_method),
            num_envs=num_envs, continuous_actions=continuous_actions, seed=seed, device=device,
            categorical_actions=True, clamp_actions=True, max_steps=max_steps, **config)

    @staticmethod
    def env_name():
        return "physical_formation_v1"


class PhysicalLearningTask(Task, Enum):
    MISSION = None

    @staticmethod
    def associated_class():
        return PhysicalLearningClass


def make_physical_learning_task(**overrides):
    config = copy.deepcopy(make_task().config)
    for key in ("evaluation_num_envs", "training_episode_mode", "evaluation_episode_mode"):
        del config[key]
    if any(key in overrides for key in ("evaluation_num_envs", "training_episode_mode", "evaluation_episode_mode")):
        raise ValueError("Use explicit episode_mode, never an environment-count heuristic")
    config.update(formation_mode="cc_mdfp", reference_method="nominal", episode_mode="mission",
                  canonicalize_observation=True, assignment_mode="sinkhorn", tracking_gain=0.)
    config.update(overrides)
    return PhysicalLearningTask.MISSION.get_task(config=config)
