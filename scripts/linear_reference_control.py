"""Ordinary linear-to-column reference under the same conservative width input.

This deliberately reuses the existing analytical projection, not the CC-MDFP
library. The shared learning/dynamics contract and historical source stay intact.
"""

import copy
from enum import Enum
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from benchmarl.environments.common import Task
from torchrl.envs.libs.vmas import VmasEnv
from tcfm_mappo.physical_learning import PhysicalLearningScenario
from tcfm_mappo.physical_learning_task import PhysicalLearningClass, make_physical_learning_task
from scripts.evaluate_physical_learning_safety import CommonGuideScenario


class LinearReferenceMixin:
    def reset_world_at(self, env_index=None):
        # Preserve the historical bit-exact physical initialization in every arm.
        self._common_reset = True
        try:
            super().reset_world_at(env_index)
        finally:
            self._common_reset = False
        self._refresh_reference(self._indices(env_index))

    def _cc_mdfp_formation_state(self, team_center, task_command, corridor_center=None,
                                corridor_direction=None, corridor_width=None):
        if getattr(self, "_common_reset", False):
            return super()._cc_mdfp_formation_state(team_center, task_command,
                corridor_center, corridor_direction, corridor_width)
        width = self.conservative_corridor_width if corridor_width is None else corridor_width
        weights, scale, alpha = self._projected_formation_state(team_center, task_command,
            corridor_center, corridor_direction, width)
        return weights, scale, alpha, self._weighted_local_slots(weights, scale)


class LinearLearningScenario(LinearReferenceMixin, PhysicalLearningScenario):
    def __init__(self, reference_method="linear_bound"):
        if reference_method != "linear_bound":
            raise ValueError("This adapter only implements linear_bound")
        # Parent dispatch remains cc_mdfp; the virtual projection method is replaced.
        super().__init__("cc_mdfp")


class LinearGuideScenario(LinearReferenceMixin, CommonGuideScenario):
    def __init__(self, reference_method="linear_bound", guide_offset=0.):
        if reference_method != "linear_bound":
            raise ValueError("This adapter only implements linear_bound")
        super().__init__("cc_mdfp", guide_offset=guide_offset)


def learning_scenario(method):
    return LinearLearningScenario() if method == "linear_bound" else PhysicalLearningScenario(method)


def guide_scenario(method, guide_offset=0.):
    return LinearGuideScenario(guide_offset=guide_offset) if method == "linear_bound" else CommonGuideScenario(method, guide_offset)


class LinearLearningClass(PhysicalLearningClass):
    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        config = copy.deepcopy(self.config)
        max_steps = config.pop("max_steps")
        method = config.pop("reference_method")
        return lambda: VmasEnv(scenario=LinearLearningScenario(method), num_envs=num_envs,
            continuous_actions=continuous_actions, seed=seed, device=device, categorical_actions=True,
            clamp_actions=True, max_steps=max_steps, **config)

    @staticmethod
    def env_name():
        return "physical_linear_reference_v1"


class LinearLearningTask(Task, Enum):
    MISSION = None

    @staticmethod
    def associated_class():
        return LinearLearningClass


def make_linear_task(**overrides):
    config = copy.deepcopy(make_physical_learning_task().config)
    config.update(overrides)
    config["reference_method"] = "linear_bound"
    return LinearLearningTask.MISSION.get_task(config=config)
