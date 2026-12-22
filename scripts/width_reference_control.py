"""Reference-only width intervention; physical task and actor capacity stay fixed."""

import copy
from enum import Enum

from benchmarl.environments.common import Task
from torchrl.envs.libs.vmas import VmasEnv

from scripts.linear_reference_control import LinearLearningScenario, LinearGuideScenario
from scripts.evaluate_physical_learning_safety import CommonGuideScenario
from tcfm_mappo.physical_learning import PhysicalLearningScenario
from tcfm_mappo.physical_learning_task import PhysicalLearningClass, make_physical_learning_task


class ReferenceWidthMixin:
    def make_world(self, batch_dim, device, **kwargs):
        self.reference_width_source = kwargs.pop("reference_width_source", "bound")
        if self.reference_width_source not in ("bound", "observed"):
            raise ValueError("reference_width_source must be bound or observed")
        self._width_reset = False
        self._width_indices = None
        return super().make_world(batch_dim, device, **kwargs)

    def reset_world_at(self, env_index=None):
        # Initialize through the historical path; intervene only after pose reset.
        self._width_reset = True
        try:
            super().reset_world_at(env_index)
        finally:
            self._width_reset = False
        self._refresh_reference(self._indices(env_index))

    def _refresh_reference(self, indices):
        previous = self._width_indices
        self._width_indices = indices
        try:
            return super()._refresh_reference(indices)
        finally:
            self._width_indices = previous

    def _cc_mdfp_formation_state(self, team_center, task_command, corridor_center=None,
                                corridor_direction=None, corridor_width=None):
        if self.reference_width_source == "observed" and not self._width_reset:
            corridor_width = self.observed_corridor_width
            if self._width_indices is not None:
                corridor_width = corridor_width[self._width_indices]
            if len(corridor_width) != len(team_center):
                raise ValueError("Subset width calls require explicit refresh indices")
        return super()._cc_mdfp_formation_state(team_center, task_command,
            corridor_center, corridor_direction, corridor_width)


class WidthLearningScenario(ReferenceWidthMixin, PhysicalLearningScenario):
    pass


class WidthLinearLearningScenario(ReferenceWidthMixin, LinearLearningScenario):
    pass


class WidthGuideScenario(ReferenceWidthMixin, CommonGuideScenario):
    pass


class WidthLinearGuideScenario(ReferenceWidthMixin, LinearGuideScenario):
    pass


def learning_scenario(method):
    return WidthLinearLearningScenario() if method == "linear_bound" else WidthLearningScenario(method)


def guide_scenario(method, guide_offset=0.):
    return (WidthLinearGuideScenario(guide_offset=guide_offset) if method == "linear_bound"
            else WidthGuideScenario(method, guide_offset=guide_offset))


class WidthLearningClass(PhysicalLearningClass):
    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        config = copy.deepcopy(self.config)
        max_steps = config.pop("max_steps")
        method = config.pop("reference_method")
        return lambda: VmasEnv(scenario=learning_scenario(method), num_envs=num_envs,
            continuous_actions=continuous_actions, seed=seed, device=device, categorical_actions=True,
            clamp_actions=True, max_steps=max_steps, **config)

    @staticmethod
    def env_name():
        return "reference_width_ablation_v1"


class WidthLearningTask(Task, Enum):
    MISSION = None

    @staticmethod
    def associated_class():
        return WidthLearningClass


def make_width_task(**overrides):
    config = copy.deepcopy(make_physical_learning_task().config)
    config.update(overrides)
    return WidthLearningTask.MISSION.get_task(config=config)
