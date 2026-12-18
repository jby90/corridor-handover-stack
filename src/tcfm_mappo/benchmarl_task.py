"""BenchMARL task adapter for the local TCFM VMAS scenario."""

from __future__ import annotations

import copy
from enum import Enum
from typing import Callable, Dict, List, Optional

from torchrl.data import Composite
from torchrl.envs import EnvBase
from torchrl.envs.libs.vmas import VmasEnv

from benchmarl.environments.common import Task, TaskClass
from benchmarl.utils import DEVICE_TYPING

from .scenario import Scenario


class TcfmVmasClass(TaskClass):
    def get_env_fun(
        self,
        num_envs: int,
        continuous_actions: bool,
        seed: Optional[int],
        device: DEVICE_TYPING,
    ) -> Callable[[], EnvBase]:
        config = copy.deepcopy(self.config)
        max_steps = config.pop("max_steps")
        evaluation_num_envs = config.pop("evaluation_num_envs")
        training_episode_mode = config.pop("training_episode_mode")
        evaluation_episode_mode = config.pop("evaluation_episode_mode")
        episode_mode = (
            evaluation_episode_mode
            if num_envs == evaluation_num_envs
            else training_episode_mode
        )
        return lambda: VmasEnv(
            scenario=Scenario(),
            num_envs=num_envs,
            continuous_actions=continuous_actions,
            seed=seed,
            device=device,
            categorical_actions=True,
            clamp_actions=True,
            max_steps=max_steps,
            episode_mode=episode_mode,
            **config,
        )

    def supports_continuous_actions(self) -> bool:
        return True

    def supports_discrete_actions(self) -> bool:
        return False

    def has_render(self, env: EnvBase) -> bool:
        return True

    def max_steps(self, env: EnvBase) -> int:
        return self.config["max_steps"]

    def group_map(self, env: EnvBase) -> Dict[str, List[str]]:
        return {"agents": [agent.name for agent in env.agents]}

    def state_spec(self, env: EnvBase) -> Optional[Composite]:
        return None

    def action_mask_spec(self, env: EnvBase) -> Optional[Composite]:
        return None

    def observation_spec(self, env: EnvBase) -> Composite:
        observation_spec = env.full_observation_spec_unbatched.clone()
        for group in self.group_map(env):
            if "info" in observation_spec[group]:
                del observation_spec[(group, "info")]
        return observation_spec

    def info_spec(self, env: EnvBase) -> Optional[Composite]:
        info_spec = env.full_observation_spec_unbatched.clone()
        for group in self.group_map(env):
            del info_spec[(group, "observation")]
            if "info" in info_spec[group]:
                return info_spec
        return None

    def action_spec(self, env: EnvBase) -> Composite:
        return env.full_action_spec_unbatched

    @staticmethod
    def env_name() -> str:
        return "tcfm_vmas"


class TcfmTask(Task, Enum):
    MISSION = None

    @staticmethod
    def associated_class():
        return TcfmVmasClass


def make_task(**overrides) -> TcfmVmasClass:
    config = {
        "max_steps": 600,
        "n_agents": 5,
        "corridor_width": 0.34,
        "corridor_length": 1.2,
        "geometry_split": "fixed",
        "task_sequence_split": "fixed",
        "sensor_noise": 0.0,
        "sensor_dropout": 0.0,
        "canonicalize_observation": False,
        "projection_clearance": 0.03,
        "tracking_gain": 0.0,
        "afor_adapt_weight": 1.0,
        "afor_alpha": 0.6,
        "safety_filter_mode": "none",
        "safety_pair_margin": 0.02,
        "safety_wall_margin": 0.015,
        "safety_lookahead": 0.30,
        "safety_funnel_slope": 0.0,
        "safety_adaptive_funnel": False,
        "safety_tracking_error_margin": 0.0,
        "safety_cbf_k0": 16.0,
        "safety_cbf_k1": 8.0,
        "safety_projection_iterations": 8,
        "safety_qp_slack_penalty": 400.0,
        "safety_qp_liveness_penalty": 20.0,
        "safety_qp_liveness_tolerance": 0.05,
        "safety_qp_step_scale": 0.95,
        "capacity_noise_std": 0.0,
        "capacity_confidence_z": 1.645,
        "deform_interval": 0.18,
        "cc_mdfp_library_path": None,
        "lidar_range": 0.8,
        "n_lidar_rays": 24,
        "evaluation_num_envs": 32,
        "training_episode_mode": "mission",
        "evaluation_episode_mode": "mission",
        "initial_stage": None,
    }
    config.update(overrides)
    return TcfmTask.MISSION.get_task(config=config)
