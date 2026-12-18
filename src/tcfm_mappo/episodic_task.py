"""Explicit BenchMARL registration of the ordinary fault-matched learning task."""
import copy
from enum import Enum

from benchmarl.environments.common import Task
from torchrl.envs.libs.vmas import VmasEnv

from .benchmarl_task import TcfmVmasClass
from .episodic_execution import EpisodicFaultScenario
from .heterogeneous_execution import FAULT_CONDITIONS
from .physical_learning_task import make_physical_learning_task


class EpisodicFaultClass(TcfmVmasClass):
    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        config = copy.deepcopy(self.config)
        horizon = config.pop('max_steps')
        condition = FAULT_CONDITIONS[config.pop('fault_condition')]
        fault_seed = config.pop('fault_seed')
        if config.pop('reference_method') != 'cc_mdfp':
            raise ValueError('This task retains the original continuous formation reference')
        return lambda: VmasEnv(
            scenario=EpisodicFaultScenario(fault_condition=condition,
                fault_seed=fault_seed, fault_horizon=horizon),
            num_envs=num_envs, continuous_actions=continuous_actions,
            seed=seed, device=device, categorical_actions=True,
            clamp_actions=True, max_steps=horizon, **config)

    @staticmethod
    def env_name():
        return 'episodic_fault_learning_v1'


class EpisodicFaultTask(Task, Enum):
    MISSION = None

    @staticmethod
    def associated_class():
        return EpisodicFaultClass


def make_episodic_task(*, dynamic_config, fault_condition='dual_mixed', fault_seed=0, **overrides):
    if fault_condition not in FAULT_CONDITIONS:
        raise ValueError('Unknown fault condition')
    config = copy.deepcopy(make_physical_learning_task().config)
    config.update(reference_method='cc_mdfp', geometry_split='train',
                  task_sequence_split='passage', capacity_noise_std=.02)
    config.update(dynamic_config)
    config.update(overrides)
    if config['tracking_gain'] != 0 or config['safety_filter_mode'] != 'none':
        raise ValueError('Ordinary training disallows tracking assistance or a hidden safety filter')
    if config['max_steps'] != 600 or config['n_agents'] != 5 or config['episode_mode'] != 'mission':
        raise ValueError('The original five-robot 600-frame mission must be preserved')
    config.update(fault_condition=fault_condition, fault_seed=int(fault_seed))
    return EpisodicFaultTask.MISSION.get_task(config=config)
