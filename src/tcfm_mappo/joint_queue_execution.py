"""Batch execution adapter with causal inputs and transmitted-command bookkeeping."""

from __future__ import annotations

import time

import numpy as np
import torch
from vmas.simulator.utils import LINE_MIN_DIST

from .joint_queue_projection import project_joint_queue_command


def measured_future_walls(scenario, episode, horizon):
    direction = scenario.corridor_direction[episode].numpy()
    normal = np.array([-direction[1], direction[0]])
    center = scenario.corridor_center[episode].numpy()
    center_velocity = scenario.corridor_center_velocity[episode].numpy()
    omega = float(scenario.corridor_angular_velocity[episode])
    width_velocity = float(scenario.dynamic_wall_speed[episode])
    walls = []
    for index, wall in enumerate(scenario.walls):
        current = wall.state.pos[episode].numpy()
        angle = float(wall.state.rot[episode])
        if index < 2:
            sign = np.sign((current-center) @ normal)
            relative = current-center
            velocity = center_velocity + sign * .5 * width_velocity * normal + omega * np.array([-relative[1], relative[0]])
            angular = omega
        else:
            velocity, angular = np.zeros(2), 0.
        elapsed = np.arange(horizon) * float(scenario.world.dt)
        walls.append({"centers": current[None] + elapsed[:, None]*velocity,
                      "angles": angle + elapsed*angular,
                      "length": float(wall.shape.length), "width": float(getattr(wall.shape, "width", 0.0))})
    return walls


class CausalJointQueueAdapter:
    def __init__(self, scenario, config, episodes=None):
        self.scenario, self.config = scenario, config
        self.episodes = episodes
        self.apply_real = scenario.heterogeneous_channel.apply
        self.trace = []
        self.record = True

    def __call__(self, intended):
        scenario = self.scenario
        positions = torch.stack([agent.state.pos for agent in scenario.world.agents], 1).numpy()
        velocities = torch.stack([agent.state.vel for agent in scenario.world.agents], 1).numpy()
        gains, delays = scenario._compensation_parameters()
        history = [value.numpy() for value in scenario.heterogeneous_channel.command_history]
        agents = scenario.world.agents
        masses = np.array([agent.mass for agent in agents])
        drags = np.array([agent.drag if agent.drag is not None else scenario.world._drag for agent in agents])
        speeds = np.array([agent.max_speed if agent.max_speed is not None else np.inf for agent in agents])
        transmitted = intended.numpy().copy()
        episodes = range(len(transmitted)) if self.episodes is None else self.episodes
        for episode in episodes:
            started = time.perf_counter()
            command, diagnostic = project_joint_queue_command(
                positions[episode], velocities[episode], [value[episode] for value in history],
                transmitted[episode], gains[episode].numpy(), delays[episode].numpy(), masses, drags,
                measured_future_walls(scenario, episode, self.config.horizon), scenario.agent_radius, LINE_MIN_DIST,
                speeds, dt=float(scenario.world.dt), substeps=scenario.world._substeps, config=self.config)
            transmitted[episode] = command
            diagnostic.update(episode=int(episode), elapsed_seconds=time.perf_counter()-started,
                              estimated_gains=gains[episode].tolist(), estimated_delays_steps=delays[episode].tolist())
            if self.record:
                self.trace.append(diagnostic)
        # The parent scenario uses this same tensor for its execution log and
        # next-step online identification; it must reflect what was transmitted.
        intended.copy_(torch.as_tensor(transmitted, dtype=intended.dtype, device=intended.device))
        return self.apply_real(intended)


def install_joint_queue_adapter(scenario, config, episodes=None):
    adapter = CausalJointQueueAdapter(scenario, config, episodes)
    scenario.heterogeneous_channel.apply = adapter
    return adapter
