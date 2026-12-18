"""Episode-local version of the frozen heterogeneous force channel.

This is training infrastructure, not a new controller. The first batch tape
matches HeterogeneousActuationChannel; later tapes are keyed by row/episode.
"""
from __future__ import annotations

import hashlib
import struct

import torch
from torch import Tensor

from .affine_bottleneck import AffineBottleneckScenario
from .heterogeneous_execution import (
    FAULT_CONDITIONS, HeterogeneousActuationChannel, HeterogeneousFaultCondition,
)


class EpisodicActuationChannel:
    def __init__(self, condition: HeterogeneousFaultCondition, horizon: int,
                 batch_size: int, n_agents: int, *, seed: int,
                 identity_offset: int = 0, device="cpu", dtype=torch.float32):
        # Reuse the exact initial tape and identity construction, not a replica.
        initial = HeterogeneousActuationChannel(
            condition, horizon, batch_size, n_agents, seed=seed,
            identity_offset=identity_offset, device=device, dtype=dtype)
        self.condition = condition
        self.horizon, self.batch_size, self.n_agents = horizon, batch_size, n_agents
        self.seed, self.identity_offset = int(seed), int(identity_offset)
        self.device, self.dtype = initial.device, dtype
        self.failed_mask = initial.failed_mask
        self.failed_identities = initial.failed_identities
        self.gains, self.delays = initial.gains, initial.delays
        self.force_noise, self.hold_table = initial.force_noise, initial.hold_table
        self.previous_delivered = initial.previous_delivered
        self.command_history = torch.zeros(4, batch_size, n_agents, 2,
                                           device=self.device, dtype=dtype)
        self.steps = torch.zeros(batch_size, device=self.device, dtype=torch.long)
        self.episode_ids = torch.full_like(self.steps, -1)
        self.tape_seeds = [int(seed)] * batch_size

    def _rows(self, indices):
        if indices is None:
            return torch.arange(self.batch_size, device=self.device)
        raw = torch.as_tensor(indices, device=self.device)
        if raw.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("reset indices must be integers")
        if raw.ndim > 1:
            raise ValueError("reset indices must be a scalar or vector")
        rows = raw.long().reshape(-1)
        if len(rows) != len(rows.unique()) or bool(((rows < 0) | (rows >= self.batch_size)).any()):
            raise ValueError("reset indices must be unique valid environment rows")
        return rows

    def _episode_seed(self, row: int, episode: int):
        key = struct.pack('<qqq', self.seed, self.identity_offset + row, episode)
        return int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') & ((1 << 63) - 1)

    def reset(self, indices=None):
        rows = self._rows(indices)
        self.command_history[:, rows] = 0
        self.previous_delivered[rows] = 0
        self.steps[rows] = 0
        self.episode_ids[rows] += 1
        # Each row owns its random stream after the paired initial episode.
        for row in rows.tolist():
            episode = int(self.episode_ids[row])
            if episode == 0:
                continue
            seed = self._episode_seed(row, episode)
            generator = torch.Generator(device='cpu').manual_seed(seed)
            noise = torch.randn(self.horizon, self.n_agents, 2,
                                generator=generator, dtype=self.dtype) * self.condition.noise_std
            held = torch.rand(self.horizon, self.n_agents, generator=generator) < self.condition.hold_probability
            mask = self.failed_mask[row].cpu()
            self.force_noise[:, row] = (noise * mask[None, :, None]).to(self.device)
            self.hold_table[:, row] = (held & mask[None]).to(self.device)
            self.tape_seeds[row] = seed

    def apply(self, intended: Tensor):
        if intended.shape != (self.batch_size, self.n_agents, 2):
            raise ValueError("invalid intended force shape")
        if intended.device != self.device or intended.dtype != self.dtype:
            raise ValueError("intended force device/dtype must match the channel")
        if not bool(torch.isfinite(intended).all()):
            raise ValueError("intended force must be finite")
        if bool((self.episode_ids < 0).any()):
            raise RuntimeError("reset every environment before applying actions")
        if bool((self.steps >= self.horizon).any()):
            raise RuntimeError("reset expired environment rows before applying actions")
        self.command_history = torch.roll(self.command_history, 1, dims=0)
        self.command_history[0] = intended.detach()
        rows = torch.arange(self.batch_size, device=self.device)
        agents = torch.arange(self.n_agents, device=self.device)
        delayed = self.command_history[self.delays, rows[:, None], agents[None]]
        active = self.steps >= self.condition.onset_step
        gains = torch.where(active[:, None], self.gains, torch.ones_like(self.gains))
        delays = torch.where(active[:, None], self.delays, torch.zeros_like(self.delays))
        delayed = torch.where(active[:, None, None], delayed, intended)
        noise = self.force_noise[self.steps, rows]
        noise = torch.where(active[:, None, None], noise, torch.zeros_like(noise))
        held = self.hold_table[self.steps, rows] & active[:, None]
        delivered = torch.where(held[..., None], self.previous_delivered,
                                gains[..., None] * delayed + noise).clamp(-1., 1.)
        self.previous_delivered = delivered.detach().clone()
        self.steps += 1
        return delivered, dict(gains=gains.clone(), delays=delays.clone(),
                              held=held.clone(), noise=noise.clone(), delayed=delayed.clone())


class EpisodicFaultScenario(AffineBottleneckScenario):
    """Unchanged action-driven affine ABC task with episode-local force faults."""
    def __init__(self, reference_mode='continuous', challenge_kind='affine', *,
                 fault_condition=FAULT_CONDITIONS['dual_mixed'], fault_seed=0,
                 fault_horizon=600, identity_offset=0):
        self.fault_condition, self.fault_seed = fault_condition, fault_seed
        self.fault_horizon, self.identity_offset = fault_horizon, identity_offset
        super().__init__(reference_mode, challenge_kind)

    def make_world(self, batch_dim, device, **kwargs):
        world = super().make_world(batch_dim, device, **kwargs)
        self.heterogeneous_channel = EpisodicActuationChannel(
            self.fault_condition, self.fault_horizon, batch_dim, self.n_agents,
            seed=self.fault_seed, identity_offset=self.identity_offset, device=device)
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        if hasattr(self, 'heterogeneous_channel'):
            self.heterogeneous_channel.reset(env_index)
            if hasattr(self, 'post_cbf_intended_force'):
                selector = slice(None) if env_index is None else env_index
                self.post_cbf_intended_force[selector] = 0
                self.post_cbf_delivered_force[selector] = 0

    def pre_step(self):
        super().pre_step()
        intended = torch.stack([agent.state.force.clone() for agent in self.world.agents], 1)
        delivered, _ = self.heterogeneous_channel.apply(intended)
        for index, agent in enumerate(self.world.agents):
            agent.state.force = delivered[:, index]
            agent.action.u = delivered[:, index]
        self.applied_world_force = delivered.clone()
        self.post_cbf_intended_force = intended
        self.post_cbf_delivered_force = delivered
