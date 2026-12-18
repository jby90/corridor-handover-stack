"""AFOR-style graph policy for controlled same-environment comparisons.

This is an independent implementation of the architecture described by Deng
et al. It intentionally has no dependency on the unlicensed reference code.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from tensordict import TensorDictBase
from torch import Tensor, nn

from benchmarl.models.common import Model, ModelConfig


class _AforMessageLayer(nn.Module):
    """Implement h_i = W_s z_i + sum_j W_m(z_j - z_i)."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.self_projection = nn.Linear(hidden_dim, hidden_dim)
        self.message = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        encoded: Tensor,
        positions: Tensor,
        communication_radius: float,
    ) -> Tensor:
        n_agents = encoded.shape[-2]
        # [batch, receiver, sender, features]
        differences = encoded.unsqueeze(-3) - encoded.unsqueeze(-2)
        relative_positions = positions.unsqueeze(-3) - positions.unsqueeze(-2)
        distances = torch.linalg.vector_norm(relative_positions, dim=-1)
        neighbors = distances <= communication_radius
        identity = torch.eye(n_agents, dtype=torch.bool, device=encoded.device)
        neighbors = neighbors & ~identity
        messages = self.message(differences)
        messages = messages * neighbors.unsqueeze(-1)
        return self.self_projection(encoded) + messages.sum(dim=-2)


class AforGnn(Model):
    """Shared AFOR-style GNN actor or permutation-invariant critic."""

    def __init__(
        self,
        hidden_dim: int,
        communication_radius: float,
        observation_mode: str,
        **kwargs,
    ):
        self.hidden_dim = hidden_dim
        self.communication_radius = communication_radius
        self.observation_mode = observation_mode
        super().__init__(**kwargs)

        self.position_key = next(key for key in self.in_keys if key[-1] == "position")
        self.velocity_key = next(key for key in self.in_keys if key[-1] == "velocity")
        self.ego_key = next(key for key in self.in_keys if key[-1] == "ego")
        self.lidar_key = next(key for key in self.in_keys if key[-1] == "lidar")
        if observation_mode == "released6":
            input_features = 6
        else:
            input_features = (
                self.input_spec[self.ego_key].shape[-1]
                + self.input_spec[self.lidar_key].shape[-1]
            )
        output_features = self.output_leaf_spec.shape[-1]

        self.encoder = nn.Sequential(
            nn.Linear(input_features, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, hidden_dim),
        )
        self.graph = _AforMessageLayer(hidden_dim)
        self.controller = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_features),
        )
        self.to(self.device)

    def _perform_checks(self):
        super()._perform_checks()
        if not self.input_has_agent_dim or not self.share_params:
            raise ValueError("AforGnn requires a shared model with an agent dimension")
        leaf_names = {key[-1] for key in self.input_spec.keys(True, True)}
        if not {"ego", "lidar", "position", "velocity"}.issubset(leaf_names):
            raise ValueError("AforGnn requires the structured TCFM observations")
        if self.hidden_dim <= 0 or self.communication_radius <= 0:
            raise ValueError("invalid AforGnn configuration")
        if self.observation_mode not in {"shared", "released6"}:
            raise ValueError("observation_mode must be 'shared' or 'released6'")

    def _features(self, tensordict: TensorDictBase) -> Tensor:
        position = tensordict.get(self.position_key)
        velocity = tensordict.get(self.velocity_key)
        if self.observation_mode == "released6":
            # The released AFOR model uses [goal - position, position,
            # position + velocity]. In this environment ego[..., 2:4] is the
            # current waypoint displacement.
            target_delta = tensordict.get(self.ego_key)[..., 2:4]
            return torch.cat([target_delta, position, position + velocity], dim=-1)
        return torch.cat(
            [tensordict.get(self.ego_key), tensordict.get(self.lidar_key)], dim=-1
        )

    def _forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        position = tensordict.get(self.position_key)
        encoded = self.encoder(self._features(tensordict))
        encoded = self.graph(encoded, position, self.communication_radius)
        if self.centralised:
            encoded = encoded.mean(dim=-2)
        tensordict.set(self.out_key, self.controller(encoded))
        return tensordict


@dataclass
class AforGnnConfig(ModelConfig):
    hidden_dim: int = 64
    communication_radius: float = 2.0
    observation_mode: str = "shared"

    @staticmethod
    def associated_class():
        return AforGnn
