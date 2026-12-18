"""Population-size-independent attention model for BenchMARL."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from tensordict import TensorDictBase
from torch import Tensor, nn

from benchmarl.models.common import Model, ModelConfig


class _NeighborhoodAttentionBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.edge_bias = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_heads),
        )
        self.output = nn.Linear(hidden_dim, hidden_dim)
        self.norm_attention = nn.LayerNorm(hidden_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.Tanh(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.norm_output = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        features: Tensor,
        positions: Tensor,
        velocities: Tensor,
        communication_radius: float,
    ) -> Tensor:
        n_agents = features.shape[-2]
        target_shape = (*features.shape[:-1], self.num_heads, self.head_dim)
        query = self.query(features).reshape(target_shape)
        key = self.key(features).reshape(target_shape)
        value = self.value(features).reshape(target_shape)
        logits = torch.einsum("...ihd,...jhd->...hij", query, key)
        logits = logits / math.sqrt(self.head_dim)

        relative_position = positions.unsqueeze(-3) - positions.unsqueeze(-2)
        relative_velocity = velocities.unsqueeze(-3) - velocities.unsqueeze(-2)
        distance = torch.linalg.vector_norm(relative_position, dim=-1, keepdim=True)
        edge_features = torch.cat(
            [relative_position, relative_velocity, distance], dim=-1
        )
        logits = logits + self.edge_bias(edge_features).movedim(-1, -3)

        neighbors = distance.squeeze(-1) <= communication_radius
        identity = torch.eye(n_agents, dtype=torch.bool, device=features.device)
        neighbors = neighbors | identity
        logits = logits.masked_fill(~neighbors.unsqueeze(-3), -torch.inf)
        attention = torch.softmax(logits, dim=-1)
        attended = torch.einsum("...hij,...jhd->...ihd", attention, value)
        attended = attended.reshape(*features.shape[:-1], -1)
        features = self.norm_attention(features + self.output(attended))
        return self.norm_output(features + self.feed_forward(features))


class SetAttention(Model):
    """Shared masked-attention actor or permutation-invariant critic."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_layers: int,
        communication_radius: float,
        **kwargs,
    ):
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.communication_radius = communication_radius
        super().__init__(**kwargs)

        self.feature_keys = [
            key for key in self.in_keys if key[-1] not in {"position", "velocity"}
        ]
        self.position_key = next(key for key in self.in_keys if key[-1] == "position")
        self.velocity_key = next(key for key in self.in_keys if key[-1] == "velocity")
        input_features = sum(
            self.input_spec[key].shape[-1] for key in self.feature_keys
        )
        output_features = self.output_leaf_spec.shape[-1]

        self.node_encoder = nn.Sequential(
            nn.Linear(input_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.blocks = nn.ModuleList(
            [_NeighborhoodAttentionBlock(hidden_dim, num_heads) for _ in range(num_layers)]
        )
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_features),
        )
        self.to(self.device)

    def _perform_checks(self):
        super()._perform_checks()
        if not self.input_has_agent_dim:
            raise ValueError("SetAttention requires an agent dimension")
        if not self.share_params:
            raise ValueError("SetAttention implements a shared population policy")
        leaf_names = {key[-1] for key in self.input_spec.keys(True, True)}
        if not {"position", "velocity"}.issubset(leaf_names):
            raise ValueError("SetAttention requires position and velocity observation keys")
        for spec in self.input_spec.values(True, True):
            if len(spec.shape) != 2 or spec.shape[-2] != self.n_agents:
                raise ValueError("all SetAttention inputs must be [agents, features]")
        if self.hidden_dim <= 0 or self.num_layers <= 0 or self.communication_radius <= 0:
            raise ValueError("invalid SetAttention configuration")

    def _forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        features = torch.cat(
            [tensordict.get(key) for key in self.feature_keys], dim=-1
        )
        positions = tensordict.get(self.position_key)
        velocities = tensordict.get(self.velocity_key)
        encoded = self.node_encoder(features)
        for block in self.blocks:
            encoded = block(
                encoded,
                positions,
                velocities,
                communication_radius=self.communication_radius,
            )
        if self.centralised:
            encoded = encoded.mean(dim=-2)
        tensordict.set(self.out_key, self.output_head(encoded))
        return tensordict


@dataclass
class SetAttentionConfig(ModelConfig):
    hidden_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    communication_radius: float = 1.2

    @staticmethod
    def associated_class():
        return SetAttention
