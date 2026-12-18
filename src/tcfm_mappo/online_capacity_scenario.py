"""Causal online capacity estimation on top of post-CBF asymmetric faults."""

from __future__ import annotations

import torch

from .asymmetric_execution import PostCBFAsymmetricScenario
from .capacity_belief import EWRLSCapacityBelief, effective_force_from_velocity


class OnlineCapacityScenario(PostCBFAsymmetricScenario):
    """Estimate robot gains from past commands and current measured velocity."""

    def make_world(self, batch_dim, device, **kwargs):
        world = super().make_world(batch_dim, device, **kwargs)
        self.capacity_belief = EWRLSCapacityBelief(
            batch_dim,
            self.n_agents,
            device=device,
        )
        self.capacity_estimate = torch.ones(batch_dim, self.n_agents, device=device)
        self.capacity_mean_gain = torch.ones_like(self.capacity_estimate)
        self.capacity_gain_std = torch.ones_like(self.capacity_estimate)
        self.capacity_identified = torch.zeros(
            batch_dim, self.n_agents, dtype=torch.bool, device=device
        )
        self._previous_estimation_command = None
        self._previous_estimation_velocity = None
        self.capacity_trace: list[dict[str, torch.Tensor]] = []
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        if env_index is None:
            self._previous_estimation_command = None
            self._previous_estimation_velocity = None

    def _update_capacity_belief(self, current_velocity):
        batch = self.world.batch_dim
        if self._previous_estimation_command is None:
            valid = torch.zeros(
                batch, self.n_agents, dtype=torch.bool, device=self.world.device
            )
            response = torch.zeros_like(current_velocity)
        else:
            masses = torch.tensor(
                [agent.mass for agent in self.world.agents],
                device=self.world.device,
                dtype=current_velocity.dtype,
            )
            response = effective_force_from_velocity(
                self._previous_estimation_velocity,
                current_velocity,
                dt=float(self.world.dt),
                drag=float(self.world._drag),
                masses=masses,
            )
            command = self._previous_estimation_command
            excitation = torch.linalg.vector_norm(command, dim=-1) >= 0.05
            contact_free = self.collision_count[:, None] == 0
            below_speed_limit = torch.stack(
                [
                    torch.linalg.vector_norm(agent.state.vel, dim=-1)
                    < float(agent.max_speed) - 1e-4
                    for agent in self.world.agents
                ],
                dim=1,
            )
            valid = excitation & contact_free & below_speed_limit
            self.capacity_belief.update(command, response, valid)
        snapshot = self.capacity_belief.snapshot()
        self.capacity_estimate = snapshot["capacity"]
        self.capacity_mean_gain = snapshot["mean_gain"]
        self.capacity_gain_std = snapshot["gain_std"]
        self.capacity_identified = snapshot["identified"]
        self.capacity_trace.append(
            {
                **snapshot,
                "valid": valid.clone(),
                "response": response.clone(),
            }
        )

    def pre_step(self):
        current_velocity = torch.stack(
            [agent.state.vel.clone() for agent in self.world.agents], dim=1
        )
        self._update_capacity_belief(current_velocity)
        super().pre_step()
        self._previous_estimation_command = self.post_cbf_intended_force.clone()
        self._previous_estimation_velocity = current_velocity


def online_capacity_trace(scenario: OnlineCapacityScenario) -> dict[str, torch.Tensor]:
    if not scenario.capacity_trace:
        raise RuntimeError("online capacity scenario has not stepped")
    keys = (
        "mean_gain", "gain_std", "capacity", "excitation", "identified",
        "bias", "samples", "valid", "response",
    )
    return {
        key: torch.stack([row[key] for row in scenario.capacity_trace], dim=1)
        for key in keys
    }
