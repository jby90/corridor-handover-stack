"""Coupled actuator-space CBF with belief-conditioned delay tubes."""

from __future__ import annotations

import torch
from torch import Tensor
from vmas.simulator.utils import LINE_MIN_DIST

from .affine_bottleneck import AffineBottleneckScenario
from .delay_lead_ablation import DelayLeadAblationScenario
from .delay_lead_compensation import lead_compensated_command
from .predictive_delay_safety import delay_tube_radius, feasible_tube_extra
from .safety import (
    _build_cbf_constraints,
    _project_halfspace,
    contact_safe_funnel_slope,
)


def project_coupled_tube_cbf_forces(
    positions: Tensor,
    velocities: Tensor,
    nominal_delivered_forces: Tensor,
    corridor_center: Tensor,
    corridor_direction: Tensor,
    corridor_width: Tensor,
    wall_tube_extra: Tensor,
    pair_tube_extra: Tensor,
    *,
    corridor_length: float,
    agent_radius: float,
    masses: Tensor,
    pair_margin: float,
    wall_margin: float,
    lookahead: float,
    funnel_slope: float | Tensor,
    k0: float,
    k1: float,
    max_force: float = 1.0,
    iterations: int = 12,
    corridor_center_velocity: Tensor | None = None,
    corridor_angular_velocity: Tensor | None = None,
    corridor_width_velocity: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Project mean delivered forces with per-environment wall and pair tubes."""
    batch = positions.shape[0]
    if positions.ndim != 3 or positions.shape[-1] != 2:
        raise ValueError("positions must have shape [batch, agents, 2]")
    if velocities.shape != positions.shape or nominal_delivered_forces.shape != positions.shape:
        raise ValueError("velocity and force shapes must match positions")
    if wall_tube_extra.shape != (batch,) or pair_tube_extra.shape != (batch,):
        raise ValueError("tube extras must have shape [batch]")
    if (wall_tube_extra < 0).any() or (pair_tube_extra < 0).any():
        raise ValueError("tube extras must be non-negative")
    effective_width = corridor_width - 2.0 * wall_tube_extra
    effective_pair_margin = pair_margin + pair_tube_extra
    controls = nominal_delivered_forces.clamp(-max_force, max_force).clone()
    mass_tensor = masses.to(positions).reshape(1, -1, 1)
    normals, bounds, active = _build_cbf_constraints(
        positions,
        velocities,
        corridor_center,
        corridor_direction,
        effective_width,
        corridor_length,
        agent_radius,
        mass_tensor,
        effective_pair_margin,
        wall_margin,
        lookahead,
        funnel_slope,
        k0,
        k1,
        corridor_center_velocity,
        corridor_angular_velocity,
        corridor_width_velocity,
    )
    for _ in range(iterations):
        for index in range(normals.shape[1]):
            controls = _project_halfspace(
                controls,
                normals[:, index],
                bounds[:, index],
                active[:, index],
                max_force,
            )
    values = torch.einsum("bmnd,bnd->bm", normals, controls)
    residual = torch.where(active, torch.relu(bounds - values), 0.0)
    active_counts = active.to(positions.dtype).sum(dim=-1)
    return controls, {
        "mean_intervention": torch.linalg.vector_norm(
            controls - nominal_delivered_forces, dim=-1
        ).mean(dim=-1),
        "max_residual": residual.amax(dim=-1),
        "mean_residual": residual.sum(dim=-1) / active_counts.clamp_min(1.0),
        "active_constraints": active_counts,
        "effective_width": effective_width,
        "effective_pair_margin": effective_pair_margin,
    }


class CoupledActuatorBarrierScenario(DelayLeadAblationScenario):
    """Apply delay tubes jointly to wall and pair constraints in force space."""

    def __init__(
        self,
        *args,
        delay_tube_scale: float = 0.1,
        delay_tube_max_extra: float = 0.02,
        delay_tube_disturbance_bound: float = 0.04,
        pair_tube_max_extra: float = 0.02,
        **kwargs,
    ):
        self.delay_tube_scale = delay_tube_scale
        self.delay_tube_max_extra = delay_tube_max_extra
        self.delay_tube_disturbance_bound = delay_tube_disturbance_bound
        self.pair_tube_max_extra = pair_tube_max_extra
        super().__init__(*args, **kwargs)

    def make_world(self, batch_dim, device, **kwargs):
        world = super().make_world(batch_dim, device, **kwargs)
        self.coupled_tube_trace: list[dict[str, Tensor]] = []
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        if env_index is None and hasattr(self, "coupled_tube_trace"):
            self.coupled_tube_trace = []

    def pre_step(self):
        current_velocity = torch.stack(
            [agent.state.vel.clone() for agent in self.world.agents], dim=1
        )
        self._update_delay_capacity(current_velocity)
        requested_target = torch.stack(
            [agent.state.force.clone() for agent in self.world.agents], dim=1
        )
        previous = (
            requested_target
            if self._previous_safe_target is None
            else self._previous_safe_target
        )
        gains, delays = self._compensation_parameters()
        actuator_target, lead_saturated = lead_compensated_command(
            requested_target,
            previous,
            gains,
            delays,
            lead_scale=self.lead_scale,
        )
        for index, agent in enumerate(self.world.agents):
            agent.state.force = actuator_target[:, index]
            agent.action.u = actuator_target[:, index]

        original_mode = self.safety_filter_mode
        self.safety_filter_mode = "none"
        try:
            # Update moving geometry while bypassing the original command-space CBF.
            AffineBottleneckScenario.pre_step(self)
        finally:
            self.safety_filter_mode = original_mode

        positions = torch.stack(
            [agent.state.pos for agent in self.world.agents], dim=1
        )
        velocities = torch.stack(
            [agent.state.vel for agent in self.world.agents], dim=1
        )
        radius = delay_tube_radius(
            gains,
            delays,
            self.capacity_identified,
            dt=float(self.world.dt),
            disturbance_bound=self.delay_tube_disturbance_bound,
            tube_scale=self.delay_tube_scale,
        )
        wall_extra = feasible_tube_extra(
            radius,
            self.corridor_width_batch,
            agent_radius=self.agent_radius,
            max_extra=self.delay_tube_max_extra,
        )
        pair_extra = (2.0 * radius.amax(dim=1)).clamp(
            max=self.pair_tube_max_extra
        )
        funnel_slope = self.safety_funnel_slope
        if self.safety_contact_aware_funnel:
            funnel_slope = contact_safe_funnel_slope(
                funnel_slope,
                self.corridor_width_batch - 2.0 * wall_extra,
                self.agent_radius,
                self.safety_wall_margin,
                LINE_MIN_DIST,
            )
        self.safety_filter_funnel_slope = torch.as_tensor(
            funnel_slope, device=positions.device, dtype=positions.dtype
        ).expand(self.world.batch_dim)
        masses = torch.tensor(
            [agent.mass for agent in self.world.agents],
            device=positions.device,
            dtype=positions.dtype,
        )
        nominal_delivered = gains[..., None] * actuator_target
        safe_delivered, diagnostic = project_coupled_tube_cbf_forces(
            positions,
            velocities,
            nominal_delivered,
            self.corridor_center,
            self.corridor_direction,
            self.corridor_width_batch,
            wall_extra,
            pair_extra,
            corridor_length=self.corridor_length,
            agent_radius=self.agent_radius,
            masses=masses,
            pair_margin=self.safety_pair_margin,
            wall_margin=self.safety_wall_margin,
            lookahead=self.safety_lookahead,
            funnel_slope=funnel_slope,
            k0=self.safety_cbf_k0,
            k1=self.safety_cbf_k1,
            iterations=self.safety_projection_iterations,
            corridor_center_velocity=self.corridor_center_velocity,
            corridor_angular_velocity=self.corridor_angular_velocity,
            corridor_width_velocity=self.dynamic_wall_speed,
        )
        raw_command = safe_delivered / gains[..., None].clamp_min(0.2)
        post_cbf_command = raw_command.clamp(-1.0, 1.0)
        actuator_saturated = (raw_command.abs() > 1.0).any(dim=-1)
        delivered, channel_diagnostic = self.heterogeneous_channel.apply(
            post_cbf_command
        )
        for index, agent in enumerate(self.world.agents):
            agent.state.force = delivered[:, index]
            agent.action.u = delivered[:, index]
        self.applied_world_force = delivered.clone()
        self.post_cbf_intended_force = post_cbf_command
        self.post_cbf_delivered_force = delivered
        self.safety_filter_intervention = diagnostic["mean_intervention"]
        self.safety_filter_max_residual = diagnostic["max_residual"]
        self.safety_filter_mean_residual = diagnostic["mean_residual"]
        self.safety_filter_active_constraints = diagnostic["active_constraints"]
        self.heterogeneous_trace.append({
            "intended": post_cbf_command.detach().clone(),
            "delivered": delivered.detach().clone(),
            **{
                key: value.detach().clone()
                for key, value in channel_diagnostic.items()
            },
        })
        self.lead_compensation_trace.append({
            "safe_target": requested_target.detach().clone(),
            "command": post_cbf_command.detach().clone(),
            "assumed_gain": gains.detach().clone(),
            "assumed_delay": delays.detach().clone(),
            "saturated": (lead_saturated | actuator_saturated).detach().clone(),
        })
        self.coupled_tube_trace.append({
            "agent_radius": radius.detach().clone(),
            "wall_extra": wall_extra.detach().clone(),
            "pair_extra": pair_extra.detach().clone(),
            "effective_width": diagnostic["effective_width"].detach().clone(),
            "effective_pair_margin": diagnostic[
                "effective_pair_margin"
            ].detach().clone(),
            "identified": self.capacity_identified.detach().clone(),
            "assumed_gain": gains.detach().clone(),
            "assumed_delay": delays.detach().clone(),
        })
        self._previous_safe_target = requested_target.detach().clone()
        self._previous_estimation_command = post_cbf_command.detach().clone()
        self._previous_estimation_velocity = current_velocity


def coupled_tube_trace(
    scenario: CoupledActuatorBarrierScenario,
) -> dict[str, Tensor]:
    if not scenario.coupled_tube_trace:
        raise RuntimeError("coupled actuator barrier has not stepped")
    return {
        key: torch.stack(
            [row[key] for row in scenario.coupled_tube_trace], dim=1
        )
        for key in scenario.coupled_tube_trace[0]
    }
