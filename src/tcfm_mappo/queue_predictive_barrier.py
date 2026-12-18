"""Queue-aligned predictive CBF for delayed heterogeneous actuators."""

from __future__ import annotations

import torch
from torch import Tensor
from vmas.simulator.utils import LINE_MIN_DIST

from .affine_bottleneck import AffineBottleneckScenario
from .delay_lead_ablation import DelayLeadAblationScenario
from .delay_lead_compensation import lead_compensated_command
from .predictive_actuator_barrier import project_coupled_tube_cbf_forces
from .predictive_delay_safety import delay_tube_radius, feasible_tube_extra
from .safety import contact_safe_funnel_slope


def predict_queue_aligned_state(
    positions: Tensor,
    velocities: Tensor,
    command_history: list[Tensor],
    candidate_command: Tensor,
    gains: Tensor,
    delays: Tensor,
    *,
    dt: float,
    masses: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Predict each batch to its largest identified command-delivery delay."""
    if positions.shape != velocities.shape or positions.shape != candidate_command.shape:
        raise ValueError("position, velocity, and command shapes must match")
    if gains.shape != delays.shape or gains.shape != positions.shape[:2]:
        raise ValueError("gain and delay shapes must match [batch, agents]")
    if dt <= 0 or (gains <= 0).any() or (delays < 0).any():
        raise ValueError("invalid queue-prediction dynamics")
    batch, agents, _ = positions.shape
    mass = masses.to(positions).reshape(1, agents, 1)
    horizon = delays.amax(dim=1)
    predicted_position = positions.clone()
    predicted_velocity = velocities.clone()
    history_length = len(command_history)
    for step in range(int(horizon.max().item())):
        source = torch.zeros_like(candidate_command)
        for delay in range(int(delays.max().item()) + 1):
            history_index = history_length + step - delay
            if history_index < 0:
                value = torch.zeros_like(candidate_command)
            elif history_index < history_length:
                value = command_history[history_index]
            else:
                value = candidate_command
            source = torch.where((delays == delay)[..., None], value, source)
        active = (step < horizon)[:, None, None]
        acceleration = gains[..., None] * source / mass
        next_velocity = predicted_velocity + acceleration * dt
        next_position = predicted_position + next_velocity * dt
        predicted_velocity = torch.where(active, next_velocity, predicted_velocity)
        predicted_position = torch.where(active, next_position, predicted_position)
    return predicted_position, predicted_velocity, horizon


def extrapolate_corridor(
    center: Tensor,
    direction: Tensor,
    width: Tensor,
    center_velocity: Tensor,
    angular_velocity: Tensor,
    width_velocity: Tensor,
    horizon: Tensor,
    *,
    dt: float,
    minimum_width: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Causally extrapolate moving corridor geometry to the delivery horizon."""
    elapsed = horizon.to(width.dtype) * dt
    future_center = center + elapsed[:, None] * center_velocity
    angle = elapsed * angular_velocity
    cosine, sine = torch.cos(angle), torch.sin(angle)
    future_direction = torch.stack(
        (
            cosine * direction[:, 0] - sine * direction[:, 1],
            sine * direction[:, 0] + cosine * direction[:, 1],
        ),
        dim=-1,
    )
    future_width = (width + elapsed * width_velocity).clamp_min(minimum_width)
    return future_center, future_direction, future_width


class QueuePredictiveBarrierScenario(DelayLeadAblationScenario):
    """Align barrier projection with the estimated actuator delivery horizon."""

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
        self.queue_predictive_trace: list[dict[str, Tensor]] = []
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        if env_index is None and hasattr(self, "queue_predictive_trace"):
            self.queue_predictive_trace = []

    def pre_step(self):
        current_velocity = torch.stack(
            [agent.state.vel.clone() for agent in self.world.agents], dim=1
        )
        self._update_delay_capacity(current_velocity)
        requested_target = torch.stack(
            [agent.state.force.clone() for agent in self.world.agents], dim=1
        )
        previous = requested_target if self._previous_safe_target is None else self._previous_safe_target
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
            AffineBottleneckScenario.pre_step(self)
        finally:
            self.safety_filter_mode = original_mode

        positions = torch.stack([agent.state.pos for agent in self.world.agents], dim=1)
        velocities = torch.stack([agent.state.vel for agent in self.world.agents], dim=1)
        masses = torch.tensor(
            [agent.mass for agent in self.world.agents],
            device=positions.device,
            dtype=positions.dtype,
        )
        predicted_positions, predicted_velocities, horizon = predict_queue_aligned_state(
            positions,
            velocities,
            self.heterogeneous_channel.command_history,
            actuator_target,
            gains,
            delays,
            dt=float(self.world.dt),
            masses=masses,
        )
        future_center, future_direction, future_width = extrapolate_corridor(
            self.corridor_center,
            self.corridor_direction,
            self.corridor_width_batch,
            self.corridor_center_velocity,
            self.corridor_angular_velocity,
            self.dynamic_wall_speed,
            horizon,
            dt=float(self.world.dt),
            minimum_width=2 * self.agent_radius + 0.01,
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
            future_width,
            agent_radius=self.agent_radius,
            max_extra=self.delay_tube_max_extra,
        )
        pair_extra = (2.0 * radius.amax(dim=1)).clamp(max=self.pair_tube_max_extra)
        funnel_slope = self.safety_funnel_slope
        if self.safety_contact_aware_funnel:
            funnel_slope = contact_safe_funnel_slope(
                funnel_slope,
                future_width - 2.0 * wall_extra,
                self.agent_radius,
                self.safety_wall_margin,
                LINE_MIN_DIST,
            )
        self.safety_filter_funnel_slope = torch.as_tensor(
            funnel_slope, device=positions.device, dtype=positions.dtype
        ).expand(self.world.batch_dim)
        nominal_delivered = gains[..., None] * actuator_target
        safe_delivered, diagnostic = project_coupled_tube_cbf_forces(
            predicted_positions,
            predicted_velocities,
            nominal_delivered,
            future_center,
            future_direction,
            future_width,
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
        delivered, channel_diagnostic = self.heterogeneous_channel.apply(post_cbf_command)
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
            **{key: value.detach().clone() for key, value in channel_diagnostic.items()},
        })
        self.lead_compensation_trace.append({
            "safe_target": requested_target.detach().clone(),
            "command": post_cbf_command.detach().clone(),
            "assumed_gain": gains.detach().clone(),
            "assumed_delay": delays.detach().clone(),
            "saturated": (lead_saturated | actuator_saturated).detach().clone(),
        })
        self.queue_predictive_trace.append({
            "predicted_position": predicted_positions.detach().clone(),
            "predicted_velocity": predicted_velocities.detach().clone(),
            "horizon": horizon.detach().clone(),
            "future_center": future_center.detach().clone(),
            "future_direction": future_direction.detach().clone(),
            "future_width": future_width.detach().clone(),
            "wall_extra": wall_extra.detach().clone(),
            "pair_extra": pair_extra.detach().clone(),
            "identified": self.capacity_identified.detach().clone(),
            "assumed_gain": gains.detach().clone(),
            "assumed_delay": delays.detach().clone(),
        })
        self._previous_safe_target = requested_target.detach().clone()
        self._previous_estimation_command = post_cbf_command.detach().clone()
        self._previous_estimation_velocity = current_velocity


def queue_predictive_trace(scenario: QueuePredictiveBarrierScenario) -> dict[str, Tensor]:
    if not scenario.queue_predictive_trace:
        raise RuntimeError("queue-predictive barrier has not stepped")
    return {
        key: torch.stack([row[key] for row in scenario.queue_predictive_trace], dim=1)
        for key in scenario.queue_predictive_trace[0]
    }
