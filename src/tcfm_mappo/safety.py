"""Control-barrier projection for the VMAS execution layer."""

from __future__ import annotations

import torch
from torch import Tensor


def contact_safe_funnel_slope(
    slope: float | Tensor,
    corridor_width: Tensor,
    agent_radius: float,
    wall_margin: float,
    contact_padding: float,
    numerical_guard: float = 1e-5,
) -> Tensor:
    """Cap a tapered wall boundary to exclude stationary corner contact.

    The corner-to-line distance is a / sqrt(1 + slope**2), where a is
    the actual lateral inset after the zero-clearance clamp. This geometric
    correction is not a dynamic CBF invariance guarantee.
    """
    parameters = torch.tensor([agent_radius, wall_margin, contact_padding, numerical_guard])
    if not torch.isfinite(parameters).all() or agent_radius <= 0 or min(wall_margin, contact_padding, numerical_guard) < 0:
        raise ValueError("Invalid contact geometry")
    raw = torch.as_tensor(slope, device=corridor_width.device, dtype=corridor_width.dtype)
    if not torch.isfinite(raw).all() or (raw < 0).any():
        raise ValueError("Funnel slope must be finite and non-negative")
    if not torch.isfinite(corridor_width).all() or (corridor_width <= 0).any():
        raise ValueError("Corridor width must be finite and positive")
    contact_radius = agent_radius + contact_padding + numerical_guard
    inset = torch.minimum(corridor_width / 2, corridor_width.new_tensor(agent_radius + wall_margin))
    if (inset < contact_radius).any():
        raise ValueError("Corridor/inset cannot accommodate the contact radius; slope clipping is insufficient")
    limit = torch.sqrt(torch.clamp((inset / contact_radius).square() - 1, min=0))
    return torch.minimum(raw, limit)


def _project_halfspace(
    controls: Tensor,
    normal: Tensor,
    lower_bound: Tensor,
    active: Tensor,
    max_force: float,
) -> Tensor:
    """Project batched controls onto ``normal @ controls >= lower_bound``."""
    value = (normal * controls).sum(dim=(-2, -1))
    deficit = torch.relu(lower_bound - value)
    correction = deficit / normal.square().sum(dim=(-2, -1)).clamp_min(1e-9)
    correction = torch.where(active, correction, torch.zeros_like(correction))
    return (controls + correction[:, None, None] * normal).clamp(
        -max_force, max_force
    )


def _build_cbf_constraints(
    positions: Tensor,
    velocities: Tensor,
    corridor_center: Tensor,
    corridor_direction: Tensor,
    corridor_width: Tensor,
    corridor_length: float,
    agent_radius: float,
    masses: Tensor,
    pair_margin: float,
    wall_margin: float,
    lookahead: float,
    funnel_slope: float | Tensor,
    k0: float,
    k1: float,
    corridor_center_velocity: Tensor | None = None,
    corridor_angular_velocity: Tensor | None = None,
    corridor_width_velocity: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build batched inequalities ``normal @ force >= lower_bound``."""
    batch, n_agents, _ = positions.shape
    inverse_mass = masses.reciprocal()
    slope = torch.as_tensor(
        funnel_slope, device=positions.device, dtype=positions.dtype
    )
    if slope.ndim == 0:
        slope = slope.expand(batch)
    if slope.shape != (batch,):
        raise ValueError("funnel_slope must be scalar or have shape [batch]")
    slope = slope[:, None]
    direction = corridor_direction / torch.linalg.vector_norm(
        corridor_direction, dim=-1, keepdim=True
    ).clamp_min(1e-9)
    normal_axis = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
    center_velocity = (
        torch.zeros_like(corridor_center)
        if corridor_center_velocity is None
        else corridor_center_velocity
    )
    angular_velocity = (
        torch.zeros(batch, device=positions.device, dtype=positions.dtype)
        if corridor_angular_velocity is None
        else corridor_angular_velocity
    )
    width_velocity = (
        torch.zeros(batch, device=positions.device, dtype=positions.dtype)
        if corridor_width_velocity is None
        else corridor_width_velocity
    )
    if center_velocity.shape != corridor_center.shape:
        raise ValueError("corridor_center_velocity must match corridor_center")
    if angular_velocity.shape != (batch,) or width_velocity.shape != (batch,):
        raise ValueError("corridor angular and width velocities must have shape [batch]")
    relative_to_corridor = positions - corridor_center[:, None, :]
    longitudinal = (relative_to_corridor * direction[:, None, :]).sum(dim=-1)
    lateral = (relative_to_corridor * normal_axis[:, None, :]).sum(dim=-1)
    relative_velocity = velocities - center_velocity[:, None, :]
    longitudinal_velocity = (
        relative_velocity * direction[:, None, :]
    ).sum(dim=-1) + angular_velocity[:, None] * lateral
    lateral_velocity = (
        relative_velocity * normal_axis[:, None, :]
    ).sum(dim=-1) - angular_velocity[:, None] * longitudinal
    wall_active = longitudinal.abs() <= corridor_length / 2 + lookahead
    outside_distance = torch.relu(longitudinal.abs() - corridor_length / 2)
    outside_sign = torch.where(
        outside_distance > 0,
        longitudinal.sign(),
        torch.zeros_like(longitudinal),
    )
    base_half_clearance = (
        corridor_width[:, None] / 2 - agent_radius - wall_margin
    ).clamp_min(0.0).expand(-1, n_agents)
    half_clearance = base_half_clearance + slope * outside_distance
    clearance_velocity = (
        width_velocity[:, None] / 2
        + slope * outside_sign * longitudinal_velocity
    )

    normals: list[Tensor] = []
    bounds: list[Tensor] = []
    active_masks: list[Tensor] = []
    safe_pair_distance = 2 * agent_radius + pair_margin
    for left in range(n_agents):
        for right in range(left + 1, n_agents):
            relative_position = positions[:, left] - positions[:, right]
            relative_velocity = velocities[:, left] - velocities[:, right]
            h = relative_position.square().sum(dim=-1) - safe_pair_distance**2
            h_dot = 2 * (relative_position * relative_velocity).sum(dim=-1)
            h_ddot_drift = 2 * relative_velocity.square().sum(dim=-1)
            lower_bound = -h_ddot_drift - k1 * h_dot - k0 * h
            constraint_normal = torch.zeros_like(positions)
            constraint_normal[:, left] = (
                2 * relative_position * inverse_mass[:, left]
            )
            constraint_normal[:, right] = (
                -2 * relative_position * inverse_mass[:, right]
            )
            normals.append(constraint_normal)
            bounds.append(lower_bound)
            active_masks.append(
                torch.ones(batch, dtype=torch.bool, device=positions.device)
            )

    for agent_index in range(n_agents):
        upper_normal = torch.zeros_like(positions)
        upper_normal[:, agent_index] = (
            (
                slope
                * outside_sign[:, agent_index, None]
                * direction
                - normal_axis
            )
            * inverse_mass[:, agent_index]
        )
        upper_bound = (
            -k1
            * (
                clearance_velocity[:, agent_index]
                - lateral_velocity[:, agent_index]
            )
            - k0 * (half_clearance[:, agent_index] - lateral[:, agent_index])
        )
        normals.append(upper_normal)
        bounds.append(upper_bound)
        active_masks.append(wall_active[:, agent_index])

        lower_normal = torch.zeros_like(positions)
        lower_normal[:, agent_index] = (
            (
                slope
                * outside_sign[:, agent_index, None]
                * direction
                + normal_axis
            )
            * inverse_mass[:, agent_index]
        )
        lower_bound = (
            -k1
            * (
                clearance_velocity[:, agent_index]
                + lateral_velocity[:, agent_index]
            )
            - k0 * (half_clearance[:, agent_index] + lateral[:, agent_index])
        )
        normals.append(lower_normal)
        bounds.append(lower_bound)
        active_masks.append(wall_active[:, agent_index])

    return (
        torch.stack(normals, dim=1),
        torch.stack(bounds, dim=1),
        torch.stack(active_masks, dim=1),
    )


def _validate_inputs(
    positions: Tensor,
    velocities: Tensor,
    nominal_forces: Tensor,
    iterations: int,
    parameters: tuple[float, ...],
) -> None:
    if positions.ndim != 3 or positions.shape[-1] != 2:
        raise ValueError("positions must have shape [batch, agents, 2]")
    if velocities.shape != positions.shape or nominal_forces.shape != positions.shape:
        raise ValueError("velocities and nominal_forces must match positions")
    if iterations < 1 or min(parameters) < 0:
        raise ValueError("CBF parameters must be non-negative and iterations positive")


def project_cbf_forces(
    positions: Tensor,
    velocities: Tensor,
    nominal_forces: Tensor,
    corridor_center: Tensor,
    corridor_direction: Tensor,
    corridor_width: Tensor,
    corridor_length: float,
    agent_radius: float,
    *,
    masses: Tensor | None = None,
    pair_margin: float = 0.02,
    wall_margin: float = 0.015,
    lookahead: float = 0.30,
    funnel_slope: float | Tensor = 0.0,
    k0: float = 16.0,
    k1: float = 8.0,
    max_force: float = 1.0,
    iterations: int = 8,
    corridor_center_velocity: Tensor | None = None,
    corridor_angular_velocity: Tensor | None = None,
    corridor_width_velocity: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Apply a relative-degree-two CBF projection to joint robot forces.

    The filter uses exponential CBF inequalities for pairwise separation and
    each side of the corridor. Cyclic half-space projections provide a small,
    dependency-free approximate QP solver. Residual infeasibility is returned
    explicitly because bounded controls can make the constraint set empty.
    """
    _validate_inputs(
        positions,
        velocities,
        nominal_forces,
        iterations,
        (pair_margin, wall_margin, lookahead, k0, k1),
    )
    if torch.as_tensor(funnel_slope).amin().item() < 0:
        raise ValueError("funnel_slope must be non-negative")

    batch, n_agents, _ = positions.shape
    device, dtype = positions.device, positions.dtype
    if masses is None:
        masses = torch.ones(n_agents, device=device, dtype=dtype)
    masses = masses.to(device=device, dtype=dtype).reshape(1, n_agents, 1)
    controls = nominal_forces.clamp(-max_force, max_force).clone()
    normals, bounds, active = _build_cbf_constraints(
        positions,
        velocities,
        corridor_center,
        corridor_direction,
        corridor_width,
        corridor_length,
        agent_radius,
        masses,
        pair_margin,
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
        for constraint_index in range(normals.shape[1]):
            controls = _project_halfspace(
                controls,
                normals[:, constraint_index],
                bounds[:, constraint_index],
                active[:, constraint_index],
                max_force,
            )

    values = torch.einsum("bmnd,bnd->bm", normals, controls)
    residual = torch.where(active, torch.relu(bounds - values), 0.0)
    active_counts = active.to(dtype).sum(dim=-1)
    diagnostics = {
        "mean_intervention": torch.linalg.vector_norm(
            controls - nominal_forces, dim=-1
        ).mean(dim=-1),
        "max_residual": residual.amax(dim=-1),
        "mean_residual": residual.sum(dim=-1) / active_counts.clamp_min(1.0),
        "active_constraints": active_counts,
    }
    return controls, diagnostics


def project_qp_cbf_forces(
    positions: Tensor,
    velocities: Tensor,
    nominal_forces: Tensor,
    corridor_center: Tensor,
    corridor_direction: Tensor,
    corridor_width: Tensor,
    corridor_length: float,
    agent_radius: float,
    *,
    task_direction: Tensor | None = None,
    masses: Tensor | None = None,
    pair_margin: float = 0.02,
    wall_margin: float = 0.015,
    lookahead: float = 0.30,
    funnel_slope: float | Tensor = 0.0,
    k0: float = 16.0,
    k1: float = 8.0,
    max_force: float = 1.0,
    safety_slack_penalty: float = 400.0,
    liveness_slack_penalty: float = 20.0,
    liveness_tolerance: float = 0.05,
    step_scale: float = 0.95,
    iterations: int = 64,
    corridor_center_velocity: Tensor | None = None,
    corridor_angular_velocity: Tensor | None = None,
    corridor_width_velocity: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Solve a batched soft-constrained QP-CBF with a task-activity constraint.

    Eliminating non-negative quadratic slack variables yields a squared-hinge
    objective. Accelerated projected gradient solves that convex objective under
    box control limits without moving tensors off the rollout device.
    """
    _validate_inputs(
        positions,
        velocities,
        nominal_forces,
        iterations,
        (
            pair_margin,
            wall_margin,
            lookahead,
            k0,
            k1,
            safety_slack_penalty,
            liveness_slack_penalty,
            liveness_tolerance,
        ),
    )
    if torch.as_tensor(funnel_slope).amin().item() < 0:
        raise ValueError("funnel_slope must be non-negative")
    if not 0 < step_scale <= 1:
        raise ValueError("step_scale must lie in (0, 1]")

    batch, n_agents, _ = positions.shape
    device, dtype = positions.device, positions.dtype
    if masses is None:
        masses = torch.ones(n_agents, device=device, dtype=dtype)
    masses = masses.to(device=device, dtype=dtype).reshape(1, n_agents, 1)
    nominal = nominal_forces.clamp(-max_force, max_force)
    safety_normals, safety_bounds, safety_active = _build_cbf_constraints(
        positions,
        velocities,
        corridor_center,
        corridor_direction,
        corridor_width,
        corridor_length,
        agent_radius,
        masses,
        pair_margin,
        wall_margin,
        lookahead,
        funnel_slope,
        k0,
        k1,
        corridor_center_velocity,
        corridor_angular_velocity,
        corridor_width_velocity,
    )
    safety_count = safety_normals.shape[1]
    normals = safety_normals
    bounds = safety_bounds
    active = safety_active
    penalties = torch.full(
        (batch, safety_count), safety_slack_penalty, device=device, dtype=dtype
    )

    has_liveness = task_direction is not None
    if has_liveness:
        if task_direction.shape != (batch, 2):
            raise ValueError("task_direction must have shape [batch, 2]")
        direction_norm = torch.linalg.vector_norm(
            task_direction, dim=-1, keepdim=True
        )
        unit_task_direction = task_direction / direction_norm.clamp_min(1e-9)
        live_normal = (
            unit_task_direction[:, None, :].expand(-1, n_agents, -1) / n_agents
        )
        live_bound = (
            (live_normal * nominal).sum(dim=(-2, -1)) - liveness_tolerance
        )
        live_active = direction_norm[:, 0] > 1e-6
        normals = torch.cat([normals, live_normal[:, None]], dim=1)
        bounds = torch.cat([bounds, live_bound[:, None]], dim=1)
        active = torch.cat([active, live_active[:, None]], dim=1)
        penalties = torch.cat(
            [
                penalties,
                torch.full(
                    (batch, 1),
                    liveness_slack_penalty,
                    device=device,
                    dtype=dtype,
                ),
            ],
            dim=1,
        )

    normal_norm = torch.linalg.vector_norm(normals.flatten(-2), dim=-1).clamp_min(1e-6)
    solver_normals = normals / normal_norm[:, :, None, None]
    solver_bounds = bounds / normal_norm
    solver_penalties = penalties * active.to(dtype)
    inverse_penalties = torch.where(
        active,
        solver_penalties.clamp_min(1e-9).reciprocal(),
        torch.zeros_like(solver_penalties),
    )
    lipschitz = (
        solver_normals.square().sum(dim=(-2, -1)) * active.to(dtype)
    ).sum(dim=-1) + inverse_penalties.amax(dim=-1)
    step = (step_scale / lipschitz.clamp_min(1e-9)).reshape(batch, 1)

    dual = torch.zeros_like(solver_bounds)
    accelerated = dual.clone()
    momentum_state = torch.ones(batch, device=device, dtype=dtype)
    for _ in range(iterations):
        candidate_controls = (
            nominal
            + torch.einsum(
                "bm,bmnd->bnd",
                accelerated,
                solver_normals,
            )
        ).clamp(-max_force, max_force)
        candidate_slack = accelerated * inverse_penalties
        dual_gradient = (
            solver_bounds
            - torch.einsum(
                "bmnd,bnd->bm", solver_normals, candidate_controls
            )
            - candidate_slack
        ) * active.to(dtype)
        updated = torch.relu(accelerated + step * dual_gradient) * active.to(dtype)
        next_momentum = (
            1.0 + torch.sqrt(1.0 + 4.0 * momentum_state.square())
        ) / 2
        ratio = ((momentum_state - 1.0) / next_momentum).reshape(batch, 1)
        accelerated = updated + ratio * (updated - dual)
        dual = updated
        momentum_state = next_momentum

    controls = (
        nominal
        + torch.einsum(
            "bm,bmnd->bnd",
            dual,
            solver_normals,
        )
    ).clamp(-max_force, max_force)

    raw_values = torch.einsum("bmnd,bnd->bm", normals, controls)
    raw_residual = torch.relu(bounds - raw_values) * active.to(dtype)
    safety_residual = raw_residual[:, :safety_count]
    safety_active_count = safety_active.to(dtype).sum(dim=-1)
    liveness_residual = (
        raw_residual[:, -1]
        if has_liveness
        else torch.zeros(batch, device=device, dtype=dtype)
    )
    diagnostics = {
        "mean_intervention": torch.linalg.vector_norm(
            controls - nominal_forces, dim=-1
        ).mean(dim=-1),
        "max_residual": safety_residual.amax(dim=-1),
        "mean_residual": safety_residual.sum(dim=-1)
        / safety_active_count.clamp_min(1.0),
        "active_constraints": safety_active_count,
        "mean_safety_slack": safety_residual.sum(dim=-1)
        / safety_active_count.clamp_min(1.0),
        "liveness_residual": liveness_residual,
    }
    return controls, diagnostics
