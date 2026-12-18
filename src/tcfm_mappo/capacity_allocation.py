"""Dependency-free oracle allocation in the existing T/S/R/E mode space."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor


MODE_ORDER = ("T", "S", "R", "E")


def _selected_basis(projectors: dict[str, Tensor], released: Iterable[str], row: int) -> Tensor:
    released = tuple(released)
    unknown = set(released) - set(MODE_ORDER)
    if unknown:
        raise ValueError(f"unknown modes: {sorted(unknown)}")
    dim = projectors["T"].shape[-1]
    if not released:
        return projectors["T"].new_zeros(dim, 0)
    selected = sum(projectors[mode][row] for mode in released)
    eigenvalues, eigenvectors = torch.linalg.eigh(selected)
    return eigenvectors[:, eigenvalues > 0.5]


def _ray_limit(actor: Tensor, delta: Tensor, direction: Tensor, tolerance: float) -> Tensor:
    normal = torch.stack((-direction[1], direction[0]))
    axes = torch.stack((
        actor.new_tensor((1.0, 0.0)),
        actor.new_tensor((0.0, 1.0)),
        direction,
        normal,
    ))
    base = actor @ axes.T
    change = delta @ axes.T
    if (base.abs() > 1 + tolerance).any():
        raise ValueError("actor force is outside the shared actuator contract")
    positive, negative = change > tolerance, change < -tolerance
    upper = (1 - base) / change.clamp_min(tolerance)
    lower = (-1 - base) / change.clamp_max(-tolerance)
    infinity = torch.full_like(change, torch.inf)
    limits = torch.where(positive, upper, torch.where(negative, lower, infinity))
    return limits.amin().clamp(0, 1)


def capacity_weighted_modal_force(
    actor_force: Tensor,
    target_force: Tensor,
    positions: Tensor,
    direction: Tensor,
    released: Iterable[str],
    capacities: Tensor,
    *,
    tolerance: float = 2e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    """Match released modal output after diagonal gains with minimum command norm.

    This is the analytic oracle-gate relaxation of the final bounded LP/QP. It
    computes the unconstrained minimum-norm command correction and then finds
    the largest actuator-feasible point on that ray.
    """
    from scripts.counterfactual_mode_release import mode_projectors

    if actor_force.ndim != 3 or actor_force.shape[-1] != 2:
        raise ValueError("forces must have shape [batch, agents, 2]")
    if target_force.shape != actor_force.shape or positions.shape != actor_force.shape:
        raise ValueError("actor, target, and positions must have matching shapes")
    batch, agents, _ = actor_force.shape
    if capacities.shape != (batch, agents):
        raise ValueError("capacities must have shape [batch, agents]")
    if direction.shape != (batch, 2):
        raise ValueError("direction must have shape [batch, 2]")
    if not torch.isfinite(capacities).all() or (capacities <= 0).any():
        raise ValueError("capacities must be finite and positive")

    released = tuple(released)
    projectors = mode_projectors(positions)
    result = actor_force.clone()
    fractions = torch.ones(batch, dtype=actor_force.dtype, device=actor_force.device)
    residuals = torch.zeros_like(fractions)
    if not released:
        return result, fractions, residuals

    for row in range(batch):
        basis = _selected_basis(projectors, released, row)
        if basis.shape[1] == 0:
            continue
        actor = actor_force[row].reshape(-1)
        target = target_force[row].reshape(-1)
        gain = capacities[row].repeat_interleave(2)
        weighted_basis = gain[:, None] * basis
        current_output = basis.T @ (gain * actor)
        desired_output = basis.T @ target
        required = desired_output - current_output
        gram = weighted_basis.T @ weighted_basis
        command_delta = weighted_basis @ torch.linalg.solve(
            gram + torch.eye(
                gram.shape[0], dtype=gram.dtype, device=gram.device
            ) * 1e-8,
            required,
        )
        command_delta_2d = command_delta.reshape(agents, 2)
        fraction = _ray_limit(
            actor_force[row], command_delta_2d, direction[row], tolerance
        )
        command = actor + fraction * command_delta
        result[row] = command.reshape(agents, 2)
        achieved = basis.T @ (gain * command)
        expected = current_output + fraction * required
        residuals[row] = torch.linalg.vector_norm(achieved - expected)
        fractions[row] = fraction
    if residuals.max() > 10 * tolerance:
        raise AssertionError("capacity allocation violates modal equality")
    return result, fractions, residuals


def capacity_splice_by_code(
    actor_force: Tensor,
    target_force: Tensor,
    positions: Tensor,
    direction: Tensor,
    codes: Tensor,
    capacities: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply a separately selected capacity-weighted modal mask per batch row."""
    from scripts.counterfactual_mode_release import enumerate_masks

    batch = actor_force.shape[0]
    if codes.shape != (batch,):
        raise ValueError("codes must have one entry per batch row")
    if ((codes < 0) | (codes > 15)).any():
        raise ValueError("mask codes must be in [0, 15]")
    result = actor_force.clone()
    fractions = torch.ones(batch, dtype=actor_force.dtype, device=actor_force.device)
    masks = enumerate_masks()
    for code in codes.unique(sorted=True).tolist():
        rows = codes == code
        allocated, rho, _ = capacity_weighted_modal_force(
            actor_force[rows],
            target_force[rows],
            positions[rows],
            direction[rows],
            masks[code],
            capacities[rows],
        )
        result[rows], fractions[rows] = allocated, rho
    return result, fractions
