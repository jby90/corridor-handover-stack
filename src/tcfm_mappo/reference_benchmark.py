"""Controller-free formation-reference benchmark utilities.

This module isolates a reference governor from low-level tracking.  It is used
to compare width-aware formation rules under identical task templates and
capacity observations without giving any method another method's controller.
"""

from __future__ import annotations

import itertools

import torch
from torch import Tensor

from .formation import deform_grid_slots, deform_row_count


METHODS = (
    "fixed",
    "hard",
    "smooth",
    "point_cfrg",
    "deform_ref",
    "tc_cfrg",
    "cc_mdfp",
)


def base_templates(n_agents: int = 5, dtype: torch.dtype = torch.float64) -> dict[str, Tensor]:
    """Return the same centered task templates used by the VMAS scenario."""
    if n_agents < 3:
        raise ValueError("n_agents must be at least three")
    indices = torch.arange(n_agents, dtype=dtype)
    lateral_rank = indices - (n_agents - 1) / 2
    templates = {
        "wedge": torch.stack(
            [-0.16 * lateral_rank.abs(), 0.22 * lateral_rank], dim=-1
        ),
        "abreast": torch.stack(
            [torch.zeros_like(indices), 0.18 * lateral_rank], dim=-1
        ),
        "column": torch.stack(
            [0.20 * lateral_rank, torch.zeros_like(indices)], dim=-1
        ),
    }
    return {
        name: slots - slots.mean(dim=0, keepdim=True)
        for name, slots in templates.items()
    }


def lateral_footprint(slots: Tensor, agent_radius: float) -> Tensor:
    """Return total lateral width, including the two boundary robot radii."""
    lateral = slots[..., 1]
    return lateral.amax(dim=-1) - lateral.amin(dim=-1) + 2 * agent_radius


def projection_alpha(
    task_slots: Tensor,
    required_width: Tensor,
    agent_radius: float,
) -> Tensor:
    """Return the minimum task-to-column interpolation that fits a width."""
    task_span = task_slots[:, 1].amax() - task_slots[:, 1].amin()
    available_center_span = (required_width - 2 * agent_radius).clamp_min(0.0)
    if float(task_span) <= 1e-12:
        return torch.zeros_like(required_width)
    return (1.0 - available_center_span / task_span).clamp(0.0, 1.0)


def govern_reference(
    method: str,
    task_slots: Tensor,
    observed_width: Tensor,
    *,
    noise_std: float,
    confidence_z: float,
    agent_radius: float,
    clearance: float,
    deform_interval: float,
    projection_library: dict[str, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Generate local reference slots and a task-to-column deformation code."""
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    if observed_width.ndim != 1 or task_slots.ndim != 2:
        raise ValueError("expected observed_width [batch] and task_slots [agents, 2]")

    batch = observed_width.shape[0]
    task = task_slots.unsqueeze(0).expand(batch, -1, -1)
    templates = base_templates(task_slots.shape[0], dtype=task_slots.dtype)
    column = templates["column"].to(task_slots.device)
    column_batch = column.unsqueeze(0).expand(batch, -1, -1)
    nominal_footprint = lateral_footprint(task_slots, agent_radius)

    if method == "fixed":
        return task.clone(), torch.zeros_like(observed_width)
    if method == "smooth":
        return column_batch.clone(), torch.ones_like(observed_width)
    if method == "hard":
        switch = nominal_footprint + clearance > observed_width
        slots = torch.where(switch[:, None, None], column_batch, task)
        return slots, switch.to(observed_width.dtype)
    if method == "deform_ref":
        row_count = deform_row_count(
            observed_width,
            formation_interval=deform_interval,
            agent_radius=agent_radius,
            clearance=clearance,
            n_agents=task_slots.shape[0],
        )
        slots = deform_grid_slots(
            row_count,
            n_agents=task_slots.shape[0],
            formation_interval=deform_interval,
        ).to(device=task_slots.device, dtype=task_slots.dtype)
        code = (task_slots.shape[0] - row_count).to(observed_width.dtype) / (
            task_slots.shape[0] - 1
        )
        return slots, code

    if method == "cc_mdfp":
        if projection_library is None:
            raise ValueError("cc_mdfp requires a projection library")
        capacity = observed_width - confidence_z * noise_std
        required_width = (capacity - clearance).clamp_min(2 * agent_radius)
        slots = lookup_safe_projection(projection_library, required_width)
        nominal = float(nominal_footprint)
        code = (1.0 - required_width / nominal).clamp(0.0, 1.0)
        return slots, code

    capacity = observed_width
    if method == "tc_cfrg":
        capacity = capacity - confidence_z * noise_std
    required_width = (capacity - clearance).clamp_min(2 * agent_radius)
    alpha = projection_alpha(task_slots, required_width, agent_radius)
    slots = (1.0 - alpha[:, None, None]) * task + alpha[:, None, None] * column_batch
    return slots, alpha


def all_permutations(n_agents: int, device: torch.device | None = None) -> Tensor:
    """Return all slot permutations for exact small-team matching."""
    return torch.tensor(
        list(itertools.permutations(range(n_agents))),
        dtype=torch.long,
        device=device,
    )


def optimal_assignment_distance(
    reference_slots: Tensor,
    task_slots: Tensor,
    permutations: Tensor | None = None,
    chunk_size: int = 512,
) -> Tensor:
    """Mean Euclidean task distortion under exact one-to-one slot matching.

    Exhaustive matching is practical for the five-robot benchmark and avoids
    entropic regularization or assignment-order artifacts in the metric.
    """
    if reference_slots.ndim == 2:
        reference_slots = reference_slots.unsqueeze(0)
    if reference_slots.ndim != 3 or task_slots.ndim != 2:
        raise ValueError("expected reference [batch, agents, 2] and task [agents, 2]")
    if reference_slots.shape[1:] != task_slots.shape:
        raise ValueError("reference and task slot shapes do not match")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    permutations = (
        all_permutations(task_slots.shape[0], reference_slots.device)
        if permutations is None
        else permutations.to(reference_slots.device)
    )
    values = []
    for chunk in reference_slots.split(chunk_size):
        permuted = chunk[:, permutations, :]
        distance = torch.linalg.vector_norm(
            permuted - task_slots[None, None, :, :], dim=-1
        ).mean(dim=-1)
        values.append(distance.amin(dim=-1))
    return torch.cat(values)


def optimal_assignment_distance_dp(
    reference_slots: Tensor,
    task_slots: Tensor,
) -> Tensor:
    """Exact assignment distance using O(n 2^n) bitmask dynamic programming."""
    if reference_slots.ndim == 2:
        reference_slots = reference_slots.unsqueeze(0)
    if reference_slots.ndim != 3 or task_slots.ndim != 2:
        raise ValueError("expected reference [batch, agents, 2] and task [agents, 2]")
    if reference_slots.shape[1:] != task_slots.shape:
        raise ValueError("reference and task slot shapes do not match")
    n_agents = task_slots.shape[0]
    costs = torch.cdist(reference_slots, task_slots.unsqueeze(0)).squeeze(1)
    infinity = torch.full(
        (reference_slots.shape[0],), torch.inf,
        device=reference_slots.device, dtype=reference_slots.dtype,
    )
    values = [infinity.clone() for _ in range(1 << n_agents)]
    values[0] = torch.zeros_like(infinity)
    for mask in range(1 << n_agents):
        reference_index = mask.bit_count()
        if reference_index >= n_agents:
            continue
        current = values[mask]
        for task_index in range(n_agents):
            bit = 1 << task_index
            if mask & bit:
                continue
            next_mask = mask | bit
            candidate = current + costs[:, reference_index, task_index]
            values[next_mask] = torch.minimum(values[next_mask], candidate)
    return values[-1] / n_agents


def task_normalization(task_slots: Tensor) -> Tensor:
    """Return mean task-slot radius used for dimensionless distortion."""
    return torch.linalg.vector_norm(task_slots, dim=-1).mean().clamp_min(1e-12)


def minimum_pairwise_distance(slots: Tensor) -> Tensor:
    """Return the nearest distinct-slot distance for each reference."""
    if slots.ndim == 2:
        slots = slots.unsqueeze(0)
    if slots.ndim != 3 or slots.shape[-1] != 2:
        raise ValueError("slots must have shape [batch, agents, 2]")
    distance = torch.cdist(slots, slots)
    diagonal = torch.eye(
        slots.shape[1], dtype=torch.bool, device=slots.device
    ).unsqueeze(0)
    return distance.masked_fill(diagonal, torch.inf).amin(dim=(-2, -1))


def load_projection_library(path: str | "Path", task_name: str) -> dict[str, Tensor]:
    """Load one task's conservative CC-MDFP width-to-reference table."""
    import json
    from pathlib import Path

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    task = payload["tasks"][task_name]
    return {
        "widths": torch.tensor(task["widths"], dtype=torch.float64),
        "slots": torch.tensor(task["slots"], dtype=torch.float64),
    }


def lookup_safe_projection(
    library: dict[str, Tensor], required_width: Tensor
) -> Tensor:
    """Conservatively select the widest pre-solved reference not over capacity."""
    widths = library["widths"].to(required_width.device, required_width.dtype)
    slots = library["slots"].to(required_width.device, required_width.dtype)
    if widths.ndim != 1 or slots.ndim != 3 or slots.shape[0] != widths.shape[0]:
        raise ValueError("invalid projection library shapes")
    if not torch.all(widths[1:] > widths[:-1]):
        raise ValueError("projection-library widths must increase strictly")
    index = torch.searchsorted(widths, required_width, right=True) - 1
    index = index.clamp(0, widths.shape[0] - 1)
    return slots[index]
