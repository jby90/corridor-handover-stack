"""Formation morphing and differentiable robot-to-slot assignment utilities."""

from __future__ import annotations

import torch
from torch import Tensor


def deform_row_count(
    observed_width: Tensor,
    formation_interval: float,
    agent_radius: float,
    clearance: float,
    n_agents: int,
) -> Tensor:
    """Port DEFORM's width-indexed discrete row-count selector.

    DEFORM uses ``floor(width / formation_interval) + 1``. VMAS passage
    widths include the robot footprint, so the selector is applied to the
    available centerline span after removing diameter and clearance.
    """
    if formation_interval <= 0:
        raise ValueError("formation_interval must be positive")
    if agent_radius <= 0 or clearance < 0:
        raise ValueError("agent_radius must be positive and clearance non-negative")
    if n_agents < 1:
        raise ValueError("n_agents must be positive")
    available_span = (
        observed_width - 2 * agent_radius - clearance
    ).clamp_min(0.0)
    return (
        torch.floor(available_span / formation_interval).long() + 1
    ).clamp(1, n_agents)


def deform_grid_slots(
    row_count: Tensor,
    n_agents: int,
    formation_interval: float,
) -> Tensor:
    """Generate DEFORM-equivalent compact row formations.

    The released C++ generator fills complete rows and centers the final
    partial row. Translation and robot ordering are removed because VMAS uses
    centroid references and a separate one-to-one slot assignment.
    """
    if row_count.ndim != 1:
        raise ValueError("row_count must be a batched vector")
    if n_agents < 1 or formation_interval <= 0:
        raise ValueError("invalid formation dimensions")
    if torch.any((row_count < 1) | (row_count > n_agents)):
        raise ValueError("row_count must lie in [1, n_agents]")

    result = torch.zeros(
        row_count.shape[0],
        n_agents,
        2,
        device=row_count.device,
        dtype=torch.get_default_dtype(),
    )
    for count in row_count.unique(sorted=True).tolist():
        full_rows, remainder = divmod(n_agents, count)
        rows = []
        for row_index in range(full_rows):
            lateral = (
                torch.arange(count, device=row_count.device, dtype=result.dtype)
                - (count - 1) / 2
            ) * formation_interval
            longitudinal = torch.full_like(
                lateral, row_index * formation_interval
            )
            rows.append(torch.stack([longitudinal, lateral], dim=-1))
        if remainder:
            lateral = (
                torch.arange(remainder, device=row_count.device, dtype=result.dtype)
                - (remainder - 1) / 2
            ) * formation_interval
            longitudinal = torch.full_like(
                lateral, full_rows * formation_interval
            )
            rows.append(torch.stack([longitudinal, lateral], dim=-1))
        slots = torch.cat(rows, dim=0)
        slots = slots - slots.mean(dim=0, keepdim=True)
        result[row_count == count] = slots
    return result


def lower_confidence_capacity(
    observed_width: Tensor,
    noise_std: float,
    confidence_z: float,
    minimum_width: float,
) -> Tensor:
    """Return a conservative one-sided Gaussian capacity estimate.

    If ``observed_width = true_width + Normal(0, noise_std**2)``, the returned
    lower bound does not exceed the true width with probability
    ``Phi(confidence_z)``. Clamping only handles physically impossible noisy
    measurements and is inactive for the experimental width ranges.
    """
    if noise_std < 0:
        raise ValueError("noise_std must be non-negative")
    if confidence_z < 0:
        raise ValueError("confidence_z must be non-negative")
    return (observed_width - confidence_z * noise_std).clamp_min(minimum_width)


def minimal_column_projection(
    templates: Tensor,
    nominal_weights: Tensor,
    scale: Tensor,
    required_width: Tensor,
    agent_radius: float,
    column_index: int = 2,
) -> tuple[Tensor, Tensor, Tensor]:
    """Minimally blend a nominal formation toward a feasible column.

    Since the column template has zero lateral extent, the footprint contracts
    linearly along this one-dimensional task-to-column deformation ray. The
    minimum feasible blend therefore has a closed-form solution.
    """
    if templates.ndim != 4 or templates.shape[-1] != 2:
        raise ValueError("templates must be [batch, templates, agents, 2]")
    batch, n_templates, _, _ = templates.shape
    if nominal_weights.shape != (batch, n_templates):
        raise ValueError("nominal_weights must match the template batch")
    if scale.shape != (batch,) or required_width.shape != (batch,):
        raise ValueError("scale and required_width must be batched vectors")
    if not 0 <= column_index < n_templates:
        raise ValueError("invalid column index")

    column = torch.zeros_like(nominal_weights)
    column[:, column_index] = 1.0

    nominal_slots = (
        torch.einsum("bk,bknd->bnd", nominal_weights, templates)
        * scale[:, None, None]
    )
    lateral = nominal_slots[..., 1]
    lateral_span = lateral.amax(dim=-1) - lateral.amin(dim=-1)
    available_span = (required_width - 2 * agent_radius).clamp_min(0.0)
    alpha = torch.where(
        lateral_span > 1e-8,
        (1.0 - available_span / lateral_span.clamp_min(1e-8)).clamp(0.0, 1.0),
        torch.zeros_like(lateral_span),
    )
    projected = (1.0 - alpha.unsqueeze(-1)) * nominal_weights + alpha.unsqueeze(
        -1
    ) * column
    projected_footprint = 2 * agent_radius + (1.0 - alpha) * lateral_span
    violation = torch.relu(projected_footprint - required_width)
    return projected, alpha, violation


def sinkhorn_from_cost(
    cost: Tensor,
    temperature: float = 0.08,
    iterations: int = 20,
) -> Tensor:
    """Return an entropic transport plan for a batched square cost matrix."""
    if cost.ndim != 3 or cost.shape[-2] != cost.shape[-1]:
        raise ValueError("cost must be a batched square matrix")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if iterations <= 0:
        raise ValueError("iterations must be positive")

    log_assignment = -cost / temperature
    for _ in range(iterations):
        log_assignment = log_assignment - torch.logsumexp(
            log_assignment, dim=-1, keepdim=True
        )
        log_assignment = log_assignment - torch.logsumexp(
            log_assignment, dim=-2, keepdim=True
        )
    return log_assignment.exp()


def sinkhorn_assignment(
    robot_offsets: Tensor,
    slot_offsets: Tensor,
    temperature: float = 0.08,
    iterations: int = 20,
) -> Tensor:
    """Return a soft doubly stochastic robot-to-slot assignment matrix.

    Args:
        robot_offsets: Tensor shaped ``[batch, robots, 2]``.
        slot_offsets: Tensor shaped ``[batch, slots, 2]``.
        temperature: Entropic optimal-transport temperature.
        iterations: Number of alternating log-normalization iterations.
    """
    if robot_offsets.shape != slot_offsets.shape:
        raise ValueError("robot_offsets and slot_offsets must have equal shapes")
    if robot_offsets.ndim != 3 or robot_offsets.shape[-1] != 2:
        raise ValueError("expected tensors shaped [batch, entities, 2]")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    cost = torch.cdist(robot_offsets, slot_offsets, p=2).square()
    return sinkhorn_from_cost(cost, temperature=temperature, iterations=iterations)


def temporal_risk_cost(
    robot_offsets: Tensor,
    slot_offsets: Tensor,
    previous_slot_indices: Tensor,
    switch_weight: float = 0.15,
    crossing_weight: float = 1.0,
    safety_distance: float = 0.16,
    interpolation_steps: int = 5,
) -> Tensor:
    """Build a distance, assignment-inertia, and crossing-risk transport cost.

    Crossing risk compares each candidate robot-to-slot segment against the
    other robots' paths to their previous slots at synchronized interpolation
    points. This keeps the cost assignment-compatible while discouraging
    swaps that make robots pass through one another during formation changes.
    """
    if robot_offsets.shape != slot_offsets.shape:
        raise ValueError("robot_offsets and slot_offsets must have equal shapes")
    if robot_offsets.ndim != 3 or robot_offsets.shape[-1] != 2:
        raise ValueError("expected tensors shaped [batch, entities, 2]")
    batch, n_robots, _ = robot_offsets.shape
    if previous_slot_indices.shape != (batch, n_robots):
        raise ValueError("previous_slot_indices must have shape [batch, entities]")
    if interpolation_steps < 2:
        raise ValueError("interpolation_steps must be at least two")
    if switch_weight < 0 or crossing_weight < 0 or safety_distance <= 0:
        raise ValueError("risk weights must be non-negative and safety_distance positive")

    distance_cost = torch.cdist(robot_offsets, slot_offsets, p=2).square()
    slot_ids = torch.arange(n_robots, device=robot_offsets.device)
    switch_cost = (
        slot_ids.view(1, 1, -1) != previous_slot_indices.unsqueeze(-1)
    ).to(robot_offsets.dtype)

    gather_index = previous_slot_indices.unsqueeze(-1).expand(-1, -1, 2)
    previous_targets = torch.gather(slot_offsets, dim=1, index=gather_index)
    time = torch.linspace(
        0.0,
        1.0,
        interpolation_steps,
        device=robot_offsets.device,
        dtype=robot_offsets.dtype,
    )
    candidate_paths = robot_offsets[:, :, None, None, :] + time.view(
        1, 1, 1, -1, 1
    ) * (slot_offsets[:, None, :, None, :] - robot_offsets[:, :, None, None, :])
    previous_paths = robot_offsets[:, :, None, :] + time.view(1, 1, -1, 1) * (
        previous_targets[:, :, None, :] - robot_offsets[:, :, None, :]
    )

    synchronized_distance = torch.linalg.vector_norm(
        candidate_paths[:, :, :, None, :, :]
        - previous_paths[:, None, None, :, :, :],
        dim=-1,
    )
    minimum_distance = synchronized_distance.min(dim=-1).values
    self_mask = torch.eye(
        n_robots, dtype=torch.bool, device=robot_offsets.device
    ).view(1, n_robots, 1, n_robots)
    crossing_penalty = torch.relu(
        1.0 - minimum_distance / safety_distance
    ).square()
    crossing_penalty = crossing_penalty.masked_fill(self_mask, 0.0).sum(dim=-1)

    return (
        distance_cost
        + switch_weight * switch_cost
        + crossing_weight * crossing_penalty
    )


def temporal_risk_assignment(
    robot_offsets: Tensor,
    slot_offsets: Tensor,
    previous_slot_indices: Tensor,
    temperature: float = 0.08,
    iterations: int = 20,
    switch_weight: float = 0.15,
    crossing_weight: float = 1.0,
    safety_distance: float = 0.16,
) -> Tensor:
    """Return a soft assignment using the temporal risk-aware transport cost."""
    cost = temporal_risk_cost(
        robot_offsets,
        slot_offsets,
        previous_slot_indices,
        switch_weight=switch_weight,
        crossing_weight=crossing_weight,
        safety_distance=safety_distance,
    )
    return sinkhorn_from_cost(
        cost,
        temperature=temperature,
        iterations=iterations,
    )


def path_crossing_count(
    robot_offsets: Tensor,
    assigned_slot_offsets: Tensor,
    safety_distance: float = 0.16,
    interpolation_steps: int = 9,
) -> Tensor:
    """Count robot pairs whose synchronized straight-line paths get too close."""
    if robot_offsets.shape != assigned_slot_offsets.shape:
        raise ValueError("robot and assigned slot offsets must have equal shapes")
    if robot_offsets.ndim != 3 or robot_offsets.shape[-1] != 2:
        raise ValueError("expected tensors shaped [batch, entities, 2]")
    if interpolation_steps < 2 or safety_distance <= 0:
        raise ValueError("invalid crossing-count configuration")

    time = torch.linspace(
        0.0,
        1.0,
        interpolation_steps,
        device=robot_offsets.device,
        dtype=robot_offsets.dtype,
    )
    paths = robot_offsets[:, :, None, :] + time.view(1, 1, -1, 1) * (
        assigned_slot_offsets[:, :, None, :] - robot_offsets[:, :, None, :]
    )
    distances = torch.linalg.vector_norm(
        paths[:, :, None, :, :] - paths[:, None, :, :, :], dim=-1
    ).min(dim=-1).values
    close = distances < safety_distance
    return torch.triu(close, diagonal=1).sum(dim=(-2, -1)).to(robot_offsets.dtype)


def assignment_objective(
    robot_offsets: Tensor,
    slot_offsets: Tensor,
    slot_indices: Tensor,
    previous_slot_indices: Tensor,
    switch_weight: float = 0.05,
    crossing_weight: float = 2.0,
    safety_distance: float = 0.16,
    interpolation_steps: int = 7,
) -> Tensor:
    """Evaluate a complete discrete assignment including pairwise path risk."""
    if robot_offsets.shape != slot_offsets.shape:
        raise ValueError("robot_offsets and slot_offsets must have equal shapes")
    batch, n_robots, _ = robot_offsets.shape
    if slot_indices.shape != (batch, n_robots):
        raise ValueError("slot_indices must have shape [batch, entities]")
    gather_index = slot_indices.unsqueeze(-1).expand(-1, -1, 2)
    targets = torch.gather(slot_offsets, dim=1, index=gather_index)
    travel = (robot_offsets - targets).square().sum(dim=(-2, -1))
    switches = (slot_indices != previous_slot_indices).to(robot_offsets.dtype).sum(dim=-1)

    time = torch.linspace(
        0.0,
        1.0,
        interpolation_steps,
        device=robot_offsets.device,
        dtype=robot_offsets.dtype,
    )
    paths = robot_offsets[:, :, None, :] + time.view(1, 1, -1, 1) * (
        targets[:, :, None, :] - robot_offsets[:, :, None, :]
    )
    distances = torch.linalg.vector_norm(
        paths[:, :, None, :, :] - paths[:, None, :, :, :], dim=-1
    ).min(dim=-1).values
    pairwise_risk = torch.relu(1.0 - distances / safety_distance).square()
    crossing_risk = torch.triu(pairwise_risk, diagonal=1).sum(dim=(-2, -1))
    return travel + switch_weight * switches + crossing_weight * crossing_risk


def refine_assignment_by_pair_swaps(
    robot_offsets: Tensor,
    slot_offsets: Tensor,
    hard_assignment: Tensor,
    previous_slot_indices: Tensor,
    switch_weight: float = 0.05,
    crossing_weight: float = 2.0,
    safety_distance: float = 0.16,
    sweeps: int = 1,
) -> Tensor:
    """Refine an OT assignment with deterministic crossing-aware pair swaps."""
    if hard_assignment.ndim != 3:
        raise ValueError("hard_assignment must be [batch, robots, slots]")
    batch, n_robots, n_slots = hard_assignment.shape
    if n_robots != n_slots or robot_offsets.shape[:2] != (batch, n_robots):
        raise ValueError("assignment dimensions do not match robot offsets")
    if sweeps < 1:
        raise ValueError("sweeps must be positive")

    indices = hard_assignment.argmax(dim=-1)
    objective = assignment_objective(
        robot_offsets,
        slot_offsets,
        indices,
        previous_slot_indices,
        switch_weight=switch_weight,
        crossing_weight=crossing_weight,
        safety_distance=safety_distance,
    )
    for _ in range(sweeps):
        for left in range(n_robots):
            for right in range(left + 1, n_robots):
                candidate = indices.clone()
                candidate[:, left] = indices[:, right]
                candidate[:, right] = indices[:, left]
                candidate_objective = assignment_objective(
                    robot_offsets,
                    slot_offsets,
                    candidate,
                    previous_slot_indices,
                    switch_weight=switch_weight,
                    crossing_weight=crossing_weight,
                    safety_distance=safety_distance,
                )
                improve = candidate_objective + 1e-8 < objective
                indices = torch.where(improve.unsqueeze(-1), candidate, indices)
                objective = torch.where(improve, candidate_objective, objective)

    return torch.nn.functional.one_hot(indices, num_classes=n_slots).to(
        hard_assignment.dtype
    )


def assigned_slots(assignment: Tensor, slots: Tensor) -> Tensor:
    """Map every robot to the expectation of its assigned formation slot."""
    return assignment @ slots


def harden_assignment(soft_assignment: Tensor, straight_through: bool = True) -> Tensor:
    """Convert a soft assignment to a collision-free one-to-one assignment.

    A batched maximum-confidence greedy matching is used. With
    ``straight_through=True``, the forward pass is discrete while gradients
    follow the Sinkhorn matrix.
    """
    if soft_assignment.ndim != 3:
        raise ValueError("expected assignment shaped [batch, robots, slots]")
    batch, n_robots, n_slots = soft_assignment.shape
    if n_robots != n_slots:
        raise ValueError("hard assignment requires equal robots and slots")

    hard = torch.zeros_like(soft_assignment)
    available_rows = torch.ones(
        batch, n_robots, dtype=torch.bool, device=soft_assignment.device
    )
    available_cols = torch.ones(
        batch, n_slots, dtype=torch.bool, device=soft_assignment.device
    )
    batch_ids = torch.arange(batch, device=soft_assignment.device)

    for _ in range(n_robots):
        valid = available_rows.unsqueeze(-1) & available_cols.unsqueeze(-2)
        flat_index = soft_assignment.masked_fill(~valid, -torch.inf).flatten(1).argmax(1)
        row = torch.div(flat_index, n_slots, rounding_mode="floor")
        col = flat_index.remainder(n_slots)
        hard[batch_ids, row, col] = 1.0
        available_rows[batch_ids, row] = False
        available_cols[batch_ids, col] = False

    if straight_through:
        return hard + soft_assignment - soft_assignment.detach()
    return hard
