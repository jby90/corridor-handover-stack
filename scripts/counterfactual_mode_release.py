"""Geometry-aware force-mode release for counterfactual recovery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import torch


MODE_ORDER = ("T", "S", "R", "E")
DEGENERACY_EPS = 1e-8


def _batched(value: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if value.ndim == 2:
        return value.unsqueeze(0), True
    if value.ndim != 3:
        raise ValueError("expected [agents, 2] or [batch, agents, 2]")
    return value, False


def mode_projectors(positions: torch.Tensor, eps: float = DEGENERACY_EPS) -> dict[str, torch.Tensor]:
    """Return orthogonal T/S/R/E projectors in flattened world-force space.

    Translation is always two-dimensional. Scale and rotation are each
    one-dimensional when the centered formation is non-degenerate. At a
    collapsed formation they are omitted and E contains the full relative
    subspace.
    """
    positions, squeezed = _batched(positions)
    if positions.shape[-1] != 2 or positions.shape[-2] < 2:
        raise ValueError("CMR requires at least two planar agents")
    batch, agents, _ = positions.shape
    dim = 2 * agents
    eye2 = torch.eye(2, dtype=positions.dtype, device=positions.device)
    agent_mean = torch.full((agents, agents), 1.0 / agents,
                            dtype=positions.dtype, device=positions.device)
    translation = torch.kron(agent_mean, eye2).expand(batch, dim, dim).clone()
    centered = positions - positions.mean(-2, keepdim=True)
    q = centered.reshape(batch, dim)
    jq = torch.stack((-centered[..., 1], centered[..., 0]), -1).reshape(batch, dim)
    norm2 = q.square().sum(-1)
    nondegenerate = norm2 >= eps
    denominator = norm2.clamp_min(eps)
    scale = q[:, :, None] * q[:, None, :] / denominator[:, None, None]
    rotation = jq[:, :, None] * jq[:, None, :] / denominator[:, None, None]
    scale = torch.where(nondegenerate[:, None, None], scale, torch.zeros_like(scale))
    rotation = torch.where(nondegenerate[:, None, None], rotation, torch.zeros_like(rotation))
    identity = torch.eye(dim, dtype=positions.dtype, device=positions.device).expand(batch, dim, dim)
    residual = identity - translation - scale - rotation
    output = dict(T=translation, S=scale, R=rotation, E=residual,
                  nondegenerate=nondegenerate,
                  ranks=torch.stack((torch.full_like(norm2, 2), nondegenerate.to(norm2.dtype),
                                     nondegenerate.to(norm2.dtype),
                                     torch.full_like(norm2, dim - 2) - 2 * nondegenerate.to(norm2.dtype)), -1))
    if squeezed:
        return {key: value.squeeze(0) for key, value in output.items()}
    return output


def modal_components(force: torch.Tensor, projectors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Project a planar joint force into the four semantic modes."""
    force, squeezed = _batched(force)
    flat = force.reshape(force.shape[0], -1)
    components = {}
    for mode in MODE_ORDER:
        projector = projectors[mode]
        if projector.ndim == 2:
            projector = projector.unsqueeze(0)
        component = torch.einsum("bij,bj->bi", projector, flat).reshape_as(force)
        components[mode] = component.squeeze(0) if squeezed else component
    return components


def splice_modal_force(actor_force: torch.Tensor, pd_force: torch.Tensor,
                       positions: torch.Tensor, released: Iterable[str]) -> torch.Tensor:
    """Replace only selected actor modes with the matching PD force modes."""
    actor, actor_squeezed = _batched(actor_force)
    pd, pd_squeezed = _batched(pd_force)
    pos, pos_squeezed = _batched(positions)
    if actor.shape != pd.shape or actor.shape != pos.shape:
        raise ValueError("actor force, PD force, and positions must have the same shape")
    if not (actor_squeezed == pd_squeezed == pos_squeezed):
        raise ValueError("inputs must agree on whether a batch dimension is present")
    released = tuple(released)
    unknown = set(released) - set(MODE_ORDER)
    if unknown:
        raise ValueError(f"unknown modes: {sorted(unknown)}")
    projectors = mode_projectors(pos)
    delta = (pd - actor).reshape(actor.shape[0], -1)
    correction = torch.zeros_like(delta)
    for mode in released:
        correction += torch.einsum("bij,bj->bi", projectors[mode], delta)
    result = actor + correction.reshape_as(actor)
    return result.squeeze(0) if actor_squeezed else result


def bounded_splice_modal_force(actor_force: torch.Tensor, pd_force: torch.Tensor,
                               positions: torch.Tensor, direction: torch.Tensor,
                               released: Iterable[str], tolerance: float = 2e-6
                               ) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale a modal correction so the unchanged action codec cannot clip it.

    Both world x/y and corridor longitudinal/lateral components are constrained
    to [-1, 1]. One scale per environment keeps the correction entirely inside
    the released modal subspace.
    """
    actor, squeezed = _batched(actor_force)
    proposed, proposed_squeezed = _batched(splice_modal_force(
        actor_force, pd_force, positions, released))
    if squeezed != proposed_squeezed:
        raise AssertionError("internal batch mismatch")
    if direction.ndim == 1:
        direction = direction.unsqueeze(0)
    if direction.ndim != 2 or direction.shape != (actor.shape[0], 2):
        raise ValueError("direction must have shape [2] or [batch, 2]")
    normal = torch.stack((-direction[:, 1], direction[:, 0]), -1)
    world_axes = torch.eye(2, dtype=actor.dtype, device=actor.device).expand(actor.shape[0], -1, -1)
    axes = torch.cat((world_axes, direction[:, None], normal[:, None]), 1)
    correction = proposed - actor
    base = torch.einsum("bnd,bkd->bnk", actor, axes)
    delta = torch.einsum("bnd,bkd->bnk", correction, axes)
    if (base.abs() > 1 + tolerance).any():
        raise ValueError("actor force is outside the shared actuator contract")
    positive, negative = delta > tolerance, delta < -tolerance
    upper = (1 - base) / delta.clamp_min(tolerance)
    lower = (-1 - base) / delta.clamp_max(-tolerance)
    infinity = torch.full_like(delta, torch.inf)
    limits = torch.where(positive, upper, torch.where(negative, lower, infinity))
    alpha = limits.amin((1, 2)).clamp(0, 1)
    bounded = actor + alpha[:, None, None] * correction
    if (torch.einsum("bnd,bkd->bnk", bounded, axes).abs() > 1 + 3 * tolerance).any():
        raise AssertionError("bounded modal correction violates actuator constraints")
    return (bounded.squeeze(0), alpha.squeeze(0)) if squeezed else (bounded, alpha)


def enumerate_masks() -> list[tuple[str, ...]]:
    """Enumerate the complete mask lattice in deterministic bit-code order."""
    return [tuple(mode for index, mode in enumerate(MODE_ORDER) if code & (1 << index))
            for code in range(1 << len(MODE_ORDER))]


def mask_code(mask: Iterable[str]) -> int:
    selected = set(mask)
    return sum((1 << index) for index, mode in enumerate(MODE_ORDER) if mode in selected)


def released_dof(mask: Iterable[str], agents: int, nondegenerate: bool = True) -> int:
    ranks = {"T": 2, "S": int(nondegenerate), "R": int(nondegenerate),
             "E": 2 * agents - 4 if nondegenerate else 2 * agents - 2}
    return sum(ranks[mode] for mode in set(mask))


@dataclass(frozen=True)
class RolloutRecord:
    mask: tuple[str, ...]
    released_dof: int
    recoverable: bool
    stage_advanced: bool
    progress_m: float
    actor_deviation: float
    contact_count: int = 0
    max_formation_error: float = 0.0
    failure_reason: str = ""


class LivenessMonitor:
    """Causal same-stage rolling-progress monitor without a latched action."""

    def __init__(self, batch: int, device: torch.device | str = "cpu",
                 window: int = 50, minimum_progress: float = .02):
        if batch < 1 or window < 1 or minimum_progress < 0:
            raise ValueError("invalid liveness monitor configuration")
        self.window = window
        self.minimum_progress = minimum_progress
        self.history = torch.zeros(window, batch, device=device)
        self.cursor = 0
        self.previous_stage = torch.full((batch,), -1, dtype=torch.long, device=device)
        self.stage_age = torch.zeros(batch, dtype=torch.long, device=device)

    def observe(self, mission_step: torch.Tensor, stage: torch.Tensor,
                distance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        changed = (mission_step == 0) | (stage != self.previous_stage)
        self.stage_age = torch.where(changed, 0, self.stage_age + 1)
        progress = self.history[self.cursor] - distance
        stalled = (self.stage_age >= self.window) & (progress < self.minimum_progress)
        self.history[self.cursor] = distance
        self.cursor = (self.cursor + 1) % self.window
        self.previous_stage = stage.clone()
        return stalled, progress


def splice_by_code(actor_force: torch.Tensor, pd_force: torch.Tensor,
                   positions: torch.Tensor, direction: torch.Tensor,
                   codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply one deterministic modal mask code per batch row."""
    actor, squeezed = _batched(actor_force)
    pd, pd_squeezed = _batched(pd_force)
    pos, pos_squeezed = _batched(positions)
    if squeezed or pd_squeezed or pos_squeezed:
        raise ValueError("splice_by_code requires explicit batch dimensions")
    if codes.shape != (actor.shape[0],):
        raise ValueError("codes must have one entry per batch row")
    if ((codes < 0) | (codes >= (1 << len(MODE_ORDER)))).any():
        raise ValueError("mask codes must be in [0, 15]")
    result, scales = actor.clone(), torch.ones(actor.shape[0], dtype=actor.dtype, device=actor.device)
    masks = enumerate_masks()
    for code in codes.unique(sorted=True).tolist():
        rows = codes == code
        candidate, alpha = bounded_splice_modal_force(
            actor[rows], pd[rows], pos[rows], direction[rows], masks[code])
        result[rows], scales[rows] = candidate, alpha
    return result, scales


def encode_preserving_actor(force: torch.Tensor, direction: torch.Tensor,
                            actor_action: torch.Tensor) -> torch.Tensor:
    """Encode world force while retaining every non-force actor decision bit-exactly."""
    if direction.ndim == 1:
        direction = direction.unsqueeze(0)
    normal = torch.stack((-direction[:, 1], direction[:, 0]), -1)
    canonical = torch.stack(((force * direction[:, None]).sum(-1),
                             (force * normal[:, None]).sum(-1)), -1).clamp(-1, 1)
    result = actor_action.clone()
    result[..., :2] = canonical
    return result


def select_release(records: Iterable[RolloutRecord]) -> tuple[RolloutRecord | None, str]:
    """Select a recoverable release using the preregistered lexicographic rule."""
    records = list(records)
    feasible = [record for record in records if record.recoverable]
    if not feasible:
        return None, "no_counterfactual_mask_recoverable"
    selected = min(feasible, key=lambda record: (
        record.released_dof,
        -int(record.stage_advanced),
        -record.progress_m,
        record.actor_deviation,
        mask_code(record.mask),
    ))
    return selected, "counterfactual_mask_selected"
