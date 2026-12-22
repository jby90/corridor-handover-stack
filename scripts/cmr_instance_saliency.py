"""Per-episode saliency cascade with four vectorized CMR rollouts."""

from __future__ import annotations

from collections.abc import Callable
import math

import torch

from scripts import cmr_commitment_search as commitment
from scripts.cmr_progressive_search import mask_code
from scripts.component_recovery_control import decode
from scripts.counterfactual_mode_release import (
    MODE_ORDER,
    RolloutRecord,
    encode_preserving_actor,
    enumerate_masks,
    mode_projectors,
    released_dof,
    splice_by_code,
)
from scripts.diagnose_physical_terminal import policy_action
from scripts.run_cmr_attribution_probe import mask_code_string


def per_episode_modal_saliency(
    actor_force: torch.Tensor,
    fallback_force: torch.Tensor,
    positions: torch.Tensor,
) -> torch.Tensor:
    """Return RMS fallback discrepancy per scalar mode and episode."""
    projectors = mode_projectors(positions)
    delta = (fallback_force - actor_force).reshape(actor_force.shape[0], -1)
    ranks = projectors["ranks"]
    values = []
    for index, mode in enumerate(MODE_ORDER):
        component = torch.einsum("bij,bj->bi", projectors[mode], delta)
        score = torch.sqrt(
            component.square().sum(-1) / ranks[:, index].clamp_min(1)
        )
        score = torch.where(
            ranks[:, index] > 0,
            score,
            torch.full_like(score, -math.inf),
        )
        values.append(score)
    return torch.stack(values, dim=-1)


def per_episode_mode_orders(scores: torch.Tensor) -> tuple[tuple[str, ...], ...]:
    """Rank modes independently with the semantic order as deterministic tie-break."""
    if scores.ndim != 2 or scores.shape[1] != len(MODE_ORDER):
        raise ValueError("scores must have shape [batch, 4]")
    orders = []
    for row in scores.detach().cpu().tolist():
        orders.append(tuple(sorted(
            MODE_ORDER,
            key=lambda mode: (-row[MODE_ORDER.index(mode)], MODE_ORDER.index(mode)),
        )))
    return tuple(orders)


def per_episode_cascade_codes(
    orders: tuple[tuple[str, ...], ...],
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Return [batch, 4] prefix codes ending in the full mask."""
    rows = []
    for order in orders:
        if len(order) != len(MODE_ORDER) or set(order) != set(MODE_ORDER):
            raise ValueError("each order must be a permutation of T/S/R/E")
        rows.append([
            mask_code(order[:length]) for length in range(1, len(MODE_ORDER))
        ] + [(1 << len(MODE_ORDER)) - 1])
    return torch.tensor(rows, dtype=torch.long, device=device)


def branch_rollout_by_code(
    policy,
    env,
    codes: torch.Tensor,
    eligible: torch.Tensor,
    start_stage: torch.Tensor,
    fixed_target: torch.Tensor,
    steps: int,
    fallback_action: Callable,
) -> dict[str, torch.Tensor]:
    """Roll one independently coded mask per environment row."""
    scenario = env.scenario
    observations = [scenario.observation(agent) for agent in env.agents]
    batch = scenario.world.batch_dim
    if codes.shape != (batch,) or eligible.shape != (batch,):
        raise ValueError("codes and eligible must have one value per batch row")
    contact_count = torch.zeros(batch, dtype=torch.long)
    formation_valid = torch.ones(batch, dtype=torch.bool)
    max_formation_error = torch.zeros(batch)
    actor_deviation = torch.zeros(batch)
    for _ in range(steps):
        actor_action = policy_action(policy, observations, scenario)
        fallback = fallback_action(scenario)
        positions = torch.stack([agent.state.pos for agent in env.agents], 1)
        actor_world = decode(actor_action, scenario.corridor_direction)
        fallback_world = decode(fallback, scenario.corridor_direction)
        active_codes = torch.where(eligible, codes, torch.zeros_like(codes))
        proposal, _ = splice_by_code(
            actor_world,
            fallback_world,
            positions,
            scenario.corridor_direction,
            active_codes,
        )
        candidate = encode_preserving_actor(
            proposal, scenario.corridor_direction, actor_action
        )
        requested = decode(candidate, scenario.corridor_direction)
        action = torch.where(eligible[:, None, None], candidate, actor_action)
        actor_deviation += (
            (requested - actor_world).square().sum((1, 2)) * eligible
        )
        observations, _, _, _ = env.step(list(action.unbind(1)))
        contact_count += ((scenario.collision_count > 0) & eligible).long()
        valid = scenario.current_formation_error <= scenario.formation_tolerance
        formation_valid &= valid | ~eligible
        max_formation_error = torch.maximum(
            max_formation_error, scenario.current_formation_error * eligible
        )
    center = torch.stack([agent.state.pos for agent in env.agents], 1).mean(1)
    return {
        "contact_count": contact_count,
        "formation_valid": formation_valid,
        "max_formation_error": max_formation_error,
        "actor_deviation": actor_deviation,
        "final_fixed_distance": torch.linalg.vector_norm(
            fixed_target - center, dim=-1
        ),
        "stage_advanced": scenario.stage > start_stage,
        "final_stage": scenario.stage.clone(),
    }


def instance_saliency_query_release(
    policy,
    env,
    query: torch.Tensor,
    step: int,
    fallback_action: Callable,
    lookahead: int = commitment.COMMITMENT_HORIZON,
    margin: float = commitment.FULL_PROGRESS_MARGIN_M,
):
    """Select per-episode saliency prefixes using four vectorized branches."""
    if not query.any():
        return torch.zeros_like(query, dtype=torch.long), []
    scenario = env.scenario
    batch = scenario.world.batch_dim
    positions = torch.stack([agent.state.pos for agent in env.agents], 1)
    observations = [scenario.observation(agent) for agent in env.agents]
    actor_action = policy_action(policy, observations, scenario)
    fallback = fallback_action(scenario)
    actor_world = decode(actor_action, scenario.corridor_direction)
    fallback_world = decode(fallback, scenario.corridor_direction)
    scores = per_episode_modal_saliency(actor_world, fallback_world, positions)
    orders = per_episode_mode_orders(scores)
    candidate_codes = per_episode_cascade_codes(orders, device=query.device)

    start_stage = scenario.stage.clone()
    target = scenario.waypoint_positions[
        torch.arange(batch), start_stage
    ].clone()
    start_distance = torch.linalg.vector_norm(target - positions.mean(1), dim=-1)
    nondegenerate = mode_projectors(positions)["nondegenerate"]
    masks = enumerate_masks()
    records: list[dict[int, RolloutRecord]] = [{} for _ in range(batch)]
    for rank in reversed(range(candidate_codes.shape[1])):
        rank_codes = candidate_codes[:, rank]
        result = branch_rollout_by_code(
            policy,
            commitment.fork_env(env),
            rank_codes,
            query,
            start_stage,
            target,
            lookahead,
            fallback_action,
        )
        progress = start_distance - result["final_fixed_distance"]
        safe = query & (result["contact_count"] == 0) & result["formation_valid"]
        for episode in query.nonzero().flatten().tolist():
            code = int(rank_codes[episode])
            mask = masks[code]
            records[episode][code] = RolloutRecord(
                mask=mask,
                released_dof=released_dof(
                    mask, scenario.n_agents, bool(nondegenerate[episode])
                ),
                recoverable=bool(safe[episode]),
                stage_advanced=bool(result["stage_advanced"][episode]),
                progress_m=float(progress[episode]),
                actor_deviation=float(result["actor_deviation"][episode]),
                contact_count=int(result["contact_count"][episode]),
                max_formation_error=float(result["max_formation_error"][episode]),
            )

    selected_codes = torch.zeros_like(query, dtype=torch.long)
    events = []
    for episode in query.nonzero().flatten().tolist():
        full = records[episode][15]
        admissible = [
            (code, record) for code, record in records[episode].items()
            if code != 15 and commitment.performance_preserving(record, full, margin)
        ]
        if admissible:
            code, choice = min(admissible, key=lambda item: (
                item[1].released_dof,
                -int(item[1].stage_advanced),
                -item[1].progress_m,
                item[1].actor_deviation,
                item[0],
            ))
        else:
            code, choice = 15, full
        selected_codes[episode] = code
        row_scores = {
            mode: float(scores[episode, index])
            for index, mode in enumerate(MODE_ORDER)
        }
        row_candidates = candidate_codes[episode].tolist()
        events.append({
            "step": int(step),
            "episode": episode,
            "selected_code": code,
            "selected_mask": mask_code_string(masks[code]),
            "released_dof": choice.released_dof,
            "recoverable": choice.recoverable,
            "fallback": code == 15,
            "reason": (
                "instance_saliency_full_reference"
                if code == 15 else "instance_saliency_candidate_selected"
            ),
            "stage_advanced": choice.stage_advanced,
            "progress_m": choice.progress_m,
            "actor_deviation": choice.actor_deviation,
            "contact_count": choice.contact_count,
            "max_formation_error": choice.max_formation_error,
            "full_stage_advanced": full.stage_advanced,
            "full_progress_m": full.progress_m,
            "full_actor_deviation": full.actor_deviation,
            "progress_margin_m": margin,
            "lookahead_steps": lookahead,
            "masks_evaluated": len(row_candidates),
            "total_masks": len(masks),
            "branch_calls_at_query": len(row_candidates),
            "candidate_codes": row_candidates,
            "candidate_masks": [mask_code_string(masks[value]) for value in row_candidates],
            "saliency_scope": "per_episode",
            "saliency_order": list(orders[episode]),
            "saliency_scores": row_scores,
        })
    return selected_codes, events

