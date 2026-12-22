"""Commitment-consistent, full-performance-preserving CMR search."""

from __future__ import annotations

from collections.abc import Iterable

import torch

from scripts.cmr_progressive_search import mask_code
from scripts.counterfactual_mode_release import (
    MODE_ORDER, RolloutRecord, enumerate_masks, mode_projectors, released_dof,
)
from scripts.diagnose_physical_terminal import fork_env
from scripts.run_cmr_attribution_probe import branch_rollout, mask_code_string

COMMITMENT_HORIZON = 10
FULL_PROGRESS_MARGIN_M = .005


def performance_preserving(record: RolloutRecord, full: RolloutRecord,
                           margin: float = FULL_PROGRESS_MARGIN_M) -> bool:
    if not record.recoverable:
        return False
    if full.stage_advanced:
        return record.stage_advanced
    return record.progress_m >= full.progress_m - margin


def select_commitment_consistent(records: Iterable[RolloutRecord], full_code: int = 15,
                                 margin: float = FULL_PROGRESS_MARGIN_M) -> RolloutRecord:
    records = list(records)
    full = records[full_code]
    admissible = [record for record in records if performance_preserving(record, full, margin)]
    if not admissible:
        return full
    return min(admissible, key=lambda record: (
        record.released_dof, -int(record.stage_advanced), -record.progress_m,
        record.actor_deviation, mask_code(record.mask)))


def commitment_query_release(policy, env, query, step, lookahead=COMMITMENT_HORIZON,
                             margin=FULL_PROGRESS_MARGIN_M):
    """Select the least-DOF mask that preserves full-mask commitment-horizon progress."""
    s = env.scenario
    positions = torch.stack([agent.state.pos for agent in env.agents], 1)
    start_stage = s.stage.clone()
    target = s.waypoint_positions[torch.arange(s.world.batch_dim), start_stage].clone()
    start_distance = torch.linalg.vector_norm(target - positions.mean(1), dim=-1)
    nondegenerate = mode_projectors(positions)["nondegenerate"]
    masks = enumerate_masks()
    batch = s.world.batch_dim
    dofs = torch.as_tensor([
        [released_dof(mask, s.n_agents, bool(nondegenerate[episode])) for episode in range(batch)]
        for mask in masks
    ], dtype=torch.long)

    def rollout(index: int, eligible: torch.Tensor) -> dict:
        result = branch_rollout(policy, fork_env(env), masks[index], eligible,
                                start_stage, target, lookahead)
        result["progress"] = start_distance - result["final_fixed_distance"]
        result["safe"] = eligible & (result["contact_count"] == 0) & result["formation_valid"]
        return result

    full_result = rollout(15, query)
    records: list[dict[int, RolloutRecord]] = [dict() for _ in range(batch)]
    for episode in query.nonzero().flatten().tolist():
        records[episode][15] = RolloutRecord(
            masks[15], int(dofs[15, episode]), bool(full_result["safe"][episode]),
            bool(full_result["stage_advanced"][episode]), float(full_result["progress"][episode]),
            float(full_result["actor_deviation"][episode]), int(full_result["contact_count"][episode]),
            float(full_result["max_formation_error"][episode]))

    unresolved = query.clone()
    codes = torch.zeros(batch, dtype=torch.long)
    selected: list[RolloutRecord | None] = [None] * batch
    evaluated = torch.zeros(batch, dtype=torch.long)
    evaluated[query] = 1
    branch_calls = 1
    query_episodes = query.nonzero().flatten().tolist()
    strata = sorted({int(dofs[index, episode]) for index in range(15)
                     for episode in query_episodes})
    for dof in strata:
        if not unresolved.any():
            break
        for index in range(15):
            eligible = unresolved & (dofs[index] == dof)
            if not eligible.any():
                continue
            result = rollout(index, eligible)
            branch_calls += 1
            for episode in eligible.nonzero().flatten().tolist():
                full = records[episode][15]
                safe = bool(result["safe"][episode])
                stage_advanced = bool(result["stage_advanced"][episode])
                progress = float(result["progress"][episode])
                admissible = safe and (stage_advanced if full.stage_advanced
                                       else progress >= full.progress_m - margin)
                records[episode][index] = RolloutRecord(
                    masks[index], int(dofs[index, episode]), admissible, stage_advanced,
                    progress, float(result["actor_deviation"][episode]),
                    int(result["contact_count"][episode]),
                    float(result["max_formation_error"][episode]))
                evaluated[episode] += 1
        for episode in (unresolved & query).nonzero().flatten().tolist():
            candidates = [record for code, record in records[episode].items()
                          if code != 15 and record.recoverable and record.released_dof == dof]
            if candidates:
                choice = min(candidates, key=lambda record: (
                    -int(record.stage_advanced), -record.progress_m,
                    record.actor_deviation, mask_code(record.mask)))
                selected[episode] = choice
                codes[episode] = mask_code(choice.mask)
                unresolved[episode] = False

    for episode in (unresolved & query).nonzero().flatten().tolist():
        selected[episode] = records[episode][15]
        codes[episode] = 15

    events = []
    for episode in query_episodes:
        choice, full = selected[episode], records[episode][15]
        if choice is None:
            raise AssertionError("query did not produce a control choice")
        code = int(codes[episode])
        events.append(dict(
            step=int(step), episode=episode, selected_code=code,
            selected_mask=mask_code_string(masks[code]), released_dof=choice.released_dof,
            recoverable=choice.recoverable, fallback=code == 15,
            reason="full_performance_reference" if code == 15 else "commitment_consistent_mask_selected",
            stage_advanced=choice.stage_advanced, progress_m=choice.progress_m,
            actor_deviation=choice.actor_deviation, contact_count=choice.contact_count,
            max_formation_error=choice.max_formation_error,
            full_stage_advanced=full.stage_advanced, full_progress_m=full.progress_m,
            full_actor_deviation=full.actor_deviation,
            progress_margin_m=margin, lookahead_steps=lookahead,
            masks_evaluated=int(evaluated[episode]), total_masks=len(masks),
            branch_calls_at_query=branch_calls,
        ))
    return codes, events
