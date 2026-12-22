"""Exact DOF-stratified branch-and-bound search for CMR masks."""

from __future__ import annotations

from collections.abc import Iterable

import torch

from scripts.counterfactual_mode_release import (
    MODE_ORDER, RolloutRecord, enumerate_masks, mode_projectors, released_dof,
    select_release,
)
from scripts.diagnose_physical_terminal import fork_env
from scripts.run_cmr_attribution_probe import branch_rollout, mask_code_string


def progressive_select(records: Iterable[RolloutRecord]) -> tuple[RolloutRecord | None, int]:
    """Return the exhaustive CMR choice while counting records that must be evaluated."""
    records = list(records)
    evaluated = 0
    for dof in sorted({record.released_dof for record in records}):
        group = [record for record in records if record.released_dof == dof]
        evaluated += len(group)
        selected, _ = select_release(group)
        if selected is not None:
            return selected, evaluated
    return None, evaluated


def mask_code(mask: Iterable[str]) -> int:
    selected = set(mask)
    return sum(1 << index for index, mode in enumerate(MODE_ORDER) if mode in selected)


def progressive_query_release(policy, env, query, step, lookahead=50):
    """Query CMR masks by increasing released DOF and stop after first feasible stratum."""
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
    records: list[dict[int, RolloutRecord]] = [dict() for _ in range(batch)]
    unresolved = query.clone()
    codes = torch.zeros(batch, dtype=torch.long)
    selected_records: list[RolloutRecord | None] = [None] * batch
    evaluated_counts = torch.zeros(batch, dtype=torch.long)
    branch_calls = 0

    query_episodes = query.nonzero().flatten().tolist()
    strata = sorted({int(dofs[index, episode]) for index in range(len(masks))
                     for episode in query_episodes})
    for dof in strata:
        if not unresolved.any():
            break
        for index, mask in enumerate(masks):
            eligible = unresolved & (dofs[index] == dof)
            if not eligible.any():
                continue
            result = branch_rollout(policy, fork_env(env), mask, eligible, start_stage, target, lookahead)
            result["progress"] = start_distance - result["final_fixed_distance"]
            result["recoverable"] = eligible & (result["contact_count"] == 0) & result["formation_valid"] & (
                result["stage_advanced"] | (result["progress"] >= .05))
            branch_calls += 1
            for episode in eligible.nonzero().flatten().tolist():
                records[episode][index] = RolloutRecord(
                    mask, int(dofs[index, episode]), bool(result["recoverable"][episode]),
                    bool(result["stage_advanced"][episode]), float(result["progress"][episode]),
                    float(result["actor_deviation"][episode]), int(result["contact_count"][episode]),
                    float(result["max_formation_error"][episode]))
                evaluated_counts[episode] += 1
        for episode in (unresolved & query).nonzero().flatten().tolist():
            group = [record for record in records[episode].values() if record.released_dof == dof]
            selected, _ = select_release(group)
            if selected is not None:
                selected_records[episode] = selected
                codes[episode] = mask_code(selected.mask)
                unresolved[episode] = False

    for episode in (unresolved & query).nonzero().flatten().tolist():
        codes[episode] = 15
        selected_records[episode] = records[episode][15]

    events = []
    for episode in query_episodes:
        selected = selected_records[episode]
        fallback = unresolved[episode].item()
        if selected is None:
            raise AssertionError("queried episode has no selected or fallback record")
        code = int(codes[episode])
        events.append(dict(
            step=int(step), episode=episode, selected_code=code,
            selected_mask=mask_code_string(masks[code]), released_dof=selected.released_dof,
            recoverable=selected.recoverable, fallback=fallback,
            reason="no_counterfactual_mask_recoverable" if fallback else "progressive_exact_mask_selected",
            stage_advanced=selected.stage_advanced, progress_m=selected.progress_m,
            actor_deviation=selected.actor_deviation, contact_count=selected.contact_count,
            max_formation_error=selected.max_formation_error,
            masks_evaluated=int(evaluated_counts[episode]), total_masks=len(masks),
            branch_calls_at_query=branch_calls,
        ))
    return codes, events
