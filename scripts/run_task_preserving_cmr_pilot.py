"""Prospective CC-CMR pilot on the frozen task-preserving dynamic mission."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type
import vmas


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import cmr_commitment_search as commitment
from scripts.component_recovery_control import decode
from scripts.counterfactual_mode_release import (
    LivenessMonitor, MODE_ORDER, bounded_splice_modal_force,
    encode_preserving_actor, enumerate_masks, mode_projectors, splice_by_code,
)
from scripts.diagnose_physical_terminal import policy_action
from scripts.evaluate_online_terminal import RECOVERY
from scripts.evaluate_physical_learning_safety import SAFETY, SCENE_FIELDS
from scripts.freeze_task_preserving_v1 import verify as verify_frozen_baseline
from scripts.run_dynamic_corridor_benchmark import DYNAMIC_CONFIG
from scripts.run_erc_task_adapter import initial_contacts
from scripts.run_physical_learning_probe import digest, write_json
from scripts.run_stronger_controls import load_actor
from scripts.run_task_preserving_benchmark import read, reference_pd_action
from tcfm_mappo.recovery import RecoveryControl
from tcfm_mappo.task_preserving_dynamic import TaskPreservingDynamicScenario


MODES = ("policy", "latched_full", "temporal_full", "commitment_cmr")
HORIZON = 600
COMMITMENT = 10
FULL_PROGRESS_MARGIN_M = 0.005
RECOVERY_CONFIG = RECOVERY


def mask_label(code: int) -> str:
    return "".join(mode if code & (1 << index) else "-" for index, mode in enumerate(MODE_ORDER))


def task_branch_rollout(policy, env, mask, eligible, start_stage, fixed_target, steps):
    """Roll one force-mode counterfactual through the dynamic task contract."""
    scenario = env.scenario
    obs = [scenario.observation(agent) for agent in env.agents]
    batch = scenario.world.batch_dim
    contact_count = torch.zeros(batch, dtype=torch.long)
    formation_valid = torch.ones(batch, dtype=torch.bool)
    max_formation_error = torch.zeros(batch)
    actor_deviation = torch.zeros(batch)
    modal_leakage = torch.zeros(batch)
    minimum_actuator_scale = torch.ones(batch)
    for _ in range(steps):
        actor_action = policy_action(policy, obs, scenario)
        fallback_action = reference_pd_action(scenario, RECOVERY_CONFIG)
        positions = torch.stack([agent.state.pos for agent in env.agents], 1)
        actor_world = decode(actor_action, scenario.corridor_direction)
        fallback_world = decode(fallback_action, scenario.corridor_direction)
        proposal, actuator_scale = bounded_splice_modal_force(
            actor_world, fallback_world, positions, scenario.corridor_direction, mask
        )
        minimum_actuator_scale = torch.minimum(
            minimum_actuator_scale,
            torch.where(eligible, actuator_scale, torch.ones_like(actuator_scale)),
        )
        candidate = encode_preserving_actor(
            proposal, scenario.corridor_direction, actor_action
        )
        requested = decode(candidate, scenario.corridor_direction)
        action = torch.where(eligible[:, None, None], candidate, actor_action)
        actor_deviation += (
            (requested - actor_world).square().sum((1, 2)) * eligible
        )
        if mask:
            projectors = mode_projectors(positions)
            delta = (requested - actor_world).reshape(batch, -1)
            leakage = torch.zeros(batch)
            for mode in MODE_ORDER:
                if mode not in mask:
                    leakage += torch.linalg.vector_norm(
                        torch.einsum("bij,bj->bi", projectors[mode], delta), dim=-1
                    )
            modal_leakage = torch.maximum(modal_leakage, leakage * eligible)
        obs, _, _, _ = env.step(list(action.unbind(1)))
        contact_count += ((scenario.collision_count > 0) & eligible).long()
        gate = scenario.current_formation_error <= scenario.formation_tolerance
        formation_valid &= gate | ~eligible
        max_formation_error = torch.maximum(
            max_formation_error, scenario.current_formation_error * eligible
        )
    center = torch.stack([agent.state.pos for agent in env.agents], 1).mean(1)
    final_fixed_distance = torch.linalg.vector_norm(fixed_target - center, dim=-1)
    return {
        "contact_count": contact_count,
        "formation_valid": formation_valid,
        "max_formation_error": max_formation_error,
        "actor_deviation": actor_deviation,
        "modal_leakage": modal_leakage,
        "final_fixed_distance": final_fixed_distance,
        "minimum_actuator_scale": minimum_actuator_scale,
        "stage_advanced": scenario.stage > start_stage,
        "final_stage": scenario.stage.clone(),
    }


def temporal_full_query(policy, env, query, step, **_):
    del policy
    codes = torch.zeros_like(query, dtype=torch.long)
    codes[query] = 15
    events = [{
        "step": int(step),
        "episode": episode,
        "selected_code": 15,
        "selected_mask": "TSRE",
        "released_dof": 2 * env.scenario.n_agents,
        "fallback": False,
        "reason": "temporally_matched_full_mask_control",
        "masks_evaluated": 1,
    } for episode in query.nonzero().flatten().tolist()]
    return codes, events


def evaluate(mode, policy, task_config, recovery_config, seed, episodes, horizon, output):
    global RECOVERY_CONFIG
    RECOVERY_CONFIG = recovery_config
    torch.manual_seed(seed)
    np.random.seed(seed)
    scenario = TaskPreservingDynamicScenario("continuous")
    config = dict(task_config)
    config.pop("max_steps", None)
    config.pop("reference_method", None)
    config.update(SAFETY)
    config.update(
        DYNAMIC_CONFIG,
        episode_mode="mission",
        geometry_split="train",
        task_sequence_split="passage",
        safety_filter_mode="cbf",
        tracking_gain=0.0,
    )
    env = vmas.make_env(
        scenario, num_envs=episodes, device="cpu", seed=seed,
        continuous_actions=True, max_steps=horizon, **config,
    )
    obs = env.reset()
    initial = {key: getattr(scenario, key).numpy().copy() for key in SCENE_FIELDS}
    initial.update(
        initial_contacts=initial_contacts(scenario).numpy().copy(),
        dynamic_start_width=scenario.dynamic_start_width.numpy().copy(),
        dynamic_min_width=scenario.dynamic_min_width.numpy().copy(),
        dynamic_close_start=scenario.dynamic_close_start.numpy().copy(),
        initial_positions=torch.stack(
            [agent.state.pos.clone() for agent in env.agents], dim=1
        ).numpy(),
    )
    for name in (
        "base_corridor_center", "base_corridor_direction",
        "challenge_shift", "challenge_angle",
    ):
        if hasattr(scenario, name):
            initial[name] = getattr(scenario, name).numpy().copy()
    liveness = LivenessMonitor(episodes)
    latched = RecoveryControl(recovery_config, episodes, "cpu")
    remaining = torch.zeros(episodes, dtype=torch.long)
    selected_code = torch.zeros(episodes, dtype=torch.long)
    recovering = torch.zeros(episodes, dtype=torch.bool)
    healthy_count = torch.zeros(episodes, dtype=torch.long)
    completed = torch.zeros(episodes, dtype=torch.bool)
    events = []
    query_seconds = 0.0
    positions_trace = [torch.stack(
        [agent.state.pos.clone() for agent in env.agents], dim=1
    )]
    keys = (
        "actor_action", "fallback_action", "action", "requested_force",
        "applied_force", "stage", "stage_before", "reached", "complete",
        "contact", "distance", "exact_error", "reference_error",
        "selected_code", "remaining", "query", "stalled", "rolling_progress",
        "actuator_scale", "actor_deviation_squared",
        "relative_actor_deviation_squared", "safety_intervention",
        "safety_residual", "projection_alpha", "corridor_width",
    )
    if hasattr(scenario, "challenge_pose_phase"):
        keys += (
            "corridor_center_trace", "corridor_direction_trace",
            "challenge_pose_phase",
        )
    records = {key: [] for key in keys}
    started = time.perf_counter()
    original_branch = commitment.branch_rollout
    commitment.branch_rollout = task_branch_rollout
    try:
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
            for step in range(horizon):
                positions = torch.stack([agent.state.pos for agent in env.agents], 1)
                center = positions.mean(1)
                target = scenario.waypoint_positions[
                    torch.arange(episodes), scenario.stage
                ]
                distance = torch.linalg.vector_norm(target - center, dim=-1)
                stalled, progress = liveness.observe(
                    scenario.step_count, scenario.stage, distance
                )
                actor = policy_action(policy, obs, scenario)
                fallback = reference_pd_action(scenario, recovery_config)
                query = torch.zeros(episodes, dtype=torch.bool)
                actuator_scale = torch.ones(episodes)
                if mode == "latched_full":
                    active, _ = latched.decide(
                        scenario.step_count, scenario.stage, distance
                    )
                    action = torch.where(active[:, None, None], fallback, actor)
                    selected_code = torch.where(
                        active, torch.full_like(selected_code, 15),
                        torch.zeros_like(selected_code),
                    )
                elif mode in ("temporal_full", "commitment_cmr"):
                    healthy_count = torch.where(
                        recovering & ~stalled, healthy_count + 1,
                        torch.where(
                            recovering, torch.zeros_like(healthy_count), healthy_count
                        ),
                    )
                    finished = recovering & (healthy_count >= COMMITMENT)
                    recovering[finished] = False
                    selected_code[finished] = 0
                    query = ~completed & (remaining == 0) & (
                        (~recovering & stalled) | recovering
                    )
                    if query.any():
                        query_started = time.perf_counter()
                        if mode == "temporal_full":
                            codes, new_events = temporal_full_query(
                                policy, env, query, step
                            )
                        else:
                            codes, new_events = commitment.commitment_query_release(
                                policy, env, query, step,
                                lookahead=COMMITMENT,
                                margin=FULL_PROGRESS_MARGIN_M,
                            )
                        query_seconds += time.perf_counter() - query_started
                        selected_code[query] = codes[query]
                        remaining[query] = COMMITMENT
                        recovering[query] = True
                        healthy_count[query] = 0
                        events.extend(new_events)
                    actor_world = decode(actor, scenario.corridor_direction)
                    fallback_world = decode(fallback, scenario.corridor_direction)
                    world, actuator_scale = splice_by_code(
                        actor_world, fallback_world, positions,
                        scenario.corridor_direction,
                        torch.where(
                            recovering, selected_code,
                            torch.zeros_like(selected_code),
                        ),
                    )
                    encoded = encode_preserving_actor(
                        world, scenario.corridor_direction, actor
                    )
                    action = torch.where(
                        recovering[:, None, None], encoded, actor
                    )
                else:
                    action = actor
                    selected_code.zero_()

                actor_world = decode(actor, scenario.corridor_direction)
                requested_world = decode(action, scenario.corridor_direction)
                delta = requested_world - actor_world
                relative_delta = delta - delta.mean(1, keepdim=True)
                before = {
                    "selected_code": selected_code.clone(),
                    "remaining": remaining.clone(),
                    "query": query.clone(),
                    "stalled": stalled.clone(),
                    "rolling_progress": progress.clone(),
                    "actuator_scale": actuator_scale.clone(),
                    "actor_deviation_squared": delta.square().sum((1, 2)),
                    "relative_actor_deviation_squared": relative_delta.square().sum((1, 2)),
                }
                stage_before = scenario.stage.clone()
                obs, _, _, _ = env.step(list(action.unbind(1)))
                positions_trace.append(torch.stack(
                    [agent.state.pos.clone() for agent in env.agents], 1
                ))
                completed |= scenario.episode_completed
                if mode in ("temporal_full", "commitment_cmr"):
                    remaining = torch.clamp(remaining - recovering.long(), min=0)
                values = {
                    "actor_action": actor,
                    "fallback_action": fallback,
                    "action": action,
                    "requested_force": scenario.requested_world_force,
                    "applied_force": scenario.applied_world_force,
                    "stage": scenario.stage,
                    "stage_before": stage_before,
                    "reached": scenario.just_reached_waypoint,
                    "complete": scenario.episode_completed,
                    "contact": scenario.collision_count,
                    "distance": scenario.center_distance,
                    "exact_error": scenario.exact_task_error,
                    "reference_error": scenario.current_formation_error,
                    "safety_intervention": scenario.safety_filter_intervention,
                    "safety_residual": scenario.safety_filter_max_residual,
                    "projection_alpha": scenario.projection_alpha,
                    "corridor_width": scenario.corridor_width_batch,
                    **before,
                }
                if hasattr(scenario, "challenge_pose_phase"):
                    values.update(
                        corridor_center_trace=scenario.corridor_center,
                        corridor_direction_trace=scenario.corridor_direction,
                        challenge_pose_phase=scenario.challenge_pose_phase,
                    )
                for key, value in values.items():
                    records[key].append(value.clone())
    finally:
        commitment.branch_rollout = original_branch

    data = {key: torch.stack(value, 1).numpy() for key, value in records.items()}
    data.update(initial)
    data["positions"] = torch.stack(positions_trace, 1).numpy()
    if not all(np.isfinite(value).all() for value in data.values()):
        raise RuntimeError("non-finite task-preserving CMR trace")
    done = data["complete"].any(1)
    first = np.where(done, data["complete"].argmax(1) + 1, horizon)
    active_steps = np.arange(horizon)[None] < first[:, None]
    unsafe = ((data["contact"] > 0) & active_steps).any(1) | (
        data["initial_contacts"] > 0
    )
    selected_active = (data["selected_code"] != 0) & active_steps
    event_masks = Counter(event["selected_mask"] for event in events)
    label = f"task_preserving_cmr_{mode}_seed{seed}"
    trace_path = output / f"{label}.npz"
    np.savez_compressed(trace_path, **data)
    row = {
        "mode": mode,
        "seed": seed,
        "episodes": episodes,
        "contact_free_complete": int((done & ~unsafe).sum()),
        "complete": int(done.sum()),
        "contact_episodes": int(unsafe.sum()),
        "mean_steps_capped": float(first.mean()),
        "mean_energy": float(
            (np.square(data["applied_force"]).sum((2, 3)) * active_steps)
            .sum(1).mean() * scenario.world.dt
        ),
        "mean_actor_deviation": float(
            (data["actor_deviation_squared"] * active_steps).sum(1).mean()
            * scenario.world.dt
        ),
        "mean_relative_actor_deviation": float(
            (data["relative_actor_deviation_squared"] * active_steps).sum(1).mean()
            * scenario.world.dt
        ),
        "intervention_fraction": float(selected_active.sum() / active_steps.sum()),
        "query_events": len(events),
        "queried_episodes": len({event["episode"] for event in events}),
        "full_mask_events": sum(event["selected_code"] == 15 for event in events),
        "mask_evaluations": sum(event.get("masks_evaluated", 1) for event in events),
        "selected_mask_counts": dict(sorted(event_masks.items())),
        "query_seconds": query_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "trace_sha256": digest(trace_path),
    }
    write_json(output / f"{label}.json", row)
    write_json(output / f"{label}_events.json", events)
    print(json.dumps(row), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=690000)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument(
        "--shared-protocol", type=Path,
        default=ROOT / "results/stronger_controls_test_v1/protocol.json",
    )
    args = parser.parse_args()
    if min(args.episodes, args.horizon) < 1:
        raise ValueError("episodes and horizon must be positive")
    verify_frozen_baseline()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    shared = read(args.shared_protocol.resolve())
    gains = shared["frozen_selection"]["selected"]["gains"]
    recovery_config = replace(
        RECOVERY, position_gain=float(gains[0]), slot_gain=float(gains[1]),
        damping=float(gains[2]),
    )
    actor_run = args.actor_run.resolve()
    actor_path = actor_run / "final_actor.pt"
    actor_parent = read(actor_run / "protocol.json")
    actor_hash = digest(actor_path)
    experiment = load_actor(
        "cc_mdfp", actor_parent, actor_path, output / "load_cc_mdfp"
    )
    sources = (
        Path(__file__), ROOT / "scripts/counterfactual_mode_release.py",
        ROOT / "scripts/cmr_commitment_search.py",
        ROOT / "scripts/run_task_preserving_benchmark.py",
        ROOT / "src/tcfm_mappo/task_preserving_dynamic.py",
    )
    frozen_manifest = read(
        ROOT / "results/frozen_task_preserving_v1/manifest.json"
    )
    protocol = {
        "kind": "prospective_task_preserving_cc_cmr_development_pilot",
        "modes": MODES,
        "episodes": args.episodes,
        "scene_seed": args.seed,
        "horizon": args.horizon,
        "commitment_steps": COMMITMENT,
        "full_progress_margin_m": FULL_PROGRESS_MARGIN_M,
        "recovery": asdict(recovery_config),
        "mission_command": "A/B/C repeat one sampled wide formation; column is never a task label",
        "actor_training_seed": actor_parent["arguments"]["seed"],
        "actor_sha256": actor_hash,
        "source_sha256": {
            str(path.relative_to(ROOT)): digest(path) for path in sources
        },
        "frozen_baseline_manifest_sha256": frozen_manifest["payload_sha256"],
        "selection": "At the causal 50-step stagnation trigger, select the lowest-DOF force-mode mask whose safe 10-step rollout preserves full-mask progress within 0.005 m; retain all non-force actor outputs.",
        "scope": "New-seed development pilot. No parameter selection from formal frozen outcomes and no confirmatory claim.",
    }
    write_json(output / "protocol.json", protocol)
    rows = []
    try:
        experiment.policy.eval()
        for mode in MODES:
            rows.append(evaluate(
                mode, experiment.policy, actor_parent["task"], recovery_config,
                args.seed, args.episodes, args.horizon, output,
            ))
    finally:
        experiment.close()
    assert digest(actor_path) == actor_hash
    assert all(
        digest(path) == protocol["source_sha256"][str(path.relative_to(ROOT))]
        for path in sources
    )
    verify_frozen_baseline()
    write_json(output / "summary.json", {"rows": rows})


if __name__ == "__main__":
    main()
