"""Evaluate frozen learned, feedback, and ERC controls in a moving-width corridor."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import io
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

from scripts.diagnose_physical_terminal import policy_action
from scripts.evaluate_online_terminal import RECOVERY
from scripts.evaluate_physical_learning_safety import SAFETY, SCENE_FIELDS
from scripts.run_erc_task_adapter import initial_contacts
from scripts.run_physical_learning_probe import digest, write_json
from scripts.run_stronger_controls import load_actor
from tcfm_mappo.dynamic_corridor import DynamicCorridorScenario
from tcfm_mappo.erc_adapter import ERCTaskAdapterConfig, erc_task_action
from tcfm_mappo.legacy_pyg_ops import register_legacy_pyg_ops
from tcfm_mappo.passage_gnn_adapter import (
    PassageGNNAdapterConfig,
    passage_gnn_transfer_action,
)
from tcfm_mappo.recovery import RecoveryControl


ARMS = (
    "pd_tuned", "cc_policy", "cc_recovery", "erc_cbf",
    "passage_gnn_hybrid_cbf",
)
DYNAMIC_CONFIG = {
    "dynamic_start_width_low": 0.44,
    "dynamic_start_width_high": 0.50,
    "dynamic_min_width_low": 0.20,
    "dynamic_min_width_high": 0.26,
    "dynamic_close_start_low": 45,
    "dynamic_close_start_high": 65,
    "dynamic_close_duration": 80,
    "dynamic_hold_duration": 80,
    "dynamic_reopen_duration": 60,
}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def pd_action(scenario, config):
    positions = torch.stack([agent.state.pos for agent in scenario.world.agents], dim=1)
    velocities = torch.stack([agent.state.vel for agent in scenario.world.agents], dim=1)
    center = positions.mean(dim=1)
    command = scenario._current_task_command()
    scale = torch.ones(scenario.world.batch_dim, device=scenario.world.device)
    local = scenario._weighted_local_slots(command, scale)
    indices = scenario._slot_indices(
        positions,
        center,
        command,
        scale,
        scenario.corridor_direction,
        local,
    )
    rotated = scenario._rotate_local_slots(local, scenario.corridor_direction)
    slots = torch.gather(rotated, 1, indices[..., None].expand(-1, -1, 2))
    batch = torch.arange(scenario.world.batch_dim, device=scenario.world.device)
    target = scenario.waypoint_positions[batch, scenario.stage]
    force = (
        config.position_gain * (target[:, None] - center[:, None])
        + config.slot_gain * (slots - (positions - center[:, None]))
        - config.damping * velocities
    ).clamp(-1, 1)
    canonical = scenario._to_corridor_frame(force).clamp(-1, 1)
    return torch.cat(
        (canonical, torch.zeros((*canonical.shape[:-1], 4), device=scenario.world.device)),
        dim=-1,
    )


def evaluate(
    arm, policy, passage_model, passage_config, task_config, recovery_config,
    task_sequence_split, seed, episodes, horizon, output,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    method = "cc_mdfp" if arm.startswith("cc_") else "nominal"
    scenario = DynamicCorridorScenario(method)
    config = dict(task_config)
    config.pop("max_steps", None)
    config.pop("reference_method", None)
    config.update(SAFETY)
    config.update(
        DYNAMIC_CONFIG,
        episode_mode="mission",
        geometry_split="train",
        task_sequence_split=task_sequence_split,
        safety_filter_mode="cbf",
        tracking_gain=0.0,
    )
    env = vmas.make_env(
        scenario,
        num_envs=episodes,
        device="cpu",
        seed=seed,
        continuous_actions=True,
        max_steps=horizon,
        **config,
    )
    obs = env.reset()
    control = RecoveryControl(recovery_config, episodes, "cpu")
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
    positions = [torch.stack([agent.state.pos.clone() for agent in env.agents], dim=1)]
    keys = (
        "stage",
        "stage_before",
        "reached",
        "complete",
        "contact",
        "exact_error",
        "applied_force",
        "requested_force",
        "corridor_width",
        "observed_width",
        "conservative_width",
        "wall_speed",
        "projection_alpha",
        "recovery_active",
        "newly_active",
        "tailgating",
    )
    samples = {key: [] for key in keys}
    controller = ERCTaskAdapterConfig()
    started = time.perf_counter()
    if policy is not None:
        policy.eval()
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        for _ in range(horizon):
            center = torch.stack([agent.state.pos for agent in env.agents], dim=1).mean(1)
            batch = torch.arange(episodes)
            target = scenario.waypoint_positions[batch, scenario.stage]
            distance = torch.linalg.vector_norm(target - center, dim=-1)
            if arm == "cc_recovery":
                active, newly_active = control.decide(
                    scenario.step_count, scenario.stage, distance
                )
            else:
                active = torch.full((episodes,), arm == "pd_tuned", dtype=torch.bool)
                newly_active = active & (scenario.step_count == 0)
            pd = pd_action(scenario, recovery_config)
            tailgating = torch.zeros(episodes, scenario.n_agents, dtype=torch.bool)
            if arm == "passage_gnn_hybrid_cbf":
                passage_action, _ = passage_gnn_transfer_action(
                    scenario, passage_model, passage_config
                )
                action = torch.where(
                    (scenario.stage == 1)[:, None, None], passage_action, pd
                )
            elif arm == "erc_cbf":
                action, diagnostics = erc_task_action(scenario, controller)
                tailgating = diagnostics["tailgating"]
                if scenario.canonicalize_observation:
                    action = action.clone()
                    action[..., :2] = scenario._to_corridor_frame(
                        action[..., :2]
                    ).clamp(-1, 1)
            elif arm == "pd_tuned":
                action = pd
            else:
                actor = policy_action(policy, obs, scenario)
                action = torch.where(active[:, None, None], pd, actor)
            stage_before = scenario.stage.clone()
            obs, _, _, _ = env.step(list(action.unbind(1)))
            positions.append(torch.stack([agent.state.pos.clone() for agent in env.agents], dim=1))
            values = {
                "stage": scenario.stage,
                "stage_before": stage_before,
                "reached": scenario.just_reached_waypoint,
                "complete": scenario.episode_completed,
                "contact": scenario.collision_count,
                "exact_error": scenario.exact_task_error,
                "applied_force": scenario.applied_world_force,
                "requested_force": scenario.requested_world_force,
                "corridor_width": scenario.corridor_width_batch,
                "observed_width": scenario.observed_corridor_width,
                "conservative_width": scenario.conservative_corridor_width,
                "wall_speed": scenario.dynamic_wall_speed,
                "projection_alpha": scenario.projection_alpha,
                "recovery_active": active,
                "newly_active": newly_active,
                "tailgating": tailgating,
            }
            for key, value in values.items():
                samples[key].append(value.clone())

    arrays = {key: torch.stack(value, dim=1).numpy() for key, value in samples.items()}
    arrays.update(initial)
    arrays["positions"] = torch.stack(positions, dim=1).numpy()
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise RuntimeError("non-finite dynamic-corridor trace")
    done = arrays["complete"].any(1)
    first = np.where(done, arrays["complete"].argmax(1) + 1, horizon)
    active_steps = np.arange(horizon)[None] < first[:, None]
    unsafe = ((arrays["contact"] > 0) & active_steps).any(1) | (arrays["initial_contacts"] > 0)
    recovery_steps = (arrays["recovery_active"] & active_steps).sum(1)
    row = {
        "arm": arm,
        "seed": seed,
        "episodes": episodes,
        "complete": int(done.sum()),
        "contact_free_complete": int((done & ~unsafe).sum()),
        "contact_episodes": int(unsafe.sum()),
        "mean_steps_capped": float(first.mean()),
        "mean_integrated_force_squared": float(
            (np.square(arrays["applied_force"]).sum((2, 3)) * active_steps).sum(1).mean()
            * scenario.world.dt
        ),
        "mean_recovery_steps": float(recovery_steps.mean()),
        "mean_projection_alpha": float(
            (arrays["projection_alpha"] * active_steps).sum() / active_steps.sum()
        ),
        "mean_peak_wall_speed": float(np.abs(arrays["wall_speed"]).max(1).mean()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    label = f"dynamic_{arm}_seed{seed}"
    np.savez_compressed(output / f"{label}.npz", **arrays)
    write_json(output / f"{label}.json", row)
    print(json.dumps(row), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed-base", type=int, default=440000)
    parser.add_argument("--horizon", type=int, default=600)
    parser.add_argument(
        "--task-sequence-split",
        choices=("fixed", "train", "ood", "passage"),
        default="train",
    )
    parser.add_argument(
        "--actor-run",
        type=Path,
        help="Training run folder containing protocol.json and final_actor.pt.",
    )
    parser.add_argument(
        "--shared-protocol",
        type=Path,
        default=ROOT / "results/stronger_controls_test_v1/protocol.json",
    )
    parser.add_argument(
        "--passage-model",
        type=Path,
        default=ROOT / "third_party/ROS2_Passage/src/passage_gnn_simple/models/8e2d2_4899.pt",
    )
    parser.add_argument(
        "--passage-inference-mode",
        choices=("ros_gaussian", "ros_mean"),
        default="ros_mean",
    )
    parser.add_argument("--passage-goal-extension", type=float, default=0.12)
    args = parser.parse_args()
    if min(args.episodes, args.seeds, args.horizon) < 1:
        raise ValueError("episodes, seeds, and horizon must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    shared_path = args.shared_protocol.resolve()
    shared = read(shared_path)
    gains = shared["frozen_selection"]["selected"]["gains"]
    recovery = replace(
        RECOVERY,
        position_gain=float(gains[0]),
        slot_gain=float(gains[1]),
        damping=float(gains[2]),
    )
    if args.actor_run is None:
        actor_path = Path(shared["actors"]["cc_mdfp"]["path"])
        actor_parent = shared["parents"]["cc_mdfp"]
    else:
        actor_run = args.actor_run.resolve()
        actor_path = actor_run / "final_actor.pt"
        actor_parent = read(actor_run / "protocol.json")
        actor_method = actor_parent["arguments"].get("method", "cc_mdfp")
        if actor_method != "cc_mdfp":
            raise ValueError("actor-run must contain a CC-MDFP training run")
    expected_actor_hash = digest(actor_path)
    assert digest(actor_path) == expected_actor_hash
    task = shared["parents"]["cc_mdfp"]["task"]
    experiment = None
    policy = None
    if args.arm.startswith("cc_"):
        experiment = load_actor(
            "cc_mdfp",
            shared["parents"]["cc_mdfp"],
            actor_path,
            output / "load_cc_mdfp",
        )
        policy = experiment.policy
    passage_model = None
    passage_model_path = args.passage_model.resolve()
    passage_model_hash = None
    passage_config = PassageGNNAdapterConfig(
        inference_mode=args.passage_inference_mode,
        goal_extension=args.passage_goal_extension,
    )
    if passage_config.goal_extension < 0:
        raise ValueError("passage goal extension must be non-negative")
    if args.arm == "passage_gnn_hybrid_cbf":
        register_legacy_pyg_ops()
        passage_model_hash = digest(passage_model_path)
        passage_model = torch.jit.load(
            io.BytesIO(passage_model_path.read_bytes()), map_location="cpu"
        ).eval()
    source_files = (
        Path(__file__),
        ROOT / "src/tcfm_mappo/dynamic_corridor.py",
        ROOT / "src/tcfm_mappo/erc_adapter.py",
        ROOT / "src/tcfm_mappo/passage_gnn_adapter.py",
        ROOT / "src/tcfm_mappo/passage_gnn_harness.py",
        ROOT / "src/tcfm_mappo/legacy_pyg_ops.py",
    )
    protocol = {
        "kind": "preregistered_dynamic_aperture_pilot_or_test",
        "arm": args.arm,
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in (vars(args) | {"output": output, "shared_protocol": shared_path}).items()
        },
        "scene_seeds": list(range(args.seed_base, args.seed_base + args.seeds)),
        "dynamic_config": DYNAMIC_CONFIG,
        "shared_safety": SAFETY,
        "recovery": asdict(recovery),
        "shared_protocol_sha256": digest(shared_path),
        "actor_sha256": expected_actor_hash if policy is not None else None,
        "actor_training_seed": actor_parent["arguments"]["seed"] if policy is not None else None,
        "passage_model": str(passage_model_path) if passage_model is not None else None,
        "passage_model_sha256": passage_model_hash,
        "passage_adapter": asdict(passage_config) if passage_model is not None else None,
        "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in source_files},
        "measurement_delay": "One environment step for all methods; current width is used by the shared CBF.",
        "selection_boundary": "No controller, actor, recovery, ERC, or safety parameter is tuned on dynamic scenes.",
    }
    write_json(output / "protocol.json", protocol)
    rows = []
    try:
        for seed in protocol["scene_seeds"]:
            rows.append(
                evaluate(
                    args.arm,
                    policy,
                    passage_model,
                    passage_config,
                    task,
                    recovery,
                    args.task_sequence_split,
                    seed,
                    args.episodes,
                    args.horizon,
                    output,
                )
            )
    finally:
        if experiment is not None:
            experiment.close()
    assert digest(actor_path) == expected_actor_hash
    if passage_model is not None:
        assert digest(passage_model_path) == passage_model_hash
    assert all(digest(path) == protocol["source_sha256"][str(path.relative_to(ROOT))] for path in source_files)
    write_json(output / "summary.json", {"rows": rows})


if __name__ == "__main__":
    main()
