"""Evaluate the official-law ERC task adapter on the shared VMAS A/B/C task."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import vmas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcfm_mappo.erc_adapter import ERCTaskAdapterConfig, erc_task_action
from tcfm_mappo.physical_learning import PhysicalLearningScenario
from tcfm_mappo.scenario import Scenario


SPLITS = ("fixed", "id", "ood_narrow", "ood_wide", "ood_angle")
SHARED_CBF = {
    "safety_lookahead": 0.7,
    "safety_funnel_slope": 0.5,
    "safety_contact_aware_funnel": True,
    "safety_wall_margin": 0.03,
    "safety_pair_margin": 0.02,
    "safety_cbf_k0": 16.0,
    "safety_cbf_k1": 8.0,
    "safety_projection_iterations": 12,
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initial_contacts(scenario: Scenario) -> Tensor:
    count = torch.zeros(scenario.world.batch_dim, device=scenario.world.device)
    for left_index, left in enumerate(scenario.world.agents):
        for right in scenario.world.agents[left_index + 1 :]:
            count += scenario.world.is_overlapping(left, right).float()
        for wall in scenario.walls:
            count += scenario.world.is_overlapping(left, wall).float()
    return count


def evaluate(
    split: str,
    seed: int,
    episodes: int,
    horizon: int,
    output: Path,
    controller_config: ERCTaskAdapterConfig,
    safety_filter: str,
    shared_task_config: dict[str, object] | None,
) -> dict[str, object]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if shared_task_config is None:
        scenario = Scenario()
        environment_config = dict(
            formation_mode="hard",
            assignment_mode="temporal_ot",
            episode_mode="mission",
            geometry_split=split,
            task_sequence_split="fixed",
            safety_filter_mode=safety_filter,
            tracking_gain=0.0,
        )
    else:
        scenario = PhysicalLearningScenario("nominal")
        environment_config = dict(shared_task_config)
        environment_config.pop("max_steps", None)
        environment_config.pop("reference_method", None)
        environment_config.update(
            episode_mode="mission",
            geometry_split=split,
            safety_filter_mode=safety_filter,
            tracking_gain=0.0,
        )
    if safety_filter == "cbf":
        environment_config.update(SHARED_CBF)
    env = vmas.make_env(
        scenario,
        num_envs=episodes,
        device="cpu",
        seed=seed,
        continuous_actions=True,
        max_steps=horizon,
        **environment_config,
    )
    env.reset()
    initial = initial_contacts(scenario).cpu().numpy()
    positions = [torch.stack([agent.state.pos.clone() for agent in env.agents], dim=1)]
    samples: dict[str, list[Tensor]] = {
        key: []
        for key in (
            "stage",
            "stage_before",
            "reached",
            "complete",
            "contact",
            "agent_contact",
            "wall_contact",
            "center_distance",
            "formation_error",
            "task_error",
            "minimum_agent_distance",
            "tailgating",
            "leader_indices",
            "force",
            "applied_force",
            "path_crossing_events",
        )
    }
    started = time.perf_counter()
    with torch.no_grad():
        for _ in range(horizon):
            stage_before = scenario.stage.clone()
            action, diagnostics = erc_task_action(scenario, controller_config)
            if scenario.canonicalize_observation:
                action = action.clone()
                action[..., :2] = scenario._to_corridor_frame(
                    action[..., :2]
                ).clamp(-1.0, 1.0)
            _, _, _, infos = env.step(list(action.unbind(dim=1)))
            positions.append(
                torch.stack([agent.state.pos.clone() for agent in env.agents], dim=1)
            )
            values = {
                "stage": scenario.stage,
                "stage_before": stage_before,
                "reached": scenario.just_reached_waypoint,
                "complete": scenario.episode_completed,
                "contact": scenario.collision_count,
                "agent_contact": scenario.agent_collision_count,
                "wall_contact": scenario.wall_collision_count,
                "center_distance": scenario.center_distance,
                "formation_error": scenario.current_formation_error,
                "task_error": scenario.task_formation_error,
                "minimum_agent_distance": scenario.minimum_agent_distance,
                "tailgating": diagnostics["tailgating"],
                "leader_indices": diagnostics["leader_indices"],
                "force": diagnostics["requested_world_force"],
                "applied_force": torch.stack(
                    [agent.action.u for agent in scenario.world.agents], dim=1
                ),
                "path_crossing_events": infos[0]["path_crossing_events"],
            }
            for key, value in values.items():
                samples[key].append(value.clone())

    arrays = {
        key: torch.stack(values, dim=1).cpu().numpy()
        for key, values in samples.items()
    }
    arrays.update(
        positions=torch.stack(positions, dim=1).cpu().numpy(),
        initial_contacts=initial,
        corridor_center=scenario.corridor_center.cpu().numpy(),
        corridor_direction=scenario.corridor_direction.cpu().numpy(),
        corridor_width=scenario.corridor_width_batch.cpu().numpy(),
        waypoints=scenario.waypoint_positions.cpu().numpy(),
    )
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise RuntimeError("ERC task adapter produced non-finite trace values")

    done = arrays["complete"].any(axis=1)
    first = np.where(done, arrays["complete"].argmax(axis=1) + 1, horizon)
    active = np.arange(horizon)[None, :] < first[:, None]
    unsafe = (
        ((arrays["contact"] > 0) & active).any(axis=1)
        | (arrays["initial_contacts"] > 0)
    )
    active_agents = active[:, :, None]
    tail_fraction = float(
        (arrays["tailgating"] & active_agents).sum() /
        (active_agents.sum() * arrays["tailgating"].shape[-1])
    )
    mode_changes = np.logical_xor(
        arrays["tailgating"][:, 1:], arrays["tailgating"][:, :-1]
    )
    mode_change_active = active[:, 1:, None]
    row: dict[str, object] = {
        "method": "erc_task_adapter" if safety_filter == "none" else "erc_task_adapter_cbf",
        "safety_filter": safety_filter,
        "split": split,
        "seed": seed,
        "episodes": episodes,
        "horizon": horizon,
        "complete": int(done.sum()),
        "success_rate": float(done.mean()),
        "contact_free_complete": int((done & ~unsafe).sum()),
        "contact_free_success_rate": float((done & ~unsafe).mean()),
        "contact_episodes": int(unsafe.sum()),
        "A_reached": int(
            (((arrays["stage_before"] == 0) & arrays["reached"] & active).any(axis=1)).sum()
        ),
        "B_reached": int(
            (((arrays["stage_before"] == 1) & arrays["reached"] & active).any(axis=1)).sum()
        ),
        "mean_steps_capped": float(first.mean()),
        "mean_tailgating_fraction": tail_fraction,
        "mean_mode_changes": float((mode_changes & mode_change_active).sum(axis=(1, 2)).mean()),
        "mean_minimum_agent_distance_m": float(
            np.where(active, arrays["minimum_agent_distance"], np.inf).min(axis=1).mean()
        ),
        "worst_minimum_agent_distance_m": float(
            np.where(active, arrays["minimum_agent_distance"], np.inf).min()
        ),
        "mean_collision_steps": float(((arrays["contact"] > 0) & active).sum(axis=1).mean()),
        "mean_agent_collision_steps": float(((arrays["agent_contact"] > 0) & active).sum(axis=1).mean()),
        "mean_wall_collision_steps": float(((arrays["wall_contact"] > 0) & active).sum(axis=1).mean()),
        "mean_integrated_force_squared": float(
            (np.square(arrays["applied_force"]).sum(axis=(2, 3)) * active).sum(axis=1).mean()
            * scenario.world.dt
        ),
        "mean_path_crossing_events": float(
            np.where(active, arrays["path_crossing_events"], 0).max(axis=1).mean()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    label = f"erc_task_{safety_filter}_{split}_seed{seed}"
    np.savez_compressed(output / f"{label}.npz", **arrays)
    (output / f"{label}.json").write_text(
        json.dumps(row, indent=2), encoding="utf-8"
    )
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=600)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed-base", type=int, default=260908)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--safety-filter", choices=("none", "cbf"), default="none")
    parser.add_argument(
        "--shared-protocol",
        type=Path,
        help="Use the exact physical task config stored in a stronger-controls protocol.",
    )
    args = parser.parse_args()
    if min(args.episodes, args.horizon, args.seeds) < 1:
        raise ValueError("episodes, horizon, and seeds must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    controller_config = ERCTaskAdapterConfig()
    shared_task_config = None
    if args.shared_protocol is not None:
        shared_protocol = json.loads(args.shared_protocol.read_text(encoding="utf-8"))
        shared_task_config = dict(shared_protocol["parents"]["cc_mdfp"]["task"])
    source_files = (
        Path(__file__),
        ROOT / "src" / "tcfm_mappo" / "erc_adapter.py",
        ROOT / "src" / "tcfm_mappo" / "scenario.py",
        ROOT / "third_party" / "erc" / "robot_erc.py",
        ROOT / "third_party" / "erc" / "config.py",
    )
    protocol = {
        "kind": "official_law_erc_shared_task_adapter",
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in {**vars(args), "output": output}.items()
        },
        "controller_config": asdict(controller_config),
        "shared_cbf": SHARED_CBF if args.safety_filter == "cbf" else None,
        "shared_protocol": str(args.shared_protocol.resolve()) if args.shared_protocol else None,
        "shared_task_config": shared_task_config,
        "source_sha256": {
            str(path.relative_to(ROOT)): digest(path) for path in source_files
        },
        "upstream_commit": "f45fd296d7acd03836c6b3f0f0a57e8a5719723f",
        "task_contract": "When shared_protocol is absent, use the basic fixed A/B/C prescreen. When present, inherit the exact PhysicalLearningScenario task configuration and exact physical acceptance metric. ERC actions never read current_assigned_slots.",
        "adaptations": [
            "Constant UREF migration is redirected to the current A/B/C waypoint.",
            "Lengths are scaled by robot radius; ALPHA and all released radius ratios are retained.",
            "Inverse-distance repulsion is similarity-scaled by (r/r_upstream)^4, obtained by normalizing distance and mapping velocity back to shared-task units.",
            "Released polygon repulsion is evaluated against the shared oriented wall boxes.",
            "Forces are clipped to the shared VMAS action range.",
            "The per-robot event is synchronized on team-center passage because the shared task exposes one team-level formation command; the unsynchronized port is retained as a validation failure ablation.",
        ],
        "fairness_boundary": "Task adapter, not unmodified official ERC. Ground-truth shared pose and corridor geometry are used. No policy, reward optimization, or learned reference is used. A shared CBF is applied only when explicitly selected and is reported as a separate method.",
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    rows = []
    for split_index, split in enumerate(args.splits):
        for seed_offset in range(args.seeds):
            seed = args.seed_base + split_index * 1000 + seed_offset
            rows.append(
                evaluate(
                    split,
                    seed,
                    args.episodes,
                    args.horizon,
                    output,
                    controller_config,
                    args.safety_filter,
                    shared_task_config,
                )
            )
    (output / "summary.json").write_text(
        json.dumps({"rows": rows}, indent=2), encoding="utf-8"
    )
    for path in source_files:
        if digest(path) != protocol["source_sha256"][str(path.relative_to(ROOT))]:
            raise RuntimeError(f"Source changed during evaluation: {path}")


if __name__ == "__main__":
    main()
