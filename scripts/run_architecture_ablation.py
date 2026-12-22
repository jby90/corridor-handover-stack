"""Evaluate frozen CTSF components on matched dynamic-passage scenes."""

from __future__ import annotations

import argparse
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

from scripts.diagnose_physical_terminal import policy_action
from scripts.evaluate_online_terminal import RECOVERY
from scripts.evaluate_physical_learning_safety import SAFETY, SCENE_FIELDS
from scripts.run_dynamic_corridor_benchmark import DYNAMIC_CONFIG, pd_action
from scripts.run_erc_task_adapter import initial_contacts
from scripts.run_physical_learning_probe import digest, write_json
from scripts.run_stronger_controls import load_actor
from tcfm_mappo.dynamic_corridor import DynamicCorridorScenario
from tcfm_mappo.recovery import RecoveryControl


ARMS = (
    "full",
    "no_recovery",
    "hard_switch",
    "no_capacity_projection",
    "no_cbf",
)


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class ArchitectureAblationScenario(DynamicCorridorScenario):
    """Replace only the capacity-conditioned reference generator."""

    def __init__(self, reference_mode: str):
        if reference_mode not in {"continuous", "hard", "nominal"}:
            raise ValueError("invalid reference mode")
        self.reference_mode = reference_mode
        super().__init__("cc_mdfp")

    def _cc_mdfp_formation_state(
        self, team_center, task_command, corridor_center=None,
        corridor_direction=None, corridor_width=None,
    ):
        if self.reference_mode == "continuous":
            return super()._cc_mdfp_formation_state(
                team_center,
                task_command,
                corridor_center=corridor_center,
                corridor_direction=corridor_direction,
                corridor_width=corridor_width,
            )
        scale = torch.ones(team_center.shape[0], device=team_center.device)
        if self.reference_mode == "nominal":
            alpha = torch.zeros_like(scale)
            return task_command, scale, alpha, self._weighted_local_slots(task_command, scale)

        center = self.corridor_center if corridor_center is None else corridor_center
        direction = self.corridor_direction if corridor_direction is None else corridor_direction
        width = self.conservative_corridor_width if corridor_width is None else corridor_width
        required_width = self._required_formation_width(
            team_center, task_command, center, direction, width
        )
        nominal_width = self._formation_footprint(task_command, scale)
        near_passage = self._geometry_column_weight(
            team_center, center, direction
        ) >= 0.5
        alpha = (near_passage & (required_width < nominal_width)).to(scale.dtype)
        task_index = task_command.argmax(dim=-1)
        alpha = torch.where(
            task_index == self.TEMPLATE_COLUMN, torch.zeros_like(alpha), alpha
        )
        column = torch.zeros_like(task_command)
        column[:, self.TEMPLATE_COLUMN] = 1.0
        weights = torch.where(alpha[:, None].bool(), column, task_command)
        return weights, scale, alpha, self._weighted_local_slots(weights, scale)


def arm_contract(arm: str):
    reference_mode = {
        "hard_switch": "hard",
        "no_capacity_projection": "nominal",
    }.get(arm, "continuous")
    return {
        "reference_mode": reference_mode,
        "recovery": arm == "full",
        "safety_filter_mode": "none" if arm == "no_cbf" else "cbf",
    }


def evaluate(arm, policy, task_config, recovery_config, seed, episodes, horizon, output):
    torch.manual_seed(seed)
    np.random.seed(seed)
    contract = arm_contract(arm)
    scenario = ArchitectureAblationScenario(contract["reference_mode"])
    config = dict(task_config)
    config.pop("max_steps", None)
    config.pop("reference_method", None)
    config.update(SAFETY)
    config.update(
        DYNAMIC_CONFIG,
        episode_mode="mission",
        geometry_split="train",
        task_sequence_split="passage",
        safety_filter_mode=contract["safety_filter_mode"],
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
    recovery = RecoveryControl(recovery_config, episodes, "cpu")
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
        "stage", "complete", "contact", "exact_error", "applied_force",
        "requested_force", "corridor_width", "projection_alpha",
        "safety_intervention", "safety_residual", "recovery_active",
    )
    samples = {key: [] for key in keys}
    started = time.perf_counter()
    policy.eval()
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        for _ in range(horizon):
            center = torch.stack(
                [agent.state.pos for agent in env.agents], dim=1
            ).mean(1)
            batch = torch.arange(episodes)
            target = scenario.waypoint_positions[batch, scenario.stage]
            distance = torch.linalg.vector_norm(target - center, dim=-1)
            if contract["recovery"]:
                active, _ = recovery.decide(
                    scenario.step_count, scenario.stage, distance
                )
            else:
                active = torch.zeros(episodes, dtype=torch.bool)
            actor_action = policy_action(policy, obs, scenario)
            fallback = pd_action(scenario, recovery_config)
            action = torch.where(active[:, None, None], fallback, actor_action)
            obs, _, _, _ = env.step(list(action.unbind(1)))
            positions.append(torch.stack(
                [agent.state.pos.clone() for agent in env.agents], dim=1
            ))
            values = {
                "stage": scenario.stage,
                "complete": scenario.episode_completed,
                "contact": scenario.collision_count,
                "exact_error": scenario.exact_task_error,
                "applied_force": scenario.applied_world_force,
                "requested_force": scenario.requested_world_force,
                "corridor_width": scenario.corridor_width_batch,
                "projection_alpha": scenario.projection_alpha,
                "safety_intervention": scenario.safety_filter_intervention,
                "safety_residual": scenario.safety_filter_max_residual,
                "recovery_active": active,
            }
            for key, value in values.items():
                samples[key].append(value.clone())

    arrays = {key: torch.stack(value, dim=1).numpy() for key, value in samples.items()}
    arrays.update(initial)
    arrays["positions"] = torch.stack(positions, dim=1).numpy()
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise RuntimeError("non-finite architecture-ablation trace")
    done = arrays["complete"].any(1)
    first = np.where(done, arrays["complete"].argmax(1) + 1, horizon)
    active_steps = np.arange(horizon)[None] < first[:, None]
    unsafe = ((arrays["contact"] > 0) & active_steps).any(1) | (
        arrays["initial_contacts"] > 0
    )
    row = {
        "arm": arm,
        "seed": seed,
        "episodes": episodes,
        "complete": int(done.sum()),
        "contact_free_complete": int((done & ~unsafe).sum()),
        "contact_episodes": int(unsafe.sum()),
        "mean_steps_capped": float(first.mean()),
        "mean_integrated_force_squared": float(
            (np.square(arrays["applied_force"]).sum((2, 3)) * active_steps)
            .sum(1).mean() * scenario.world.dt
        ),
        "mean_recovery_steps": float(
            (arrays["recovery_active"] & active_steps).sum(1).mean()
        ),
        "mean_projection_alpha": float(
            (arrays["projection_alpha"] * active_steps).sum() / active_steps.sum()
        ),
        "mean_safety_intervention": float(
            (arrays["safety_intervention"] * active_steps).sum() / active_steps.sum()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    label = f"architecture_{arm}_seed{seed}"
    np.savez_compressed(output / f"{label}.npz", **arrays)
    write_json(output / f"{label}.json", row)
    print(json.dumps(row), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--actor-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed-base", type=int, default=635000)
    parser.add_argument("--horizon", type=int, default=600)
    parser.add_argument(
        "--shared-protocol",
        type=Path,
        default=ROOT / "results/stronger_controls_test_v1/protocol.json",
    )
    args = parser.parse_args()
    if min(args.episodes, args.seeds, args.horizon) < 1:
        raise ValueError("episodes, seeds, and horizon must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    shared_path = args.shared_protocol.resolve()
    shared = read(shared_path)
    gains = shared["frozen_selection"]["selected"]["gains"]
    recovery_config = replace(
        RECOVERY,
        position_gain=float(gains[0]),
        slot_gain=float(gains[1]),
        damping=float(gains[2]),
    )
    actor_run = args.actor_run.resolve()
    actor_path = actor_run / "final_actor.pt"
    actor_parent = read(actor_run / "protocol.json")
    if actor_parent["arguments"].get("method", "cc_mdfp") != "cc_mdfp":
        raise ValueError("actor-run must contain a CC-MDFP training run")
    actor_hash = digest(actor_path)
    experiment = load_actor(
        "cc_mdfp", actor_parent, actor_path, output / "load_cc_mdfp"
    )
    sources = (
        Path(__file__),
        ROOT / "scripts/run_dynamic_corridor_benchmark.py",
        ROOT / "scripts/diagnose_physical_terminal.py",
        ROOT / "scripts/evaluate_online_terminal.py",
        ROOT / "scripts/evaluate_physical_learning_safety.py",
        ROOT / "scripts/run_stronger_controls.py",
        ROOT / "src/tcfm_mappo/dynamic_corridor.py",
        ROOT / "src/tcfm_mappo/physical_learning.py",
        ROOT / "src/tcfm_mappo/scenario.py",
        ROOT / "src/tcfm_mappo/recovery.py",
    )
    protocol = {
        "kind": "preregistered_architecture_ablation_pilot_or_test",
        "arm": args.arm,
        "contract": arm_contract(args.arm),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in (vars(args) | {"output": output}).items()
        },
        "scene_seeds": list(range(args.seed_base, args.seed_base + args.seeds)),
        "dynamic_config": DYNAMIC_CONFIG,
        "shared_safety": SAFETY,
        "recovery": asdict(recovery_config),
        "actor_training_seed": actor_parent["arguments"]["seed"],
        "actor_sha256": actor_hash,
        "shared_protocol_sha256": digest(shared_path),
        "source_sha256": {
            str(path.relative_to(ROOT)): digest(path) for path in sources
        },
        "selection_boundary": (
            "Analytic hard switch and module removals only; no parameter is selected "
            "from ablation outcomes."
        ),
    }
    write_json(output / "protocol.json", protocol)
    rows = []
    try:
        for seed in protocol["scene_seeds"]:
            rows.append(evaluate(
                args.arm,
                experiment.policy,
                actor_parent["task"],
                recovery_config,
                seed,
                args.episodes,
                args.horizon,
                output,
            ))
    finally:
        experiment.close()
    assert digest(actor_path) == actor_hash
    assert all(
        digest(path) == protocol["source_sha256"][str(path.relative_to(ROOT))]
        for path in sources
    )
    write_json(output / "summary.json", {"rows": rows})


if __name__ == "__main__":
    main()
