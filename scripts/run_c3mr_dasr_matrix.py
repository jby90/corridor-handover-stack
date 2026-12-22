"""Run locked C3MR-DASR ablation, scale, and fault-distribution matrices."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import cmr_commitment_search as commitment
from scripts import cmr_instance_saliency as instance
from scripts import run_task_preserving_cmr_pilot as pilot
from scripts.component_recovery_control import decode
from scripts.diagnose_physical_terminal import policy_action as frozen_policy_action
from scripts.evaluate_online_terminal import RECOVERY
from scripts.freeze_task_preserving_v1 import verify as verify_frozen_baseline
from scripts.run_c3mr_contact_mitigation_prospective import exact_signflip_p
from scripts.run_c3mr_stress_calibration import PROFILES
from scripts.run_physical_learning_probe import digest, write_json
from scripts.run_stronger_controls import load_actor
from scripts.run_task_preserving_benchmark import read, reference_pd_action
from tcfm_mappo.delay_lead_ablation import DelayLeadAblationForkEnvFactory
from tcfm_mappo.heterogeneous_execution import (
    HeterogeneousFaultCondition,
    heterogeneous_execution_trace,
)
from tcfm_mappo.predictive_delay_safety import DelayTubeSafetyScenario
from tcfm_mappo.risk_triggered_supervisor import (
    HystereticRiskTrigger,
    RiskSupervisorConfig,
    delay_aware_horizon,
    geometric_risk,
    pair_separation_force,
)


PAIRING_KEYS = (
    "initial_positions", "waypoint_positions", "task_commands",
    "dynamic_start_width", "dynamic_min_width", "dynamic_close_start",
    "base_corridor_center", "base_corridor_direction",
    "challenge_shift", "challenge_angle",
)
FAULT_KEYS = ("gains", "delays", "held", "noise")


def verify_protocol(protocol: dict) -> None:
    unsigned = dict(protocol)
    expected = unsigned.pop("protocol_sha256")
    canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != expected:
        raise RuntimeError("protocol self-hash mismatch")
    for relative, expected_hash in protocol["source_sha256"].items():
        if digest(ROOT / relative) != expected_hash:
            raise RuntimeError(f"locked source changed: {relative}")
    for actor in protocol["actors"]:
        if digest(ROOT / actor["run"] / "final_actor.pt") != actor["actor_sha256"]:
            raise RuntimeError(f"locked actor changed: {actor['label']}")


class DASRVariantPolicyAction:
    """Apply a registered risk-prediction and separation-residual variant."""

    def __init__(self, variant: dict) -> None:
        self.variant = variant
        trigger = dict(variant["trigger"])
        self.trigger_config = RiskSupervisorConfig(**trigger)
        self.separation = variant["separation"]
        self.horizon_mode = variant["horizon_mode"]
        if self.horizon_mode not in {"current", "fixed_one_step", "delay_aware"}:
            raise ValueError(f"invalid horizon mode: {self.horizon_mode}")
        self.triggers: dict[int, HystereticRiskTrigger] = {}
        self.traces: dict[int, list[dict[str, torch.Tensor]]] = {}

    def __call__(self, policy, observations, scenario):
        actor = frozen_policy_action(policy, observations, scenario)
        positions = torch.stack([agent.state.pos for agent in scenario.world.agents], 1)
        velocities = torch.stack([agent.state.vel for agent in scenario.world.agents], 1)
        batch = positions.shape[0]
        if self.horizon_mode == "current":
            horizon = torch.zeros(batch, device=positions.device)
        elif self.horizon_mode == "fixed_one_step":
            horizon = torch.full(
                (batch,), float(scenario.world.dt), device=positions.device
            )
        else:
            horizon = delay_aware_horizon(
                scenario.capacity_delay,
                scenario.capacity_identified,
                dt=float(scenario.world.dt),
            )
        risk, minimum = geometric_risk(
            positions, velocities, horizon,
            pair_threshold=self.trigger_config.pair_threshold,
        )
        key = id(scenario)
        if key not in self.triggers:
            self.triggers[key] = HystereticRiskTrigger(
                batch, self.trigger_config, scenario.world.device
            )
            self.traces[key] = []
        active = self.triggers[key].update(risk, scenario.stage)
        residual = pair_separation_force(
            positions, velocities, **self.separation
        )
        actor_world = decode(actor, scenario.corridor_direction)
        candidate = actor.clone()
        candidate[..., :2] = scenario._to_corridor_frame(
            (actor_world + residual).clamp(-1, 1)
        ).clamp(-1, 1)
        self.traces[key].append({
            "risk": risk.detach().clone(),
            "active": active.detach().clone(),
            "minimum_predicted_pair_distance": minimum.detach().clone(),
            "horizon": horizon.detach().clone(),
            "residual_squared": residual.square().sum((1, 2)).detach().clone(),
            "centroid_residual": residual.sum(1).detach().clone(),
        })
        return torch.where(active[:, None, None], candidate, actor)

    def trace(self, scenario) -> dict[str, torch.Tensor]:
        rows = self.traces[id(scenario)]
        return {
            key: torch.stack([row[key] for row in rows], 1)
            for key in rows[0]
        }


def library_path(n_agents: int) -> Path:
    if n_agents == 5:
        return ROOT / "results/sota_reference_v1/cc_mdfp_library.json"
    return ROOT / f"results/cross_scale_library_v1/cc_mdfp_n{n_agents}.json"


def metrics(task_path: Path, horizon: int) -> dict[str, np.ndarray]:
    with np.load(task_path, allow_pickle=False) as data:
        complete = data["complete"]
        contact = data["contact"]
        applied = data["applied_force"]
    done = complete.any(1)
    steps = np.where(done, complete.argmax(1) + 1, horizon)
    active = np.arange(horizon)[None, :] < steps[:, None]
    burden = ((contact > 0) & active).sum(1).astype(np.int64)
    energy = (
        (np.square(applied).sum((2, 3)) * active).sum(1) * 0.1
    )
    return {
        "done": done,
        "safe": done & (burden == 0),
        "steps": steps.astype(np.int64),
        "burden": burden,
        "energy": energy,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify_frozen_baseline()
    protocol = read(args.protocol.resolve())
    verify_protocol(protocol)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol_copy.json", protocol)
    torch.set_num_threads(1)

    shared = read(ROOT / "results/stronger_controls_test_v1/protocol.json")
    gains = shared["frozen_selection"]["selected"]["gains"]
    recovery = replace(
        RECOVERY, position_gain=float(gains[0]), slot_gain=float(gains[1]),
        damping=float(gains[2]),
    )
    original_scenario = pilot.TaskPreservingDynamicScenario
    original_query = commitment.commitment_query_release
    original_make_env = pilot.vmas.make_env
    original_dynamic = pilot.DYNAMIC_CONFIG
    original_policy = pilot.policy_action
    rows = []
    pairing_checks = []
    started_all = time.perf_counter()

    try:
        for actor_spec in protocol["actors"]:
            for cell in protocol["cells"]:
                pilot.TaskPreservingDynamicScenario = original_scenario
                commitment.commitment_query_release = original_query
                pilot.vmas.make_env = original_make_env
                pilot.DYNAMIC_CONFIG = original_dynamic
                pilot.policy_action = original_policy
                n_agents = int(cell["n_agents"])
                actor_run = ROOT / actor_spec["run"]
                actor_protocol = copy.deepcopy(read(actor_run / "protocol.json"))
                actor_protocol["task"]["n_agents"] = n_agents
                actor_protocol["task"]["cc_mdfp_library_path"] = str(library_path(n_agents))
                experiment = load_actor(
                    "cc_mdfp", actor_protocol, actor_run / "final_actor.pt",
                    output / f"load_{actor_spec['label']}_n{n_agents}_{cell['label']}",
                )
                experiment.policy.eval()
                reference_scene = None
                reference_fault = None
                try:
                    for variant_name in cell["variants"]:
                        variant = protocol["variants"][variant_name]
                        folder = output / actor_spec["label"] / cell["label"] / variant_name
                        folder.mkdir(parents=True)
                        condition = HeterogeneousFaultCondition(**cell["fault"])
                        factory = DelayLeadAblationForkEnvFactory(original_make_env, "full")
                        policy_action = None if not variant["enabled"] else DASRVariantPolicyAction(variant)
                        pilot.DYNAMIC_CONFIG = dict(PROFILES[cell["stress_profile"]])
                        pilot.TaskPreservingDynamicScenario = lambda reference_mode, condition=condition, cell=cell: DelayTubeSafetyScenario(
                            reference_mode, "affine", fault_condition=condition,
                            fault_seed=int(cell["fault_seed"]),
                            fault_horizon=int(protocol["horizon"]),
                            lead_scale=float(protocol["lead_scale"]),
                            delay_tube_scale=0.0,
                        )
                        pilot.vmas.make_env = factory
                        pilot.policy_action = policy_action or frozen_policy_action
                        commitment.commitment_query_release = (
                            lambda policy, env, query, step, **kwargs:
                            instance.instance_saliency_query_release(
                                policy, env, query, step,
                                fallback_action=lambda scenario: reference_pd_action(
                                    scenario, pilot.RECOVERY_CONFIG
                                ), **kwargs,
                            )
                        )
                        run_started = time.perf_counter()
                        row = pilot.evaluate(
                            "commitment_cmr", experiment.policy, actor_protocol["task"],
                            recovery, int(cell["scene_seed"]), int(protocol["episodes"]),
                            int(protocol["horizon"]), folder,
                        )
                        wall_seconds = time.perf_counter() - run_started
                        task_path = next(folder.glob("task_preserving*.npz"))
                        scenario = factory.instances[0]._base_env.scenario
                        execution_path = folder / "heterogeneous_execution.npz"
                        np.savez_compressed(
                            execution_path,
                            **{key: value.cpu().numpy() for key, value in heterogeneous_execution_trace(scenario).items()},
                        )
                        residual_path = None
                        max_centroid = 0.0
                        active_fraction = 0.0
                        if policy_action is not None:
                            trace = policy_action.trace(scenario)
                            residual_path = folder / "safety_residual.npz"
                            np.savez_compressed(
                                residual_path,
                                **{key: value.cpu().numpy() for key, value in trace.items()},
                            )
                            max_centroid = float(trace["centroid_residual"].abs().max())
                            active_fraction = float(trace["active"].float().mean())
                        with np.load(task_path, allow_pickle=False) as data:
                            scene = {key: data[key].copy() for key in PAIRING_KEYS}
                        with np.load(execution_path, allow_pickle=False) as data:
                            fault = {key: data[key].copy() for key in FAULT_KEYS}
                        if reference_scene is None:
                            reference_scene, reference_fault = scene, fault
                            scene_equal = fault_equal = True
                        else:
                            scene_equal = all(np.array_equal(reference_scene[key], scene[key]) for key in PAIRING_KEYS)
                            fault_equal = all(np.array_equal(reference_fault[key], fault[key]) for key in FAULT_KEYS)
                        if not scene_equal or not fault_equal:
                            raise RuntimeError(
                                f"pairing failed: {actor_spec['label']} {cell['label']} {variant_name}"
                            )
                        pairing_checks.append({
                            "actor": actor_spec["label"], "cell": cell["label"],
                            "variant": variant_name, "scene": scene_equal, "fault": fault_equal,
                        })
                        outcome = metrics(task_path, int(protocol["horizon"]))
                        row.update({
                            "actor": actor_spec["label"], "cell": cell["label"],
                            "variant": variant_name, "n_agents": n_agents,
                            "fault_name": condition.name,
                            "complete": int(outcome["done"].sum()),
                            "safe_success": int(outcome["safe"].sum()),
                            "contact_episodes": int((outcome["burden"] > 0).sum()),
                            "contact_frames": int(outcome["burden"].sum()),
                            "mean_steps": float(outcome["steps"].mean()),
                            "mean_energy": float(outcome["energy"].mean()),
                            "contact_burden": outcome["burden"].tolist(),
                            "steps": outcome["steps"].tolist(),
                            "active_fraction": active_fraction,
                            "maximum_absolute_centroid_residual": max_centroid,
                            "wall_seconds": wall_seconds,
                            "task_sha256": digest(task_path),
                            "execution_sha256": digest(execution_path),
                            "residual_sha256": digest(residual_path) if residual_path else None,
                        })
                        rows.append(row)
                finally:
                    experiment.close()
    finally:
        pilot.TaskPreservingDynamicScenario = original_scenario
        commitment.commitment_query_release = original_query
        pilot.vmas.make_env = original_make_env
        pilot.DYNAMIC_CONFIG = original_dynamic
        pilot.policy_action = original_policy

    aggregates = []
    comparisons = []
    for cell in protocol["cells"]:
        for variant_name in cell["variants"]:
            group = [row for row in rows if row["cell"] == cell["label"] and row["variant"] == variant_name]
            burdens = np.concatenate([np.asarray(row["contact_burden"]) for row in group])
            steps = np.concatenate([np.asarray(row["steps"]) for row in group])
            aggregates.append({
                "cell": cell["label"], "variant": variant_name,
                "n_agents": int(cell["n_agents"]), "fault_name": cell["fault"]["name"],
                "episodes": int(burdens.size),
                "complete": sum(row["complete"] for row in group),
                "safe_success": sum(row["safe_success"] for row in group),
                "contact_episodes": int((burdens > 0).sum()),
                "contact_frames": int(burdens.sum()),
                "mean_steps": float(steps.mean()),
                "mean_energy": float(np.mean([row["mean_energy"] for row in group])),
                "mean_active_fraction": float(np.mean([row["active_fraction"] for row in group])),
                "mean_wall_seconds": float(np.mean([row["wall_seconds"] for row in group])),
            })
        full_rows = [row for row in rows if row["cell"] == cell["label"] and row["variant"] == "full"]
        if full_rows:
            full_burden = np.concatenate([np.asarray(row["contact_burden"]) for row in full_rows])
            full_steps = np.concatenate([np.asarray(row["steps"]) for row in full_rows])
            for variant_name in cell["variants"]:
                if variant_name == "full":
                    continue
                other_rows = [row for row in rows if row["cell"] == cell["label"] and row["variant"] == variant_name]
                other_burden = np.concatenate([np.asarray(row["contact_burden"]) for row in other_rows])
                other_steps = np.concatenate([np.asarray(row["steps"]) for row in other_rows])
                difference = other_burden - full_burden
                comparisons.append({
                    "cell": cell["label"], "other": variant_name,
                    "other_minus_full_contact_frames": int(difference.sum()),
                    "full_better_episodes": int((difference > 0).sum()),
                    "full_worse_episodes": int((difference < 0).sum()),
                    "signflip_p_for_full_burden_reduction": exact_signflip_p(difference),
                    "full_minus_other_mean_steps": float(full_steps.mean() - other_steps.mean()),
                })
    summary = {
        "protocol_sha256": protocol["protocol_sha256"],
        "pairing_passed": all(row["scene"] and row["fault"] for row in pairing_checks),
        "pairing_checks": pairing_checks,
        "aggregates": aggregates,
        "full_comparisons": comparisons,
        "rows": rows,
        "total_wall_seconds": time.perf_counter() - started_all,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps({
        "pairing_passed": summary["pairing_passed"],
        "aggregates": aggregates,
        "full_comparisons": comparisons,
        "total_wall_seconds": summary["total_wall_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
