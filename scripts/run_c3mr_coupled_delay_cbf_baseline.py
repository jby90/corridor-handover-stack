"""Run the locked coupled robust delayed-CBF baseline on the final cohort."""

from __future__ import annotations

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
from scripts.diagnose_physical_terminal import policy_action as frozen_policy_action
from scripts.evaluate_online_terminal import RECOVERY
from scripts.freeze_task_preserving_v1 import verify as verify_frozen_baseline
from scripts.run_c3mr_contact_mitigation_prospective import exact_signflip_p
from scripts.run_c3mr_dasr_matrix import FAULT_KEYS, PAIRING_KEYS, metrics
from scripts.run_c3mr_stress_calibration import PROFILES
from scripts.run_physical_learning_probe import digest, write_json
from scripts.run_stronger_controls import load_actor
from scripts.run_task_preserving_benchmark import read, reference_pd_action
from tcfm_mappo.delay_lead_ablation import DelayLeadAblationForkEnvFactory
from tcfm_mappo.delay_lead_compensation import lead_compensation_trace
from tcfm_mappo.delay_online_scenario import delay_capacity_trace
from tcfm_mappo.heterogeneous_execution import (
    FAULT_CONDITIONS,
    heterogeneous_execution_trace,
)
from tcfm_mappo.predictive_actuator_barrier import (
    CoupledActuatorBarrierScenario,
    coupled_tube_trace,
)


def verify_protocol(protocol: dict) -> None:
    unsigned = dict(protocol)
    expected = unsigned.pop("protocol_sha256")
    canonical = json.dumps(
        unsigned, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != expected:
        raise RuntimeError("protocol self-hash mismatch")
    for relative, expected_hash in protocol["source_sha256"].items():
        if digest(ROOT / relative) != expected_hash:
            raise RuntimeError(f"locked source changed: {relative}")
    for actor in protocol["actors"]:
        if digest(ROOT / actor["run"] / "final_actor.pt") != actor["actor_sha256"]:
            raise RuntimeError(f"locked actor changed: {actor['label']}")


def load_pairing(task_path: Path, execution_path: Path) -> tuple[dict, dict]:
    with np.load(task_path, allow_pickle=False) as data:
        scene = {key: data[key].copy() for key in PAIRING_KEYS}
    with np.load(execution_path, allow_pickle=False) as data:
        fault = {key: data[key].copy() for key in FAULT_KEYS}
    return scene, fault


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
        RECOVERY,
        position_gain=float(gains[0]),
        slot_gain=float(gains[1]),
        damping=float(gains[2]),
    )
    evaluation = protocol["evaluation"]
    condition = FAULT_CONDITIONS[evaluation["condition"]]
    candidate_root = ROOT / protocol["candidate_root"]
    original_scenario = pilot.TaskPreservingDynamicScenario
    original_query = commitment.commitment_query_release
    original_make_env = pilot.vmas.make_env
    original_dynamic = pilot.DYNAMIC_CONFIG
    original_policy = pilot.policy_action
    rows = []
    pairing = []
    comparisons = []
    started_all = time.perf_counter()

    def fallback(scenario):
        return reference_pd_action(scenario, pilot.RECOVERY_CONFIG)

    try:
        for actor_spec in protocol["actors"]:
            pilot.TaskPreservingDynamicScenario = original_scenario
            commitment.commitment_query_release = original_query
            pilot.vmas.make_env = original_make_env
            pilot.DYNAMIC_CONFIG = original_dynamic
            pilot.policy_action = original_policy
            actor_run = ROOT / actor_spec["run"]
            actor_protocol = copy.deepcopy(read(actor_run / "protocol.json"))
            experiment = load_actor(
                "cc_mdfp",
                actor_protocol,
                actor_run / "final_actor.pt",
                output / f"load_{actor_spec['label']}",
            )
            candidate_folder = candidate_root / actor_spec["label"] / "proposed"
            candidate_task = next(candidate_folder.glob("task_preserving*.npz"))
            candidate_execution = candidate_folder / "heterogeneous_execution.npz"
            candidate_scene, candidate_fault = load_pairing(
                candidate_task, candidate_execution
            )
            candidate = metrics(candidate_task, int(evaluation["horizon"]))
            try:
                experiment.policy.eval()
                pilot.DYNAMIC_CONFIG = dict(PROFILES[evaluation["stress_profile"]])
                pilot.TaskPreservingDynamicScenario = lambda reference_mode: CoupledActuatorBarrierScenario(
                    reference_mode,
                    "affine",
                    fault_condition=condition,
                    fault_seed=int(evaluation["fault_seed"]),
                    fault_horizon=int(evaluation["horizon"]),
                    lead_scale=float(evaluation["lead_scale"]),
                    delay_tube_scale=float(evaluation["delay_tube_scale"]),
                    delay_tube_max_extra=float(evaluation["delay_tube_max_extra"]),
                    delay_tube_disturbance_bound=float(
                        evaluation["delay_tube_disturbance_bound"]
                    ),
                    pair_tube_max_extra=float(evaluation["pair_tube_max_extra"]),
                )
                factory = DelayLeadAblationForkEnvFactory(original_make_env, "full")
                pilot.vmas.make_env = factory
                pilot.policy_action = frozen_policy_action
                commitment.commitment_query_release = (
                    lambda policy, env, query, step, **kwargs:
                    instance.instance_saliency_query_release(
                        policy,
                        env,
                        query,
                        step,
                        fallback_action=fallback,
                        **kwargs,
                    )
                )
                folder = output / actor_spec["label"] / "coupled_delay_cbf"
                folder.mkdir(parents=True)
                run_started = time.perf_counter()
                base_row = pilot.evaluate(
                    "commitment_cmr",
                    experiment.policy,
                    actor_protocol["task"],
                    recovery,
                    int(evaluation["scene_seed"]),
                    int(evaluation["episodes_per_actor"]),
                    int(evaluation["horizon"]),
                    folder,
                )
                wall_seconds = time.perf_counter() - run_started
                scenario = factory.instances[0]._base_env.scenario
                task_path = next(folder.glob("task_preserving*.npz"))
                trace_specs = {
                    "coupled_tube.npz": coupled_tube_trace(scenario),
                    "delay_capacity.npz": delay_capacity_trace(scenario),
                    "heterogeneous_execution.npz": heterogeneous_execution_trace(scenario),
                    "lead_compensation.npz": lead_compensation_trace(scenario),
                }
                trace_hashes = {}
                for filename, values in trace_specs.items():
                    path = folder / filename
                    np.savez_compressed(
                        path,
                        **{key: value.cpu().numpy() for key, value in values.items()},
                    )
                    trace_hashes[f"{path.stem}_sha256"] = digest(path)
                scene, fault = load_pairing(
                    task_path, folder / "heterogeneous_execution.npz"
                )
                scene_equal = all(
                    np.array_equal(candidate_scene[key], scene[key])
                    for key in PAIRING_KEYS
                )
                fault_equal = all(
                    np.array_equal(candidate_fault[key], fault[key])
                    for key in FAULT_KEYS
                )
                if not scene_equal or not fault_equal:
                    raise RuntimeError(f"pairing failed: {actor_spec['label']}")
                pairing.append({
                    "actor": actor_spec["label"],
                    "scene": scene_equal,
                    "fault": fault_equal,
                })
                outcome = metrics(task_path, int(evaluation["horizon"]))
                with np.load(task_path, allow_pickle=False) as task_data:
                    done = task_data["complete"].any(axis=1)
                    first = np.where(
                        done,
                        task_data["complete"].argmax(axis=1) + 1,
                        int(evaluation["horizon"]),
                    )
                    active = np.arange(int(evaluation["horizon"]))[None, :] < first[:, None]
                    mean_residual = float(task_data["safety_residual"][active].mean())
                    max_residual = float(task_data["safety_residual"].max())
                row = {
                    **base_row,
                    "actor": actor_spec["label"],
                    "complete": int(outcome["done"].sum()),
                    "safe_success": int(outcome["safe"].sum()),
                    "contact_episodes": int((outcome["burden"] > 0).sum()),
                    "contact_frames": int(outcome["burden"].sum()),
                    "mean_steps": float(outcome["steps"].mean()),
                    "mean_energy": float(outcome["energy"].mean()),
                    "mean_cbf_residual": mean_residual,
                    "max_cbf_residual": max_residual,
                    "contact_burden": outcome["burden"].tolist(),
                    "steps": outcome["steps"].tolist(),
                    "wall_seconds": wall_seconds,
                    "task_sha256": digest(task_path),
                    **trace_hashes,
                }
                rows.append(row)
                difference = outcome["burden"] - candidate["burden"]
                comparisons.append({
                    "actor": actor_spec["label"],
                    "candidate_minus_baseline_complete": int(
                        candidate["done"].sum() - outcome["done"].sum()
                    ),
                    "candidate_minus_baseline_safe": int(
                        candidate["safe"].sum() - outcome["safe"].sum()
                    ),
                    "baseline_minus_candidate_contact_frames": int(difference.sum()),
                    "candidate_better_episodes": int((difference > 0).sum()),
                    "candidate_worse_episodes": int((difference < 0).sum()),
                    "signflip_p_for_candidate_burden_reduction": exact_signflip_p(difference),
                    "candidate_minus_baseline_mean_steps": float(
                        candidate["steps"].mean() - outcome["steps"].mean()
                    ),
                })
            finally:
                experiment.close()
    finally:
        pilot.TaskPreservingDynamicScenario = original_scenario
        commitment.commitment_query_release = original_query
        pilot.vmas.make_env = original_make_env
        pilot.DYNAMIC_CONFIG = original_dynamic
        pilot.policy_action = original_policy

    burdens = np.concatenate([
        np.asarray(row["contact_burden"], dtype=np.int64) for row in rows
    ])
    steps = np.concatenate([
        np.asarray(row["steps"], dtype=np.int64) for row in rows
    ])
    candidate_burdens = []
    candidate_steps = []
    candidate_done = []
    candidate_safe = []
    for actor_spec in protocol["actors"]:
        task_path = next(
            (candidate_root / actor_spec["label"] / "proposed")
            .glob("task_preserving*.npz")
        )
        outcome = metrics(task_path, int(evaluation["horizon"]))
        candidate_burdens.append(outcome["burden"])
        candidate_steps.append(outcome["steps"])
        candidate_done.append(outcome["done"])
        candidate_safe.append(outcome["safe"])
    candidate_burdens = np.concatenate(candidate_burdens)
    candidate_steps = np.concatenate(candidate_steps)
    difference = burdens - candidate_burdens
    aggregate = {
        "arm": "coupled_delay_cbf",
        "episodes": int(burdens.size),
        "complete": sum(row["complete"] for row in rows),
        "safe_success": sum(row["safe_success"] for row in rows),
        "contact_episodes": int((burdens > 0).sum()),
        "contact_frames": int(burdens.sum()),
        "mean_steps": float(steps.mean()),
        "mean_energy": float(np.mean([row["mean_energy"] for row in rows])),
        "mean_cbf_residual": float(np.mean([row["mean_cbf_residual"] for row in rows])),
        "max_cbf_residual": float(max(row["max_cbf_residual"] for row in rows)),
    }
    pooled_comparison = {
        "candidate_complete": int(np.concatenate(candidate_done).sum()),
        "baseline_complete": aggregate["complete"],
        "candidate_safe": int(np.concatenate(candidate_safe).sum()),
        "baseline_safe": aggregate["safe_success"],
        "baseline_minus_candidate_contact_frames": int(difference.sum()),
        "candidate_better_episodes": int((difference > 0).sum()),
        "candidate_worse_episodes": int((difference < 0).sum()),
        "signflip_p_for_candidate_burden_reduction": exact_signflip_p(difference),
        "candidate_minus_baseline_mean_steps": float(
            candidate_steps.mean() - steps.mean()
        ),
    }
    summary = {
        "protocol_sha256": protocol["protocol_sha256"],
        "pairing_passed": all(row["scene"] and row["fault"] for row in pairing),
        "pairing": pairing,
        "aggregate": aggregate,
        "per_actor_comparisons": comparisons,
        "pooled_comparison": pooled_comparison,
        "rows": rows,
        "total_wall_seconds": time.perf_counter() - started_all,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps({
        "pairing_passed": summary["pairing_passed"],
        "aggregate": aggregate,
        "pooled_comparison": pooled_comparison,
        "total_wall_seconds": summary["total_wall_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
