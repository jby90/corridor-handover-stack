"""Prospective paired test of policy-preserving contact mitigation."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts import cmr_commitment_search as commitment
from scripts import cmr_instance_saliency as instance
from scripts import run_task_preserving_cmr_pilot as pilot
from scripts.component_recovery_control import decode
from scripts.counterfactual_mode_release import encode_preserving_actor
from scripts.diagnose_physical_terminal import policy_action as frozen_policy_action
from scripts.evaluate_online_terminal import RECOVERY
from scripts.freeze_task_preserving_v1 import verify as verify_frozen_baseline
from scripts.run_c3mr_oracle_gate import _episode_outcomes
from scripts.run_c3mr_stress_calibration import PROFILES
from scripts.run_physical_learning_probe import digest, write_json
from scripts.run_stronger_controls import load_actor
from scripts.run_task_preserving_benchmark import read, reference_pd_action
from tcfm_mappo.delay_lead_ablation import DelayLeadAblationForkEnvFactory
from tcfm_mappo.heterogeneous_execution import (
    FAULT_CONDITIONS,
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


def exact_signflip_p(differences: np.ndarray) -> float:
    """Exact one-sided randomization p for a positive paired total reduction."""
    values = np.abs(np.asarray(differences, dtype=np.int64))
    values = values[values != 0]
    if values.size == 0:
        return 1.0
    observed = int(np.asarray(differences, dtype=np.int64).sum())
    distribution = Counter({0: 1})
    for value in values.tolist():
        updated = Counter()
        for total, count in distribution.items():
            updated[total + value] += count
            updated[total - value] += count
        distribution = updated
    return sum(count for total, count in distribution.items() if total >= observed) / 2 ** len(values)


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


class ResidualPolicyAction:
    def __init__(self, trigger, separation) -> None:
        self.trigger_config = RiskSupervisorConfig(**trigger)
        self.separation = separation
        self.triggers: dict[int, HystereticRiskTrigger] = {}
        self.traces: dict[int, list[dict[str, torch.Tensor]]] = {}

    def __call__(self, policy, observations, scenario):
        actor = frozen_policy_action(policy, observations, scenario)
        positions = torch.stack([agent.state.pos for agent in scenario.world.agents], 1)
        velocities = torch.stack([agent.state.vel for agent in scenario.world.agents], 1)
        horizon = delay_aware_horizon(
            scenario.capacity_delay, scenario.capacity_identified,
            dt=float(scenario.world.dt),
        )
        risk, minimum = geometric_risk(
            positions, velocities, horizon,
            pair_threshold=self.trigger_config.pair_threshold,
        )
        key = id(scenario)
        if key not in self.triggers:
            self.triggers[key] = HystereticRiskTrigger(
                scenario.world.batch_dim, self.trigger_config, scenario.world.device
            )
            self.traces[key] = []
        active = self.triggers[key].update(risk, scenario.stage)
        residual = pair_separation_force(positions, velocities, **self.separation)
        actor_world = decode(actor, scenario.corridor_direction)
        candidate = encode_preserving_actor(
            (actor_world + residual).clamp(-1, 1), scenario.corridor_direction, actor
        )
        self.traces[key].append({
            "risk": risk.detach().clone(),
            "active": active.detach().clone(),
            "minimum_predicted_pair_distance": minimum.detach().clone(),
            "horizon": horizon.detach().clone(),
            "residual_squared": residual.square().sum((1, 2)).detach().clone(),
            "centroid_residual": residual.sum(1).detach().clone(),
        })
        return torch.where(active[:, None, None], candidate, actor)

    def trace(self, scenario):
        rows = self.traces[id(scenario)]
        return {
            key: torch.stack([row[key] for row in rows], 1)
            for key in rows[0]
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol", type=Path,
        default=ROOT / "results/c3mr_contact_mitigation_protocol_v1/protocol.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/c3mr_contact_mitigation_prospective_v1",
    )
    args = parser.parse_args()
    verify_frozen_baseline()
    protocol = read(args.protocol.resolve())
    verify_protocol(protocol)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    write_json(output / "protocol_copy.json", protocol)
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
    burdens = {"baseline": [], "proposed": []}
    safe_outcomes = {"baseline": [], "proposed": []}
    try:
        for actor_spec in protocol["actors"]:
            pilot.TaskPreservingDynamicScenario = original_scenario
            commitment.commitment_query_release = original_query
            pilot.vmas.make_env = original_make_env
            pilot.DYNAMIC_CONFIG = original_dynamic
            pilot.policy_action = original_policy
            actor_run = ROOT / actor_spec["run"]
            actor_protocol = read(actor_run / "protocol.json")
            experiment = load_actor(
                "cc_mdfp", actor_protocol, actor_run / "final_actor.pt",
                output / f"load_{actor_spec['label']}",
            )
            experiment.policy.eval()
            try:
                pair_data = {}
                for arm in ("baseline", "proposed"):
                    folder = output / actor_spec["label"] / arm
                    folder.mkdir(parents=True)
                    factory = DelayLeadAblationForkEnvFactory(original_make_env, "full")
                    residual_policy = (
                        ResidualPolicyAction(
                            protocol["method"]["trigger"],
                            protocol["method"]["separation"],
                        ) if arm == "proposed" else None
                    )
                    pilot.DYNAMIC_CONFIG = dict(PROFILES[protocol["stress_profile"]])
                    pilot.TaskPreservingDynamicScenario = lambda reference_mode: DelayTubeSafetyScenario(
                        reference_mode, "affine",
                        fault_condition=FAULT_CONDITIONS[protocol["condition"]],
                        fault_seed=protocol["fault_seed"],
                        fault_horizon=protocol["horizon"],
                        lead_scale=protocol["lead_scale"], delay_tube_scale=0.0,
                    )
                    pilot.vmas.make_env = factory
                    pilot.policy_action = residual_policy or frozen_policy_action
                    commitment.commitment_query_release = (
                        lambda policy, env, query, step, **kwargs:
                        instance.instance_saliency_query_release(
                            policy, env, query, step,
                            fallback_action=lambda scenario: reference_pd_action(
                                scenario, pilot.RECOVERY_CONFIG
                            ), **kwargs,
                        )
                    )
                    row = pilot.evaluate(
                        "commitment_cmr", experiment.policy, actor_protocol["task"],
                        recovery, protocol["scene_seed"],
                        protocol["episodes_per_actor"], protocol["horizon"], folder,
                    )
                    task_path = next(folder.glob("task_preserving*.npz"))
                    scenario = factory.instances[0]._base_env.scenario
                    execution_path = folder / "heterogeneous_execution.npz"
                    np.savez_compressed(
                        execution_path,
                        **{k: v.cpu().numpy() for k, v in heterogeneous_execution_trace(scenario).items()},
                    )
                    residual_path = None
                    if residual_policy is not None:
                        trace = residual_policy.trace(scenario)
                        residual_path = folder / "safety_residual.npz"
                        np.savez_compressed(
                            residual_path,
                            **{k: v.cpu().numpy() for k, v in trace.items()},
                        )
                    with np.load(task_path, allow_pickle=False) as data:
                        complete = data["complete"]
                        contact = data["contact"]
                        pair_data[arm] = {key: data[key].copy() for key in PAIRING_KEYS}
                    outcome = _episode_outcomes(task_path, protocol["horizon"])
                    done = complete.any(1)
                    first = np.where(done, complete.argmax(1) + 1, protocol["horizon"])
                    active_steps = np.arange(protocol["horizon"])[None, :] < first[:, None]
                    burden = ((contact > 0) & active_steps).sum(1).astype(int)
                    burdens[arm].append(burden)
                    safe_outcomes[arm].append(outcome["safe"].astype(bool))
                    row.update({
                        "actor": actor_spec["label"], "arm": arm,
                        "safe_success": int(outcome["safe"].sum()),
                        "complete": int(outcome["done"].sum()),
                        "contact_episodes": int((burden > 0).sum()),
                        "contact_samples": int(burden.sum()),
                        "contact_burden": burden.tolist(),
                        "steps": outcome["steps"].astype(int).tolist(),
                        "task_trace_sha256": digest(task_path),
                        "execution_trace_sha256": digest(execution_path),
                        "residual_trace_sha256": digest(residual_path) if residual_path else None,
                    })
                    rows.append(row)
                if not all(
                    np.array_equal(pair_data["baseline"][key], pair_data["proposed"][key])
                    for key in PAIRING_KEYS
                ):
                    raise RuntimeError(f"scene pairing failed for {actor_spec['label']}")
                with np.load(
                    output / actor_spec["label"] / "baseline/heterogeneous_execution.npz",
                    allow_pickle=False,
                ) as left, np.load(
                    output / actor_spec["label"] / "proposed/heterogeneous_execution.npz",
                    allow_pickle=False,
                ) as right:
                    if not all(
                        np.array_equal(left[key], right[key])
                        for key in ("gains", "delays", "held", "noise")
                    ):
                        raise RuntimeError(f"fault pairing failed for {actor_spec['label']}")
            finally:
                experiment.close()
    finally:
        pilot.TaskPreservingDynamicScenario = original_scenario
        commitment.commitment_query_release = original_query
        pilot.vmas.make_env = original_make_env
        pilot.DYNAMIC_CONFIG = original_dynamic
        pilot.policy_action = original_policy

    baseline_burden = np.concatenate(burdens["baseline"])
    proposed_burden = np.concatenate(burdens["proposed"])
    difference = baseline_burden - proposed_burden
    aggregate = {}
    for arm in ("baseline", "proposed"):
        arm_rows = [row for row in rows if row["arm"] == arm]
        aggregate[arm] = {
            "episodes": sum(row["episodes"] for row in arm_rows),
            "complete": sum(row["complete"] for row in arm_rows),
            "safe_success": sum(row["safe_success"] for row in arm_rows),
            "contact_episodes": sum(row["contact_episodes"] for row in arm_rows),
            "contact_samples": sum(row["contact_samples"] for row in arm_rows),
            "mean_steps_capped": float(np.mean([s for row in arm_rows for s in row["steps"]])),
        }
    reduction = 100 * (
        1 - aggregate["proposed"]["contact_samples"]
        / max(aggregate["baseline"]["contact_samples"], 1)
    )
    p_value = exact_signflip_p(difference)
    step_penalty = 100 * (
        aggregate["proposed"]["mean_steps_capped"]
        / aggregate["baseline"]["mean_steps_capped"] - 1
    )
    gates = {
        "informative_baseline": aggregate["baseline"]["contact_samples"] >= 30,
        "completion_noninferiority": aggregate["proposed"]["complete"] >= aggregate["baseline"]["complete"],
        "contact_incidence_noninferiority": aggregate["proposed"]["contact_episodes"] <= aggregate["baseline"]["contact_episodes"],
        "burden_reduction": reduction >= 50.0,
        "burden_significance": p_value < 0.05,
        "efficiency": step_penalty <= 10.0,
    }
    summary = {
        "protocol_sha256": protocol["protocol_sha256"],
        "rows": rows,
        "aggregate": aggregate,
        "paired_contact_burden": {
            "improved_episodes": int((difference > 0).sum()),
            "worsened_episodes": int((difference < 0).sum()),
            "unchanged_episodes": int((difference == 0).sum()),
            "total_frame_reduction": int(difference.sum()),
            "reduction_percent": reduction,
            "exact_one_sided_signflip_p": p_value,
        },
        "step_penalty_percent": step_penalty,
        "gates": gates,
        "primary_gate_passed": all(gates.values()),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
