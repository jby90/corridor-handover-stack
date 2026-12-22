"""Causal oracle gate for robot-specific post-CBF execution capacity."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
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
from scripts.evaluate_online_terminal import RECOVERY
from scripts.freeze_task_preserving_v1 import verify as verify_frozen_baseline
from scripts.run_physical_learning_probe import digest, write_json
from scripts.run_stronger_controls import load_actor
from scripts.run_task_preserving_benchmark import read, reference_pd_action
from tcfm_mappo.asymmetric_execution import (
    CounterfactualFaultEnvFactory,
    FORK_MODES,
    PostCBFAsymmetricScenario,
    post_cbf_execution_trace,
    robot_gain_matrix,
)
from tcfm_mappo.capacity_allocation import capacity_splice_by_code


ARMS = FORK_MODES


def _episode_outcomes(path: Path, horizon: int) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        complete = data["complete"]
        contact = data["contact"]
        initial_contact = data["initial_contacts"] > 0
    done = complete.any(1)
    first = np.where(done, complete.argmax(1) + 1, horizon)
    active = np.arange(horizon)[None] < first[:, None]
    unsafe = ((contact > 0) & active).any(1) | initial_contact
    return {"done": done, "safe": done & ~unsafe, "steps": first}


def _event_map(path: Path) -> dict[tuple[int, int], int]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return {
        (int(row["step"]), int(row["episode"])): int(row["selected_code"])
        for row in rows
    }


def paired_comparison(output: Path, horizon: int) -> dict:
    outcomes = {}
    events = {}
    for arm in ARMS:
        label = f"task_preserving_cmr_commitment_cmr_seed"
        trace = next((output / arm).glob(f"{label}*.npz"))
        event_path = next((output / arm).glob(f"{label}*_events.json"))
        outcomes[arm] = _episode_outcomes(trace, horizon)
        events[arm] = _event_map(event_path)

    base = outcomes["nominal"]
    comparisons = {}
    for arm in ("oracle", "permuted"):
        current = outcomes[arm]
        common = sorted(set(events["nominal"]) & set(events[arm]))
        disagreement = sum(events["nominal"][key] != events[arm][key] for key in common)
        comparisons[arm] = {
            "safe_success_delta": int(current["safe"].sum() - base["safe"].sum()),
            "completion_delta": int(current["done"].sum() - base["done"].sum()),
            "mean_steps_delta": float(current["steps"].mean() - base["steps"].mean()),
            "paired_steps_improved": int((current["steps"] < base["steps"]).sum()),
            "paired_steps_worsened": int((current["steps"] > base["steps"]).sum()),
            "common_query_events": len(common),
            "selected_code_disagreements": disagreement,
            "selected_code_disagreement_fraction": (
                float(disagreement / len(common)) if common else 0.0
            ),
        }
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--actor-run",
        type=Path,
        default=ROOT / "results/seed_replication_v1/training/cc_mdfp_seed22",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--scene-seed", type=int, default=731001)
    parser.add_argument("--horizon", type=int, default=pilot.HORIZON)
    parser.add_argument("--failed-gain", type=float, default=0.25)
    parser.add_argument("--identity-offset", type=int, default=0)
    parser.add_argument("--fault-onset-step", type=int, default=0)
    args = parser.parse_args()
    if min(args.episodes, args.horizon) < 1:
        raise ValueError("episodes and horizon must be positive")
    verify_frozen_baseline()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)

    actor_run = args.actor_run.resolve()
    actor_path = actor_run / "final_actor.pt"
    actor_protocol = read(actor_run / "protocol.json")
    shared = read(ROOT / "results/stronger_controls_test_v1/protocol.json")
    gains = shared["frozen_selection"]["selected"]["gains"]
    recovery = replace(
        RECOVERY,
        position_gain=float(gains[0]),
        slot_gain=float(gains[1]),
        damping=float(gains[2]),
    )
    sources = (
        Path(__file__).resolve(),
        ROOT / "src/tcfm_mappo/asymmetric_execution.py",
        ROOT / "src/tcfm_mappo/capacity_allocation.py",
        ROOT / "scripts/cmr_instance_saliency.py",
        ROOT / "scripts/counterfactual_mode_release.py",
        ROOT / "scripts/run_task_preserving_cmr_pilot.py",
    )
    protocol = {
        "kind": "c3mr_robot_identity_oracle_gate_development_v1",
        "arms": list(ARMS),
        "episodes": args.episodes,
        "scene_seed": args.scene_seed,
        "horizon": args.horizon,
        "failed_gain": args.failed_gain,
        "identity_offset": args.identity_offset,
        "fault_onset_step": args.fault_onset_step,
        "actor_sha256": digest(actor_path),
        "recovery": asdict(recovery),
        "real_execution": (
            "One balanced rotating robot identity per episode receives the declared "
            "gain after the unchanged CBF and before VMAS integration."
        ),
        "counterfactual_arms": {
            "nominal": "Deep-copied branches disable the post-CBF fault.",
            "oracle": "Deep-copied branches receive the exact real robot gain identities.",
            "permuted": "Deep-copied branches receive the same gain multiset rolled to wrong identities.",
        },
        "decision_rule": (
            "All arms use the same Instance-SC saliency cascade and commitment selector. "
            "Oracle and permuted arms additionally use the same analytic capacity-weighted "
            "allocation in both imagined and real recovery actions; only the mapping from "
            "capacity to robot identity differs."
        ),
        "gate": (
            "Advance to online capacity estimation only if oracle changes selected masks "
            "and improves safe success or paired completion time over nominal, while "
            "identity permutation weakens the benefit."
        ),
        "scope": "Mechanism-development positive/negative-control gate; not confirmatory evidence.",
        "source_sha256": {
            str(path.relative_to(ROOT)).replace("\\", "/"): digest(path)
            for path in sources
        },
    }
    write_json(output / "protocol.json", protocol)

    experiment = load_actor(
        "cc_mdfp", actor_protocol, actor_path, output / "load_cc_mdfp"
    )
    original_scenario = pilot.TaskPreservingDynamicScenario
    original_query = commitment.commitment_query_release
    original_make_env = pilot.vmas.make_env
    original_pilot_splice = pilot.splice_by_code
    original_branch_splice = instance.splice_by_code
    rows = []

    def fallback(scenario):
        return reference_pd_action(scenario, pilot.RECOVERY_CONFIG)

    try:
        experiment.policy.eval()
        for arm in ARMS:
            allocation_gains = robot_gain_matrix(
                args.episodes,
                int(actor_protocol["task"]["n_agents"]),
                args.failed_gain,
                identity_offset=args.identity_offset,
            )
            if arm == "permuted":
                allocation_gains = allocation_gains.roll(1, dims=1)

            def allocate(actor_force, target_force, positions, direction, codes):
                if arm == "nominal":
                    return original_pilot_splice(
                        actor_force, target_force, positions, direction, codes
                    )
                return capacity_splice_by_code(
                    actor_force,
                    target_force,
                    positions,
                    direction,
                    codes,
                    allocation_gains.to(actor_force.device),
                )

            pilot.TaskPreservingDynamicScenario = lambda reference_mode: PostCBFAsymmetricScenario(
                reference_mode,
                "affine",
                failed_gain=args.failed_gain,
                identity_offset=args.identity_offset,
                fault_onset_step=args.fault_onset_step,
            )
            factory = CounterfactualFaultEnvFactory(original_make_env, arm)
            pilot.vmas.make_env = factory
            pilot.splice_by_code = allocate
            instance.splice_by_code = allocate
            commitment.commitment_query_release = (
                lambda policy, env, query, step, **kwargs: instance.instance_saliency_query_release(
                    policy,
                    env,
                    query,
                    step,
                    fallback_action=fallback,
                    **kwargs,
                )
            )
            arm_output = output / arm
            arm_output.mkdir()
            row = pilot.evaluate(
                "commitment_cmr",
                experiment.policy,
                actor_protocol["task"],
                recovery,
                args.scene_seed,
                args.episodes,
                args.horizon,
                arm_output,
            )
            if len(factory.instances) != 1:
                raise AssertionError("expected one real environment per arm")
            scenario = factory.instances[0]._base_env.scenario
            execution = post_cbf_execution_trace(scenario)
            expected = execution["intended"] * execution["gains"][..., None]
            torch.testing.assert_close(execution["delivered"], expected)
            sidecar = arm_output / "post_cbf_execution.npz"
            np.savez_compressed(
                sidecar, **{key: value.cpu().numpy() for key, value in execution.items()}
            )
            rows.append({"arm": arm, **row, "post_cbf_trace_sha256": digest(sidecar)})
    finally:
        pilot.TaskPreservingDynamicScenario = original_scenario
        commitment.commitment_query_release = original_query
        pilot.vmas.make_env = original_make_env
        pilot.splice_by_code = original_pilot_splice
        instance.splice_by_code = original_branch_splice
        experiment.close()

    gain_tables = []
    initial_positions = []
    for arm in ARMS:
        with np.load(output / arm / "post_cbf_execution.npz") as data:
            gain_tables.append(data["gains"])
        trace = next((output / arm).glob("task_preserving_cmr_commitment_cmr_seed*.npz"))
        with np.load(trace) as data:
            initial_positions.append(data["initial_positions"])
    if not all(np.array_equal(gain_tables[0], table) for table in gain_tables[1:]):
        raise AssertionError("real fault schedules differ across paired arms")
    if not all(np.array_equal(initial_positions[0], item) for item in initial_positions[1:]):
        raise AssertionError("initial scenes differ across paired arms")

    summary = {
        "rows": rows,
        "paired_real_fault_schedule": True,
        "paired_initial_scenes": True,
        "comparisons_vs_nominal": paired_comparison(output, args.horizon),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
