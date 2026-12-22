"""Calibrate a near-boundary stress distribution using only the no-tube arm."""

from __future__ import annotations

from dataclasses import replace
import argparse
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
from scripts.run_c3mr_oracle_gate import _episode_outcomes
from scripts.run_physical_learning_probe import digest, write_json
from scripts.run_stronger_controls import load_actor
from scripts.run_task_preserving_benchmark import read, reference_pd_action
from tcfm_mappo.delay_lead_ablation import DelayLeadAblationForkEnvFactory
from tcfm_mappo.heterogeneous_execution import FAULT_CONDITIONS
from tcfm_mappo.predictive_delay_safety import DelayTubeSafetyScenario


PROFILES = {
    "fast_close": {
        "dynamic_start_width_low": 0.44,
        "dynamic_start_width_high": 0.50,
        "dynamic_min_width_low": 0.19,
        "dynamic_min_width_high": 0.23,
        "dynamic_close_start_low": 40,
        "dynamic_close_start_high": 55,
        "dynamic_close_duration": 45,
        "dynamic_hold_duration": 100,
        "dynamic_reopen_duration": 60,
    },
    "narrow_fast": {
        "dynamic_start_width_low": 0.44,
        "dynamic_start_width_high": 0.50,
        "dynamic_min_width_low": 0.17,
        "dynamic_min_width_high": 0.20,
        "dynamic_close_start_low": 40,
        "dynamic_close_start_high": 55,
        "dynamic_close_duration": 45,
        "dynamic_hold_duration": 100,
        "dynamic_reopen_duration": 60,
    },
    "affine_fast": {
        "dynamic_start_width_low": 0.44,
        "dynamic_start_width_high": 0.50,
        "dynamic_min_width_low": 0.18,
        "dynamic_min_width_high": 0.21,
        "dynamic_close_start_low": 35,
        "dynamic_close_start_high": 50,
        "dynamic_close_duration": 40,
        "dynamic_hold_duration": 110,
        "dynamic_reopen_duration": 60,
        "challenge_shift_low": 0.16,
        "challenge_shift_high": 0.24,
        "challenge_angle_low_deg": 8.0,
        "challenge_angle_high_deg": 14.0,
    },
    "affine_rapid": {
        "dynamic_start_width_low": 0.44,
        "dynamic_start_width_high": 0.50,
        "dynamic_min_width_low": 0.17,
        "dynamic_min_width_high": 0.20,
        "dynamic_close_start_low": 35,
        "dynamic_close_start_high": 50,
        "dynamic_close_duration": 30,
        "dynamic_hold_duration": 120,
        "dynamic_reopen_duration": 60,
        "challenge_shift_low": 0.16,
        "challenge_shift_high": 0.24,
        "challenge_angle_low_deg": 8.0,
        "challenge_angle_high_deg": 14.0,
    },
}


def select_profile(rows: list[dict], episodes: int, target_contacts: int = 3) -> dict | None:
    """Select a challenging but task-feasible baseline distribution."""
    eligible = [row for row in rows if row["complete"] >= episodes - 1]
    return min(
        eligible,
        key=lambda row: (
            abs(row["contact_episodes"] - target_contacts),
            -row["complete"],
            row["mean_steps_capped"],
        ),
        default=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results/c3mr_delay_tube_stress_calibration_v1",
    )
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=600)
    parser.add_argument("--scene-seed", type=int, default=762921)
    parser.add_argument("--fault-seed", type=int, default=862921)
    args = parser.parse_args()
    verify_frozen_baseline()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)

    actor_run = ROOT / "results/seed_replication_v1/training/cc_mdfp_seed22"
    actor_protocol = read(actor_run / "protocol.json")
    shared = read(ROOT / "results/stronger_controls_test_v1/protocol.json")
    gains = shared["frozen_selection"]["selected"]["gains"]
    recovery = replace(
        RECOVERY,
        position_gain=float(gains[0]),
        slot_gain=float(gains[1]),
        damping=float(gains[2]),
    )
    write_json(output / "protocol.json", {
        "kind": "c3mr_no_tube_stress_calibration_v1",
        "status": "DEVELOPMENT_ONLY_BASELINE_ARM_ONLY",
        "profiles": PROFILES,
        "selection_rule": (
            "Among profiles completing at least 7/8 episodes, choose the baseline "
            "contact count closest to 3/8; break ties by more completions then fewer steps."
        ),
        "new_method_blinding": "The delay-tube arm is not executed during distribution selection.",
        "episodes": args.episodes,
        "horizon": args.horizon,
        "scene_seed": args.scene_seed,
        "fault_seed": args.fault_seed,
        "actor_sha256": digest(actor_run / "final_actor.pt"),
        "source_sha256": {
            "scripts/run_c3mr_stress_calibration.py": digest(Path(__file__)),
            "src/tcfm_mappo/predictive_delay_safety.py": digest(
                ROOT / "src/tcfm_mappo/predictive_delay_safety.py"
            ),
        },
    })
    experiment = load_actor(
        "cc_mdfp",
        actor_protocol,
        actor_run / "final_actor.pt",
        output / "load_cc_mdfp",
    )
    original_scenario = pilot.TaskPreservingDynamicScenario
    original_query = commitment.commitment_query_release
    original_make_env = pilot.vmas.make_env
    original_dynamic = pilot.DYNAMIC_CONFIG
    rows = []

    def fallback(scenario):
        return reference_pd_action(scenario, pilot.RECOVERY_CONFIG)

    try:
        experiment.policy.eval()
        for name, profile in PROFILES.items():
            pilot.DYNAMIC_CONFIG = dict(profile)
            pilot.TaskPreservingDynamicScenario = lambda reference_mode: DelayTubeSafetyScenario(
                reference_mode,
                "affine",
                fault_condition=FAULT_CONDITIONS["dual_mixed"],
                fault_seed=args.fault_seed,
                fault_horizon=args.horizon,
                lead_scale=0.25,
                delay_tube_scale=0.0,
            )
            factory = DelayLeadAblationForkEnvFactory(original_make_env, "full")
            pilot.vmas.make_env = factory
            commitment.commitment_query_release = (
                lambda policy, env, query, step, **kwargs: instance.instance_saliency_query_release(
                    policy, env, query, step, fallback_action=fallback, **kwargs
                )
            )
            folder = output / name
            folder.mkdir()
            row = pilot.evaluate(
                "commitment_cmr",
                experiment.policy,
                actor_protocol["task"],
                recovery,
                args.scene_seed,
                args.episodes,
                args.horizon,
                folder,
            )
            task_path = next(folder.glob("task_preserving_cmr_commitment_cmr_seed*.npz"))
            outcome = _episode_outcomes(task_path, args.horizon)
            with np.load(task_path, allow_pickle=False) as data:
                complete = data["complete"]
                contact = data["contact"]
            done = complete.any(axis=1)
            first = np.where(done, complete.argmax(axis=1) + 1, args.horizon)
            active = np.arange(args.horizon)[None, :] < first[:, None]
            unsafe = ((contact > 0) & active).any(axis=1)
            rows.append({
                "profile": name,
                **row,
                "complete": int(outcome["done"].sum()),
                "safe_success": int(outcome["safe"].sum()),
                "contact_episodes": int(unsafe.sum()),
                "contact_samples": int(((contact > 0) & active).sum()),
                "mean_steps_capped": float(outcome["steps"].mean()),
                "steps": outcome["steps"].astype(int).tolist(),
            })
    finally:
        pilot.TaskPreservingDynamicScenario = original_scenario
        commitment.commitment_query_release = original_query
        pilot.vmas.make_env = original_make_env
        pilot.DYNAMIC_CONFIG = original_dynamic
        experiment.close()

    summary = {
        "rows": rows,
        "selected": select_profile(rows, args.episodes),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
