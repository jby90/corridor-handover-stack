"""Standalone verifier for all machine-readable benchmark CSV/JSON datasets in `data/`.

Recomputes and verifies suite-level safe completions, handover fallback counts,
paired mission-step differences, stage-level wall-clock breakdowns, and solver
telemetry across:
  1. Development suite (`b0`--`b3`, 24 scenes x 3 core arms)
  2. Precommitted unseen-seed holdout suite (`u0`--`u3`, 24 scenes x 3 core arms)
  3. 14-arm baseline and component/handover ablation suite on frozen `u0`--`u3` scenes
  4. Precommitted zero-retuning asymmetric offset narrow-corridor suite (`a0`--`a3`, 24 scenes x 5 arms)
  5. Counterbalanced 3x3 `b3` repeated timing audit
  6. 44-run follow-up downstream-interface, 2x2 handover-factorial, and schedule-sensitivity suite

Runs in <1 second using only the Python standard library and NumPy.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
CKPT_DIR = REPO_ROOT / "checkpoints"


def load_csv(name: str) -> list[dict[str, str]]:
    with (DATA_DIR / name).open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    # 1. Verify checkpoint SHA-256 digests
    actor_sha = hashlib.sha256((CKPT_DIR / "actor_seed22/final_actor.pt").read_bytes()).hexdigest()
    pgnn_sha = hashlib.sha256((CKPT_DIR / "passage_gnn/8e2d2_4899.pt").read_bytes()).hexdigest()
    assert actor_sha.startswith("6e66f161f7dd9e93"), f"Unexpected actor_seed22 digest: {actor_sha}"
    assert pgnn_sha.startswith("234c299087c098fa"), f"Unexpected Passage-GNN digest: {pgnn_sha}"

    # 2. Development suite (b0..b3) & Unseen holdout suite (u0..u3)
    dev_rows = load_csv("dev_24scenes_episode_summary.csv")
    uns_rows = load_csv("unseen_24scenes_episode_summary.csv")
    timing_rows = load_csv("stage_timing_and_b3_audit_summary.csv")
    assert len(dev_rows) == 72 and len(uns_rows) == 72 and len(timing_rows) == 36

    dev_fb = {
        arm: sum(int(r["bridge_h20_triggered"]) for r in dev_rows if r["arm"] == arm)
        for arm in ("point_proj", "v3_ungated", "v3_b_exit_base")
    }
    uns_fb = {
        arm: sum(int(r["bridge_h20_triggered"]) for r in uns_rows if r["arm"] == arm)
        for arm in ("point_proj", "v3_ungated", "v3_b_exit_base")
    }
    assert dev_fb == {"point_proj": 0, "v3_ungated": 7, "v3_b_exit_base": 0}, dev_fb
    assert uns_fb == {"point_proj": 0, "v3_ungated": 6, "v3_b_exit_base": 0}, uns_fb

    uns_mean_c = {
        arm: round(float(np.mean([int(r["C_step"]) for r in uns_rows if r["arm"] == arm])), 2)
        for arm in ("point_proj", "v3_ungated", "v3_b_exit_base")
    }
    assert uns_mean_c == {"point_proj": 302.71, "v3_ungated": 300.67, "v3_b_exit_base": 295.88}, uns_mean_c

    uns_timing = [r for r in timing_rows if r["dataset_group"] == "unseen_24"]
    assert len(uns_timing) == 12
    bridge_raw = {
        arm: sum(float(r["bridge_total_s"]) for r in uns_timing if r["arm"] == arm)
        for arm in ("point_proj", "v3_ungated", "v3_b_exit_base")
    }
    elapsed_raw = {
        arm: sum(float(r["internal_elapsed_s"]) for r in uns_timing if r["arm"] == arm)
        for arm in ("point_proj", "v3_ungated", "v3_b_exit_base")
    }
    assert round(bridge_raw["v3_ungated"] - bridge_raw["v3_b_exit_base"], 2) == 415.53
    assert round(elapsed_raw["v3_ungated"] - elapsed_raw["v3_b_exit_base"], 2) == 410.24
    assert {k: round(v, 2) for k, v in elapsed_raw.items()} == {
        "point_proj": 832.38,
        "v3_ungated": 1405.16,
        "v3_b_exit_base": 994.93,
    }

    # 3. 14-arm benchmark on frozen u0..u3 scenes
    b14_rows = load_csv("unseen_24scenes_14arms_full_benchmark.csv")
    fig5_rows = {r["arm"]: r for r in load_csv("fig5_baselines_and_ablations.csv")}
    assert len(b14_rows) == 336 and len(fig5_rows) == 14

    pd_pp = [r for r in b14_rows if r["arm"] == "pd_point_proj"]
    assert len(pd_pp) == 24 and sum(int(r["safe_completed_ABC"]) for r in pd_pp) == 24
    deltas_vs_pd = [int(r["delta_C_gate_minus_arm"]) for r in pd_pp]
    assert all(d < 0 for d in deltas_vs_pd)
    assert round(float(np.mean(deltas_vs_pd)), 2) == -95.67
    assert round(float(fig5_rows["pd_point_proj"]["internal_elapsed_s"]), 2) == 194.14

    # 4. Asymmetric offset narrow-corridor suite (a0..a3, 24 scenes x 5 arms)
    asym_rows = load_csv("asymmetric_24scenes_5arms_summary.csv")
    asym_timing = load_csv("asymmetric_20runs_batch_timing_and_solver_summary.csv")
    assert len(asym_rows) == 120 and len(asym_timing) == 20

    asym_safe = {
        arm: sum(int(r["safe_completed"]) for r in asym_rows if r["arm"] == arm)
        for arm in ("pd_cbf_only", "pd_point_proj", "point_proj", "v3_ungated", "v3_b_exit_base")
    }
    assert asym_safe == {
        "pd_cbf_only": 8,
        "pd_point_proj": 11,
        "point_proj": 19,
        "v3_ungated": 24,
        "v3_b_exit_base": 24,
    }, asym_safe

    gate_asym = [r for r in asym_rows if r["arm"] == "v3_b_exit_base"]
    ung_asym = [r for r in asym_rows if r["arm"] == "v3_ungated"]
    assert sum(int(r["bridge_attempted"]) for r in ung_asym) == 19
    assert sum(int(r["bridge_attempted"]) for r in gate_asym) == 12
    assert sum(int(r["bridge_h20_triggered"]) for r in ung_asym) == 0
    assert sum(int(r["bridge_h20_triggered"]) for r in gate_asym) == 0
    assert round(float(np.mean([int(r["delta_C_arm_minus_v3_ungated"]) for r in gate_asym])), 2) == 23.92

    # 5. Follow-up 44-run interface, 2x2 handover-factorial, and schedule-sensitivity suite
    sens_sum = {(r["suite"], r["arm"]): r for r in load_csv("interface_and_schedule_sensitivity_summary.csv")}
    sens_eps = load_csv("interface_and_schedule_sensitivity_episodes.csv")
    assert len(sens_sum) == 16 and len(sens_eps) == 264
    assert int(sens_sum[("unseen_24", "u_ferr_gate")]["h20_fallbacks"]) == 1
    assert int(sens_sum[("unseen_24", "u_dlb_screen_defer")]["h20_fallbacks"]) == 1
    assert int(sens_sum[("unseen_24", "u_h12_retry_defer")]["h20_fallbacks"]) == 0
    assert float(sens_sum[("unseen_24", "v3_ungated_no_bridge")]["mean_C_capped"]) == 305.67
    assert float(sens_sum[("unseen_24", "sched_hard_050")]["mean_C_capped"]) == 301.21
    assert float(sens_sum[("unseen_24", "fixed_compromise_wt")]["mean_C_capped"]) == 297.58
    assert int(sens_sum[("asymmetric_24", "v3_ungated_no_bridge")]["safe_completed_ABC"]) == 24
    assert int(sens_sum[("asymmetric_24", "v3_exit_no_bridge")]["safe_completed_ABC"]) == 23
    assert float(sens_sum[("asymmetric_24", "sched_x0_065")]["mean_C_capped"]) == 322.96

    # 6. Figure source tables & JSON snapshots check
    snap = json.loads((DATA_DIR / "fig1_panel_c_u0_ep4_snapshots.json").read_text(encoding="utf-8"))
    assert "v3_ungated" in snap and "v3_b_exit_base" in snap
    assert round(float(snap["v3_ungated"]["robot5_x_corr_m"]), 6) == 0.429666
    assert round(float(snap["v3_b_exit_base"]["robot5_x_corr_m"]), 6) == 0.491228
    fig3_phase = load_csv("fig3_unseen_handover_phase_portrait.csv")
    fig4_timing = load_csv("fig4_handover_and_stage_timing.csv")
    fig6_paired = load_csv("fig6_asymmetric_24scenes_paired_summary.csv")
    fig6a_traj = json.loads((DATA_DIR / "fig6_panel_a_a2_ep0_trajectories.json").read_text(encoding="utf-8"))
    assert len(fig3_phase) == 72 and len(fig4_timing) == 3 and len(fig6_paired) == 24
    assert fig6a_traj["pd_point_proj"]["T_end_step"] == 600 and fig6a_traj["v3_b_exit_base"]["T_end_step"] == 379

    print("ALL BENCHMARK DATASETS & CHECKPOINT SHA-256 CHECKS PASSED:")
    print(f"  - actor_seed22 SHA-256 : {actor_sha[:16]}...")
    print(f"  - Passage-GNN SHA-256  : {pgnn_sha[:16]}...")
    print(f"  - Holdout H_b=20 fallbacks (PP / Ung / Gate): {uns_fb['point_proj']} / {uns_fb['v3_ungated']} / {uns_fb['v3_b_exit_base']}")
    print(f"  - Holdout mean C steps     (PP / Ung / Gate): {uns_mean_c['point_proj']} / {uns_mean_c['v3_ungated']} / {uns_mean_c['v3_b_exit_base']}")
    print(f"  - Holdout Bridge saved (Gate vs. Ung)       : {bridge_raw['v3_ungated'] - bridge_raw['v3_b_exit_base']:.2f} s")
    print(f"  - Paired steps Gate - pd_point_proj (24/24) : {np.mean(deltas_vs_pd):.2f} steps (all 24 scenes < 0)")
    print(f"  - Asymmetric safe completions (PD-PP / PP / Ung / Gate): {asym_safe['pd_point_proj']}/24, {asym_safe['point_proj']}/24, {asym_safe['v3_ungated']}/24, {asym_safe['v3_b_exit_base']}/24")
    print("  - Follow-up 44-run sensitivity datasets     : 16 suite rows & 264 episode rows verified")


if __name__ == "__main__":
    main()
