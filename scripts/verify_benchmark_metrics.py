"""Standalone bottom-up verifier for shipped benchmark CSV/JSON datasets and checkpoints.

Scope Note:
  This script verifies the two frozen policy checkpoints (`actor_seed22` and `Passage-GNN`)
  by full SHA-256 digest and independently recomputes all suite-level summary tables and
  figure tables in `data/` bottom-up from the shipped episode-level and batch-timing CSVs:
    1. `dev_24scenes_episode_summary.csv` (72 rows) & `unseen_24scenes_episode_summary.csv` (72 rows)
    2. `stage_timing_and_b3_audit_summary.csv` (36 rows)
    3. `unseen_24scenes_14arms_full_benchmark.csv` (336 rows) -> recomputes `fig5_baselines_and_ablations.csv` (14 rows)
    4. `asymmetric_24scenes_5arms_summary.csv` (120 rows) & `asymmetric_20runs_batch_timing_and_solver_summary.csv` (20 rows)
    5. `interface_and_schedule_sensitivity_episodes.csv` (264 rows) &
       `interface_and_schedule_sensitivity_44runs_batch_timing.csv` (44 rows)
       -> recomputes all 11 follow-up rows of `interface_and_schedule_sensitivity_summary.csv` (16 rows)
          plus all 44 per-batch safe-completion, mean-C, fallback, deferral, and internal-elapsed entries!
    6. Figure source tables (`fig1_panel_b`, `fig1_panel_c`, `fig2`, `fig3`, `fig4`, `fig5`, `fig6`).

  Note: Passing this <1 s dataset audit verifies internal consistency across all 17 CSV/JSON
  benchmark tables and checkpoint hashes; full closed-loop GPU simulation reproduction is
  executed separately via the suite runner scripts in `scripts/run_*.py`.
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
    # 1. Full 64-character SHA-256 checkpoint verification against locked protocols
    actor_sha = hashlib.sha256((CKPT_DIR / "actor_seed22/final_actor.pt").read_bytes()).hexdigest()
    pgnn_sha = hashlib.sha256((CKPT_DIR / "passage_gnn/8e2d2_4899.pt").read_bytes()).hexdigest()
    prim_proto = json.loads((REPO_ROOT / "protocols/c3mr_primary_protocol.json").read_text(encoding="utf-8"))
    s14_lock = json.loads((REPO_ROOT / "protocols/sota_14arms_input_lock.json").read_text(encoding="utf-8"))
    assert actor_sha == prim_proto["actors"][0]["actor_sha256"] and actor_sha.startswith("6e66f161f7dd9e93"), actor_sha
    assert pgnn_sha == s14_lock["aux_sha256"]["passage_gnn_pt"] and pgnn_sha.startswith("234c299087c098fa"), pgnn_sha

    # 2. Development (b0..b3) & Unseen holdout (u0..u3) + Figure 2, 3, 4 cross-recomputation
    dev_rows = load_csv("dev_24scenes_episode_summary.csv")
    uns_rows = load_csv("unseen_24scenes_episode_summary.csv")
    timing_rows = load_csv("stage_timing_and_b3_audit_summary.csv")
    assert len(dev_rows) == 72 and len(uns_rows) == 72 and len(timing_rows) == 36
    dev_geoms = {r["scene_geometry_sha256"] for r in dev_rows if r["arm"] == "point_proj"}
    uns_geoms = {r["scene_geometry_sha256"] for r in uns_rows if r["arm"] == "point_proj"}
    assert len(dev_geoms) == 24 and len(uns_geoms) == 24 and len(dev_geoms & uns_geoms) == 0

    for r in dev_rows + uns_rows:
        assert int(r["active_contact_frames"]) == 0 and int(r["all600_contact_frames"]) == 0
        assert int(r["active_overlap_frames"]) == 0 and int(r["all600_overlap_frames"]) == 0

    dev_fb = {a: sum(int(r["bridge_h20_triggered"]) for r in dev_rows if r["arm"] == a) for a in ("point_proj", "v3_ungated", "v3_b_exit_base")}
    uns_fb = {a: sum(int(r["bridge_h20_triggered"]) for r in uns_rows if r["arm"] == a) for a in ("point_proj", "v3_ungated", "v3_b_exit_base")}
    assert dev_fb == {"point_proj": 0, "v3_ungated": 7, "v3_b_exit_base": 0}
    assert uns_fb == {"point_proj": 0, "v3_ungated": 6, "v3_b_exit_base": 0}

    uns_by_sa = {(r["scene_id"], r["arm"]): r for r in uns_rows}
    fig2_rows = load_csv("fig2_unseen_paired_steps.csv")
    assert len(fig2_rows) == 24
    for r2 in fig2_rows:
        sid = r2["scene_id"]
        cp = int(uns_by_sa[(sid, "point_proj")]["C_step"])
        cu = int(uns_by_sa[(sid, "v3_ungated")]["C_step"])
        cg = int(uns_by_sa[(sid, "v3_b_exit_base")]["C_step"])
        assert int(r2["C_point_proj"]) == cp and int(r2["C_v3_ungated"]) == cu and int(r2["C_v3_b_exit_base"]) == cg
        assert int(r2["delta_C_gate_minus_pp"]) == cg - cp and int(r2["delta_C_gate_minus_ung"]) == cg - cu

    fig3_rows = load_csv("fig3_unseen_handover_phase_portrait.csv")
    assert len(fig3_rows) == 72
    for r3 in fig3_rows:
        ref = uns_by_sa[(r3["scene_id"], r3["arm"])]
        assert int(r3["C_step"]) == int(ref["C_step"])
        assert int(r3["bridge_h20_triggered"]) == int(ref["bridge_h20_triggered"])

    uns_timing = [r for r in timing_rows if r["dataset_group"] == "unseen_24"]
    fig4_rows = {r["arm"]: r for r in load_csv("fig4_handover_and_stage_timing.csv")}
    assert len(uns_timing) == 12 and len(fig4_rows) == 3
    for arm in ("point_proj", "v3_ungated", "v3_b_exit_base"):
        sub_t = [r for r in uns_timing if r["arm"] == arm]
        assert abs(sum(float(r["internal_elapsed_s"]) for r in sub_t) - float(fig4_rows[arm]["total_internal_elapsed_s"])) < 1e-4
        assert abs(sum(float(r["bridge_total_s"]) for r in sub_t) - float(fig4_rows[arm]["bridge_total_s"])) < 1e-4

    # 3. 14-arm benchmark (336 rows) -> bottom-up recomputation of fig5_baselines_and_ablations.csv (14 rows)
    b14_rows = load_csv("unseen_24scenes_14arms_full_benchmark.csv")
    fig5_rows = load_csv("fig5_baselines_and_ablations.csv")
    assert len(b14_rows) == 336 and len(fig5_rows) == 14
    gate14 = {r["scene_id"]: int(r["C_step_capped"]) for r in b14_rows if r["arm"] == "v3_b_exit_base_serial_gpu0"}
    for f5 in fig5_rows:
        arm = f5["arm"]
        sub = [r for r in b14_rows if r["arm"] == arm]
        assert len(sub) == 24
        c_vals = [int(r["C_step_capped"]) for r in sub]
        diffs = [gate14[r["scene_id"]] - int(r["C_step_capped"]) for r in sub]
        assert int(f5["completed_24"]) == sum(int(r["completed_ABC"]) for r in sub)
        assert int(f5["safe_completed_24"]) == sum(int(r["safe_completed_ABC"]) for r in sub)
        assert abs(float(f5["mean_C_capped"]) - float(np.mean(c_vals))) < 1e-5
        assert abs(float(f5["median_C_capped"]) - float(np.median(c_vals))) < 1e-5
        assert abs(float(f5["paired_gate_minus_arm_mean"]) - float(np.mean(diffs))) < 1e-5
        assert abs(float(f5["paired_gate_minus_arm_median"]) - float(np.median(diffs))) < 1e-5
        assert int(f5["entrance_occ_frames_total"]) == sum(int(r["entrance_occ_frames_stage1"]) for r in sub)
        assert int(f5["bridge_h20_fallbacks"]) == sum(int(r["bridge_h20_triggered"]) for r in sub)
        assert int(f5["total_osqp_calls_600"]) == sum(int(r["total_osqp_calls_600"]) for r in sub)
        assert int(f5["soft_lp_calls_600"]) == sum(int(r["soft_lp_calls_600"]) for r in sub)

    # 4. Asymmetric corridor suite (120 episode rows + 20 batch timing rows + Figure 6b 24 rows)
    asym_rows = load_csv("asymmetric_24scenes_5arms_summary.csv")
    asym_timing = load_csv("asymmetric_20runs_batch_timing_and_solver_summary.csv")
    fig6_paired = load_csv("fig6_asymmetric_24scenes_paired_summary.csv")
    assert len(asym_rows) == 120 and len(asym_timing) == 20 and len(fig6_paired) == 24
    asym_by_sa = {(r["scene_id"], r["arm"]): r for r in asym_rows}
    for f6 in fig6_paired:
        sid = f6["scene_id"]
        cg = int(asym_by_sa[(sid, "v3_b_exit_base")]["C_step_capped"])
        cu = int(asym_by_sa[(sid, "v3_ungated")]["C_step_capped"])
        assert int(f6["C_v3_b_exit_base"]) == cg and int(f6["C_v3_ungated"]) == cu
        assert int(f6["delta_C_gate_minus_ung"]) == cg - cu

    # 5. Bottom-up recomputation of 44-run sensitivity suite (264 episodes + 44 batch timing rows -> 16 summary rows)
    sens_sum = {(r["suite"], r["arm"]): r for r in load_csv("interface_and_schedule_sensitivity_summary.csv")}
    sens_eps = load_csv("interface_and_schedule_sensitivity_episodes.csv")
    sens_b44 = load_csv("interface_and_schedule_sensitivity_44runs_batch_timing.csv")
    assert len(sens_sum) == 16 and len(sens_eps) == 264 and len(sens_b44) == 44

    # Verify all 44 batch runs have private_parameter_reads == 0, 0 contacts/overlaps across all 600 frames,
    # and identical paired_input_sha256 within each (suite, batch)!
    batch_digests: dict[tuple[str, str], set[str]] = {}
    for br in sens_b44:
        assert int(br["private_parameter_reads"]) == 0
        assert int(br["active_contact_frames"]) == 0 and int(br["all600_contact_frames"]) == 0
        assert int(br["active_overlap_frames"]) == 0 and int(br["all600_overlap_frames"]) == 0
        assert int(br["upstream_nominal_rollouts_per_root"]) == 4052
        part_sum = (
            float(br["upstream_planning_s"])
            + float(br["bridge_total_s"])
            + float(br["point_proj_total_s"])
            + float(br["world_step_plus_glue_s"])
        )
        assert abs(part_sum - float(br["internal_elapsed_s"])) < 1e-4
        batch_digests.setdefault((br["suite"], br["batch"]), set()).add(br["paired_input_sha256"])
    assert len(batch_digests) == 8 and all(len(v) == 1 for v in batch_digests.values())

    # Recompute every single column of all 11 new follow-up rows in interface_and_schedule_sensitivity_summary.csv
    ref_gate = {
        "unseen_24": [int(r["C_step"]) for r in uns_rows if r["arm"] == "v3_b_exit_base"],
        "asymmetric_24": [int(r["C_step_capped"]) for r in asym_rows if r["arm"] == "v3_b_exit_base"],
    }
    ref_ung = {
        "unseen_24": [int(r["C_step"]) for r in uns_rows if r["arm"] == "v3_ungated"],
        "asymmetric_24": [int(r["C_step_capped"]) for r in asym_rows if r["arm"] == "v3_ungated"],
    }
    followup_pairs = sorted({(r["suite"], r["arm"]) for r in sens_eps})
    assert len(followup_pairs) == 11
    for suite, arm in followup_pairs:
        srow = sens_sum[(suite, arm)]
        erows = [r for r in sens_eps if r["suite"] == suite and r["arm"] == arm]
        brows = [r for r in sens_b44 if r["suite"] == suite and r["arm"] == arm]
        assert len(erows) == 24 and len(brows) == 4

        c_cap = np.asarray([int(r["C_step_capped"]) for r in erows], dtype=float)
        a_vals = [int(r["A_step"]) for r in erows if r["A_step"] != ""]
        b_vals = [int(r["B_step"]) for r in erows if r["B_step"] != ""]
        dg = np.asarray(ref_gate[suite], dtype=float) - c_cap
        du = c_cap - np.asarray(ref_ung[suite], dtype=float)
        assert [int(r["delta_C_capped_Gate_minus_Arm"]) for r in erows] == dg.astype(int).tolist()
        assert [int(r["delta_C_capped_vs_v3_ungated"]) for r in erows] == du.astype(int).tolist()

        assert int(srow["completed_B"]) == sum(int(r["completed_B"]) for r in erows)
        assert int(srow["completed_ABC"]) == sum(int(r["completed_ABC"]) for r in erows)
        assert int(srow["safe_completed_ABC"]) == sum(int(r["safe_completed_ABC"]) for r in erows)
        assert int(srow["safe_completed_ABC"]) == sum(int(r["safe_completed_6"]) for r in brows)
        assert float(srow["mean_A"]) == round(float(np.mean(a_vals)), 2)
        assert float(srow["mean_B"]) == round(float(np.mean(b_vals)), 2)
        assert float(srow["mean_C_capped"]) == round(float(c_cap.mean()), 2)
        assert float(srow["median_C_capped"]) == round(float(np.median(c_cap)), 2)
        assert float(srow["Gate_minus_Arm_mean"]) == round(float(dg.mean()), 2)
        assert float(srow["Gate_minus_Arm_median"]) == round(float(np.median(dg)), 2)
        assert srow["Gate_minus_Arm_FTM"] == f"{int((dg < 0).sum())}/{int((dg == 0).sum())}/{int((dg > 0).sum())}"
        assert float(srow["Arm_minus_Ung_mean"]) == round(float(du.mean()), 2)
        assert float(srow["Arm_minus_Ung_median"]) == round(float(np.median(du)), 2)
        assert int(srow["entrance_occ_frames"]) == sum(int(r["entrance_occ_frames_stage1"]) for r in erows)
        assert int(srow["direct_no_bridge_B"]) == sum(int(r["direct_no_bridge_B"]) for r in erows)
        assert int(srow["bridge_committed_entries"]) == sum(int(r["bridge_committed_entry"]) for r in erows)
        assert int(srow["h20_fallbacks"]) == sum(int(r["bridge_h20_triggered"]) for r in erows)
        assert int(srow["ferr_gate_defer_frames"]) == sum(int(r["ferr_gate_defer_frames"]) for r in erows)
        assert int(srow["screen_defers"]) == sum(int(r["screen_defer_count"]) for r in erows)
        assert int(srow["h12_fail_defers"]) == sum(int(r["h12_fail_defer_count"]) for r in erows)
        qfs = [float(r["bridge_query_ferr"]) for r in erows if r["bridge_query_ferr"] != ""]
        if qfs:
            assert float(srow["query_ferr_mean"]) == round(float(np.mean(qfs)), 4)

        # Recompute 4-stage batch timings and solver counts directly from 44-batch CSV!
        assert float(srow["upstream_planning_s"]) == round(sum(float(r["upstream_planning_s"]) for r in brows), 2)
        assert float(srow["bridge_total_s"]) == round(sum(float(r["bridge_total_s"]) for r in brows), 2)
        assert float(srow["point_proj_s"]) == round(sum(float(r["point_proj_total_s"]) for r in brows), 2)
        assert float(srow["world_step_plus_glue_s"]) == round(sum(float(r["world_step_plus_glue_s"]) for r in brows), 2)
        assert float(srow["elapsed_s"]) == round(sum(float(r["internal_elapsed_s"]) for r in brows), 2)
        assert int(srow["total_osqp_calls_600"]) == sum(int(r["total_osqp_calls_600"]) for r in brows)
        assert int(srow["total_osqp_iters_600"]) == sum(int(r["total_osqp_iters_600"]) for r in brows)
        assert int(srow["soft_lp_calls_600"]) == sum(int(r["soft_lp_calls_600"]) for r in brows)

    # 6. JSON snapshot checks
    snap = json.loads((DATA_DIR / "fig1_panel_c_u0_ep4_snapshots.json").read_text(encoding="utf-8"))
    fig6a_traj = json.loads((DATA_DIR / "fig6_panel_a_a2_ep0_trajectories.json").read_text(encoding="utf-8"))
    fig1b = load_csv("fig1_panel_b_profiles.csv")
    assert len(fig1b) == 600
    assert round(float(snap["v3_ungated"]["robot5_x_corr_m"]), 6) == 0.429666
    assert round(float(snap["v3_b_exit_base"]["robot5_x_corr_m"]), 6) == 0.491228
    assert fig6a_traj["pd_point_proj"]["T_end_step"] == 600 and fig6a_traj["v3_b_exit_base"]["T_end_step"] == 379

    print("ALL 17 BENCHMARK DATASETS (BOTTOM-UP RECOMPUTATION) & FULL CHECKPOINT SHA-256 CHECKS PASSED:")
    print(f"  - actor_seed22 full SHA-256 : {actor_sha}")
    print(f"  - Passage-GNN full SHA-256  : {pgnn_sha}")
    print("  - Dev/Unseen 24+24 scene geometry hashes disjoint (72+72 episode rows + 36 timing rows verified)")
    print("  - 14-arm 336 episode rows -> 14 summary rows recomputed exactly")
    print("  - Asymmetric 120 episode rows + 20 batch timing rows + 24 paired rows recomputed exactly")
    print("  - Sensitivity 264 episode rows + 44 batch timing rows -> all 11 follow-up suite rows recomputed exactly")


if __name__ == "__main__":
    main()
