"""Standalone verifier for all 17 shipped benchmark CSV/JSON datasets, protocol summaries, and checkpoints.

Scope & Boundary Note:
  This script verifies the two frozen policy checkpoints (`actor_seed22` and `Passage-GNN`)
  against their full 64-character SHA-256 protocol digests and validates all 17 files in `data/`
  against the precommitted protocol/summary files in `protocols/`:
    1. `dev_24scenes_episode_summary.csv` (72 rows) & `unseen_24scenes_episode_summary.csv` (72 rows)
    2. `stage_timing_and_b3_audit_summary.csv` (36 rows x 21 cols, including exact 4x3 `b3` key set & `b3_r0_original == dev_24/b3`)
    3. `fig1_panel_b_profiles.csv` (600 rows x 8 cols closed-form spatial schedule recomputation)
       & `fig1_panel_c_u0_ep4_snapshots.json`
    4. `fig2_unseen_paired_steps.csv` (24 rows x 8 cols)
    5. `fig3_unseen_handover_phase_portrait.csv` (72 rows x 13 cols)
    6. `fig4_handover_and_stage_timing.csv` (3 rows x 11 cols)
    7. `unseen_24scenes_14arms_full_benchmark.csv` (336 rows) + `protocols/sota_14arms_summary.json`
       -> `fig5_baselines_and_ablations.csv` (14 rows x 15 cols, including all 14 `internal_elapsed_s` 4-batch sums)
    8. `asymmetric_24scenes_5arms_summary.csv` (120 rows) & `asymmetric_20runs_batch_timing_and_solver_summary.csv` (20 rows x 21 cols)
       -> `fig6_asymmetric_24scenes_paired_summary.csv` (24 rows x 15 cols) & `fig6_panel_a_a2_ep0_trajectories.json`
    9. `interface_and_schedule_sensitivity_episodes.csv` (264 rows) &
       `interface_and_schedule_sensitivity_44runs_batch_timing.csv` (44 rows x 38 cols)
       -> ALL 640 cells (16 rows x 40 cols) of `interface_and_schedule_sensitivity_summary.csv`
          (both 11 follow-up configurations and 5 cross-suite reference rows).

  Verification boundary: All 10,019 cells across the 10 summary, batch-timing, spatial-profile,
  and figure CSVs are cross-checked, recomputed, or bounded (with outer OS subprocess wall-clock
  fields bounded relative to `internal_elapsed_s`), and primary-key uniqueness, protocol seed
  consistency, stage-step monotonicity (`1 <= A <= B <= C <= 600`), and physical clearance/arena
  coordinate bounds are enforced across all 5 episode CSVs and 2 JSON snapshots. Primary
  non-derivable per-episode observations cannot be uniquely reconstructed from other CSVs alone;
  reproducing raw per-frame `.npz` simulation archives from scratch is performed by `scripts/run_*.py`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
CKPT_DIR = REPO_ROOT / "checkpoints"


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def load_all_datasets(data_dir: Path = DATA_DIR) -> dict[str, object]:
    def _csv(name: str) -> list[dict[str, str]]:
        with (data_dir / name).open("r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    def _json(name: str) -> object:
        return json.loads((data_dir / name).read_text(encoding="utf-8"))

    return {
        "dev_24scenes_episode_summary.csv": _csv("dev_24scenes_episode_summary.csv"),
        "unseen_24scenes_episode_summary.csv": _csv("unseen_24scenes_episode_summary.csv"),
        "stage_timing_and_b3_audit_summary.csv": _csv("stage_timing_and_b3_audit_summary.csv"),
        "unseen_24scenes_14arms_full_benchmark.csv": _csv("unseen_24scenes_14arms_full_benchmark.csv"),
        "asymmetric_24scenes_5arms_summary.csv": _csv("asymmetric_24scenes_5arms_summary.csv"),
        "asymmetric_20runs_batch_timing_and_solver_summary.csv": _csv("asymmetric_20runs_batch_timing_and_solver_summary.csv"),
        "interface_and_schedule_sensitivity_summary.csv": _csv("interface_and_schedule_sensitivity_summary.csv"),
        "interface_and_schedule_sensitivity_episodes.csv": _csv("interface_and_schedule_sensitivity_episodes.csv"),
        "interface_and_schedule_sensitivity_44runs_batch_timing.csv": _csv("interface_and_schedule_sensitivity_44runs_batch_timing.csv"),
        "fig1_panel_b_profiles.csv": _csv("fig1_panel_b_profiles.csv"),
        "fig1_panel_c_u0_ep4_snapshots.json": _json("fig1_panel_c_u0_ep4_snapshots.json"),
        "fig2_unseen_paired_steps.csv": _csv("fig2_unseen_paired_steps.csv"),
        "fig3_unseen_handover_phase_portrait.csv": _csv("fig3_unseen_handover_phase_portrait.csv"),
        "fig4_handover_and_stage_timing.csv": _csv("fig4_handover_and_stage_timing.csv"),
        "fig5_baselines_and_ablations.csv": _csv("fig5_baselines_and_ablations.csv"),
        "fig6_panel_a_a2_ep0_trajectories.json": _json("fig6_panel_a_a2_ep0_trajectories.json"),
        "fig6_asymmetric_24scenes_paired_summary.csv": _csv("fig6_asymmetric_24scenes_paired_summary.csv"),
    }


def verify_all_loaded_datasets(datasets: dict[str, object]) -> tuple[str, str]:
    # 1. Full 64-character SHA-256 checkpoint verification against locked protocols
    actor_sha = hashlib.sha256((CKPT_DIR / "actor_seed22/final_actor.pt").read_bytes()).hexdigest()
    pgnn_sha = hashlib.sha256((CKPT_DIR / "passage_gnn/8e2d2_4899.pt").read_bytes()).hexdigest()
    prim_proto = json.loads((REPO_ROOT / "protocols/c3mr_primary_protocol.json").read_text(encoding="utf-8"))
    s14_lock = json.loads((REPO_ROOT / "protocols/sota_14arms_input_lock.json").read_text(encoding="utf-8"))
    assert actor_sha == prim_proto["actors"][0]["actor_sha256"] and actor_sha.startswith("6e66f161f7dd9e93"), actor_sha
    assert pgnn_sha == s14_lock["aux_sha256"]["passage_gnn_pt"] and pgnn_sha.startswith("234c299087c098fa"), pgnn_sha

    # 2. Fig. 1b closed-form spatial profile recomputation (all 600 rows x 8 columns)
    fig1b = datasets["fig1_panel_b_profiles.csv"]
    assert len(fig1b) == 600
    xs_expected = np.linspace(-1.75, 1.45, 600)
    for idx, row in enumerate(fig1b):
        x = float(row["x_corr_m"])
        assert abs(x - float(xs_expected[idx])) < 2e-5
        w_in = _sigmoid((x - (-1.45)) / 0.12) * _sigmoid((0.50 - x) / 0.08)
        w_exit = _sigmoid((x - 0.50) / 0.08)
        assert abs(float(row["w_in"]) - w_in) < 2e-5
        assert abs(float(row["w_exit_v3_ungated"]) - 0.0) < 1e-6
        assert abs(float(row["w_exit_v3_b_exit_base"]) - w_exit) < 2e-5
        assert abs(float(row["w_goal_running"]) - (5.0 - 1.0 * w_exit)) < 2e-5
        assert abs(float(row["w_shape_running"]) - (7.2 + 0.8 * w_exit)) < 2e-5
        assert abs(float(row["w_goal_terminal"]) - (24.0 - 4.0 * w_exit)) < 2e-5
        assert abs(float(row["w_shape_terminal"]) - (9.0 + 1.0 * w_exit)) < 2e-5

    # 3. Development (b0..b3, 72 rows) & Unseen holdout (u0..u3, 72 rows) + stage/b3 timing (36 rows)
    dev_rows = datasets["dev_24scenes_episode_summary.csv"]
    uns_rows = datasets["unseen_24scenes_episode_summary.csv"]
    timing_rows = datasets["stage_timing_and_b3_audit_summary.csv"]
    assert len(dev_rows) == 72 and len(uns_rows) == 72 and len(timing_rows) == 36

    dev_geoms = {r["scene_geometry_sha256"] for r in dev_rows if r["arm"] == "point_proj"}
    uns_geoms = {r["scene_geometry_sha256"] for r in uns_rows if r["arm"] == "point_proj"}
    assert len(dev_geoms) == 24 and len(uns_geoms) == 24 and len(dev_geoms & uns_geoms) == 0

    dev_by_sa = {(r["scene_id"], r["arm"]): r for r in dev_rows}
    uns_by_sa = {(r["scene_id"], r["arm"]): r for r in uns_rows}
    exp_dev_keys = {(f"b{b}_ep{e}", a) for b in range(4) for e in range(6) for a in ("point_proj", "v3_ungated", "v3_b_exit_base")}
    exp_uns_keys = {(f"u{b}_ep{e}", a) for b in range(4) for e in range(6) for a in ("point_proj", "v3_ungated", "v3_b_exit_base")}
    assert set(dev_by_sa.keys()) == exp_dev_keys and len(dev_by_sa) == 72
    assert set(uns_by_sa.keys()) == exp_uns_keys and len(uns_by_sa) == 72
    dev_batch_seeds = {f"b{b}": (827530901 + b, 927530901 + b) for b in range(4)}
    uns_batch_seeds = {
        b["batch"]: (int(b["scene_seed"]), int(b["fault_seed"]))
        for b in json.loads((REPO_ROOT / "protocols/unseen_seed_holdout_input_lock.json").read_text(encoding="utf-8"))["precommitted_batches"]
    }
    for table_rows, lookup, seed_map in (
        (dev_rows, dev_by_sa, dev_batch_seeds),
        (uns_rows, uns_by_sa, uns_batch_seeds),
    ):
        for r in table_rows:
            sid = r["scene_id"]
            assert sid == f"{r['batch']}_ep{int(r['ep_in_batch'])}" and 0 <= int(r["ep_in_batch"]) < 6
            assert (int(r["scene_seed"]), int(r["fault_seed"])) == seed_map[r["batch"]]
            assert r["scene_geometry_sha256"] == lookup[(sid, "point_proj")]["scene_geometry_sha256"]
            assert int(r["completed_ABC"]) in (0, 1) and int(r["completed_ABC"]) == 1
            a_st, b_att, b_st, c_st = int(r["A_step"]), int(r["B_att_step"]), int(r["B_step"]), int(r["C_step"])
            assert 0 < a_st <= b_att <= b_st <= c_st <= 600
            assert int(r["delta_C_vs_point_proj"]) == c_st - int(lookup[(sid, "point_proj")]["C_step"])
            assert int(r["delta_C_vs_v3_ungated"]) == c_st - int(lookup[(sid, "v3_ungated")]["C_step"])
            assert int(r["active_contact_frames"]) == 0 and int(r["all600_contact_frames"]) == 0
            assert int(r["active_overlap_frames"]) == 0 and int(r["all600_overlap_frames"]) == 0
            assert 0.0 < float(r["min_literal_gap_mm"]) < 200.0
            assert int(r["hard_osqp_calls_600"]) + int(r["soft_osqp_calls_600"]) == int(r["total_osqp_calls_600"])
            assert int(r["hard_osqp_iters_600"]) + int(r["soft_osqp_iters_600"]) == int(r["total_osqp_iters_600"])
            assert int(r["soft_lp_calls_600"]) == int(r["soft_osqp_calls_600"])

    dev_fb = {a: sum(int(r["bridge_h20_triggered"]) for r in dev_rows if r["arm"] == a) for a in ("point_proj", "v3_ungated", "v3_b_exit_base")}
    uns_fb = {a: sum(int(r["bridge_h20_triggered"]) for r in uns_rows if r["arm"] == a) for a in ("point_proj", "v3_ungated", "v3_b_exit_base")}
    assert dev_fb == {"point_proj": 0, "v3_ungated": 7, "v3_b_exit_base": 0}
    assert uns_fb == {"point_proj": 0, "v3_ungated": 6, "v3_b_exit_base": 0}

    # Verify all 36 rows of stage_timing_and_b3_audit_summary.csv against episode tables & 4-stage partition
    three_core_arms = ("point_proj", "v3_ungated", "v3_b_exit_base")
    expected_stage_keys = (
        {("dev_24", f"b{i}", a) for i in range(4) for a in three_core_arms}
        | {("unseen_24", f"u{i}", a) for i in range(4) for a in three_core_arms}
        | {("b3_timing_audit", r, a) for r in ("b3_r0_original", "b3_r1", "b3_r2", "b3_r3") for a in three_core_arms}
    )
    stage_by_key = {(tr["dataset_group"], tr["batch_or_round"], tr["arm"]): tr for tr in timing_rows}
    assert set(stage_by_key.keys()) == expected_stage_keys and len(stage_by_key) == 36
    b3_invariants: dict[str, tuple[int, int, int, float]] = {}
    for tr in timing_rows:
        dg = tr["dataset_group"]
        bor = tr["batch_or_round"]
        arm = tr["arm"]
        assert arm in three_core_arms
        assert int(tr["upstream_nominal_rollouts_per_root"]) == 4052
        part_s = (
            float(tr["upstream_planning_s"])
            + float(tr["bridge_total_s"])
            + float(tr["point_proj_total_s"])
            + float(tr["world_step_plus_glue_s"])
        )
        el_s = float(tr["internal_elapsed_s"])
        assert abs(part_s - el_s) < 2e-2, (dg, bor, arm, part_s, el_s)
        assert float(tr["bridge_h12_query_s"]) > 0.0
        assert float(tr["bridge_h12_query_s"]) + float(tr["bridge_h20_query_s"]) <= float(tr["bridge_total_s"]) + 2e-2
        if tr["subprocess_wall_clock_s"] not in ("", "NA"):
            assert el_s < float(tr["subprocess_wall_clock_s"]) < el_s + 120.0
        assert int(tr["hard_osqp_calls_600"]) + int(tr["soft_osqp_calls_600"]) == int(tr["total_osqp_calls_600"])
        assert int(tr["hard_osqp_iters_600"]) + int(tr["soft_osqp_iters_600"]) == int(tr["total_osqp_iters_600"])
        assert int(tr["soft_lp_calls_600"]) == int(tr["soft_osqp_calls_600"])

        if dg in ("dev_24", "unseen_24"):
            src = dev_rows if dg == "dev_24" else uns_rows
            sub_ep = [r for r in src if r["batch"] == bor and r["arm"] == arm]
            assert len(sub_ep) == 6
            assert int(tr["scene_seed"]) == int(sub_ep[0]["scene_seed"])
            assert int(tr["fault_seed"]) == int(sub_ep[0]["fault_seed"])
            assert abs(float(tr["bridge_h12_query_s"]) - sum(float(r["bridge_h12_query_s"]) for r in sub_ep)) < 2e-2
            assert abs(float(tr["bridge_h20_query_s"]) - sum(float(r["bridge_h20_query_s"]) for r in sub_ep)) < 2e-2
            assert int(tr["hard_osqp_calls_600"]) == sum(int(r["hard_osqp_calls_600"]) for r in sub_ep)
            assert int(tr["hard_osqp_iters_600"]) == sum(int(r["hard_osqp_iters_600"]) for r in sub_ep)
            assert int(tr["soft_lp_calls_600"]) == sum(int(r["soft_lp_calls_600"]) for r in sub_ep)
            assert int(tr["total_osqp_calls_600"]) == sum(int(r["total_osqp_calls_600"]) for r in sub_ep)
            assert int(tr["total_osqp_iters_600"]) == sum(int(r["total_osqp_iters_600"]) for r in sub_ep)
        else:
            assert dg == "b3_timing_audit" and bor in ("b3_r0_original", "b3_r1", "b3_r2", "b3_r3")
            assert int(tr["scene_seed"]) == 827530904 and int(tr["fault_seed"]) == 927530904
            assert abs(float(tr["bridge_h20_query_s"]) - 0.0) < 1e-6
            dev_b3_ref = stage_by_key[("dev_24", "b3", arm)]
            assert int(tr["hard_osqp_calls_600"]) == int(dev_b3_ref["hard_osqp_calls_600"])
            assert int(tr["hard_osqp_iters_600"]) == int(dev_b3_ref["hard_osqp_iters_600"])
            assert int(tr["soft_lp_calls_600"]) == int(dev_b3_ref["soft_lp_calls_600"])
            assert int(tr["soft_osqp_calls_600"]) == int(dev_b3_ref["soft_osqp_calls_600"])
            assert int(tr["soft_osqp_iters_600"]) == int(dev_b3_ref["soft_osqp_iters_600"])
            assert int(tr["total_osqp_calls_600"]) == int(dev_b3_ref["total_osqp_calls_600"])
            assert int(tr["total_osqp_iters_600"]) == int(dev_b3_ref["total_osqp_iters_600"])
            if bor == "b3_r0_original":
                for col_k in tr.keys():
                    if col_k not in ("dataset_group", "batch_or_round"):
                        assert tr[col_k] == dev_b3_ref[col_k], (arm, col_k, tr[col_k], dev_b3_ref[col_k])
            inv = (
                int(tr["hard_osqp_calls_600"]),
                int(tr["soft_lp_calls_600"]),
                int(tr["total_osqp_iters_600"]),
                0.0,
            )
            if arm in b3_invariants:
                assert b3_invariants[arm] == inv
            else:
                b3_invariants[arm] = inv

    # 4. Fig. 2 (all 24 rows x 8 columns, unique 24 unseen scene_ids)
    fig2_rows = datasets["fig2_unseen_paired_steps.csv"]
    exp_uns_scenes = {f"u{b}_ep{e}" for b in range(4) for e in range(6)}
    assert len(fig2_rows) == 24 and {r["scene_id"] for r in fig2_rows} == exp_uns_scenes
    for r2 in fig2_rows:
        sid = r2["scene_id"]
        assert r2["batch"] == uns_by_sa[(sid, "point_proj")]["batch"]
        cp = int(uns_by_sa[(sid, "point_proj")]["C_step"])
        cu = int(uns_by_sa[(sid, "v3_ungated")]["C_step"])
        cg = int(uns_by_sa[(sid, "v3_b_exit_base")]["C_step"])
        assert int(r2["C_point_proj"]) == cp and int(r2["C_v3_ungated"]) == cu and int(r2["C_v3_b_exit_base"]) == cg
        assert int(r2["delta_C_gate_minus_pp"]) == cg - cp and int(r2["delta_C_gate_minus_ung"]) == cg - cu
        exp_out = "faster" if cg < cp else ("tie" if cg == cp else "slower")
        assert r2["outcome_gate_vs_pp"] == exp_out

    # 5. Fig. 3 (all 72 rows x 13 columns, unique 72 (scene_id, arm) keys)
    fig3_rows = datasets["fig3_unseen_handover_phase_portrait.csv"]
    assert len(fig3_rows) == 72 and {(r["scene_id"], r["arm"]) for r in fig3_rows} == exp_uns_keys
    for r3 in fig3_rows:
        ref = uns_by_sa[(r3["scene_id"], r3["arm"])]
        assert r3["batch"] == ref["batch"]
        assert int(r3["bridge_entry_root_frame"]) == int(ref["bridge_entry_root_frame"])
        assert abs(float(r3["bridge_query_min_x_corr_m"]) - float(ref["bridge_query_min_x_corr_m"])) < 1e-5
        assert abs(float(r3["bridge_query_spread_dx_m"]) - float(ref["bridge_query_spread_dx_m"])) < 1e-5
        assert abs(float(r3["bridge_query_ferr"]) - float(ref["bridge_query_ferr"])) < 1e-5
        assert abs(float(r3["bridge_h12_lower_bound_m"]) - float(ref["bridge_h12_lower_bound_m"])) < 1e-5
        assert r3["bridge_h12_status"] == ref["bridge_h12_status"]
        assert int(r3["bridge_accepted_horizon"]) == int(ref["bridge_accepted_horizon"])
        assert int(r3["bridge_h20_triggered"]) == int(ref["bridge_h20_triggered"])
        assert int(r3["C_step"]) == int(ref["C_step"])
        assert int(r3["delta_C_vs_v3_ungated"]) == int(ref["delta_C_vs_v3_ungated"])

    # 6. Fig. 4 (all 3 rows x 11 columns)
    uns_timing = [r for r in timing_rows if r["dataset_group"] == "unseen_24"]
    fig4_list = datasets["fig4_handover_and_stage_timing.csv"]
    fig4_rows = {r["arm"]: r for r in fig4_list}
    assert len(uns_timing) == 12 and len(fig4_list) == 3
    for arm in ("point_proj", "v3_ungated", "v3_b_exit_base"):
        sub_t = [r for r in uns_timing if r["arm"] == arm]
        sub_e = [r for r in uns_rows if r["arm"] == arm]
        f4 = fig4_rows[arm]
        assert int(f4["unseen_h20_fallback_total"]) == sum(int(r["bridge_h20_triggered"]) for r in sub_e)
        assert int(f4["h12_endpoint_screen_rejected_count"]) == sum(
            1 for r in sub_e if r["bridge_h12_status"] == "free_endpoint_relaxation_excludes_capture"
        )
        assert int(f4["h12_no_verified_local_plan_count"]) == sum(
            1 for r in sub_e if r["bridge_h12_status"] == "no_qualified_local_plan"
        )
        assert abs(sum(float(r["bridge_h12_query_s"]) for r in sub_t) - float(f4["bridge_h12_query_s"])) < 2e-2
        assert abs(sum(float(r["bridge_h20_query_s"]) for r in sub_t) - float(f4["bridge_h20_query_s"])) < 2e-2
        assert abs(sum(float(r["upstream_planning_s"]) for r in sub_t) - float(f4["upstream_planning_s"])) < 2e-2
        assert abs(sum(float(r["bridge_total_s"]) for r in sub_t) - float(f4["bridge_total_s"])) < 2e-2
        assert abs(sum(float(r["point_proj_total_s"]) for r in sub_t) - float(f4["point_proj_hard_plus_soft_s"])) < 2e-2
        assert abs(sum(float(r["world_step_plus_glue_s"]) for r in sub_t) - float(f4["world_step_plus_glue_s"])) < 2e-2
        assert abs(sum(float(r["internal_elapsed_s"]) for r in sub_t) - float(f4["total_internal_elapsed_s"])) < 2e-2
        f4_part = (
            float(f4["upstream_planning_s"])
            + float(f4["bridge_total_s"])
            + float(f4["point_proj_hard_plus_soft_s"])
            + float(f4["world_step_plus_glue_s"])
        )
        assert abs(f4_part - float(f4["total_internal_elapsed_s"])) < 2e-2

    # 7. 14-arm benchmark (336 rows) -> bottom-up recomputation of all 14 rows x 15 columns of fig5
    b14_rows = datasets["unseen_24scenes_14arms_full_benchmark.csv"]
    fig5_rows = datasets["fig5_baselines_and_ablations.csv"]
    sota14_proto = json.loads((REPO_ROOT / "protocols/sota_14arms_summary.json").read_text(encoding="utf-8"))
    exp_14_arms = set(sota14_proto["arms_order"])
    assert len(exp_14_arms) == 14
    assert len(b14_rows) == 336 and len(fig5_rows) == 14
    assert {r["arm"] for r in fig5_rows} == exp_14_arms
    assert {(r["scene_id"], r["arm"]) for r in b14_rows} == {(s, a) for s in exp_uns_scenes for a in exp_14_arms}
    gate14 = {r["scene_id"]: int(r["C_step_capped"]) for r in b14_rows if r["arm"] == "v3_b_exit_base_serial_gpu0"}
    pp14 = {r["scene_id"]: int(r["C_step_capped"]) for r in b14_rows if r["arm"] == "point_proj_serial_gpu0"}
    for r in b14_rows:
        sid = r["scene_id"]
        assert sid == f"{r['batch']}_ep{int(r['ep_in_batch'])}" and 0 <= int(r["ep_in_batch"]) < 6
        assert (int(r["scene_seed"]), int(r["fault_seed"])) == uns_batch_seeds[r["batch"]]
        assert int(r["completed_B"]) in (0, 1) and int(r["completed_ABC"]) in (0, 1) and int(r["safe_completed_ABC"]) in (0, 1)
        cc = int(r["C_step_capped"])
        assert 1 <= cc <= 600
        if int(r["completed_ABC"]) == 1:
            assert int(r["completed_B"]) == 1
        else:
            assert cc == 600
        if r["A_step"] != "":
            assert 1 <= int(r["A_step"]) <= cc
        if int(r["completed_B"]) == 1:
            assert r["A_step"] != "" and r["B_step"] != ""
            assert 1 <= int(r["A_step"]) <= int(r["B_step"]) == int(r["B_step_capped"]) <= cc
        else:
            assert r["B_step"] == "" and int(r["B_step_capped"]) == 600 and int(r["completed_ABC"]) == 0
        assert -140.0 <= float(r["min_literal_gap_mm"]) < 200.0
        assert int(r["delta_C_gate_minus_arm"]) == gate14[sid] - cc
        assert int(r["delta_C_arm_minus_pp"]) == cc - pp14[sid]
        assert int(r["hard_osqp_calls_600"]) + int(r["soft_osqp_calls_600"]) == int(r["total_osqp_calls_600"])
        assert int(r["safe_completed_ABC"]) == (
            1
            if (int(r["completed_ABC"]) == 1 and int(r["active_contact_frames"]) == 0 and int(r["active_overlap_frames"]) == 0)
            else 0
        )

    for f5 in fig5_rows:
        arm = f5["arm"]
        sub = [r for r in b14_rows if r["arm"] == arm]
        assert len(sub) == 24
        c_vals = [int(r["C_step_capped"]) for r in sub]
        diffs = [gate14[r["scene_id"]] - int(r["C_step_capped"]) for r in sub]
        assert int(f5["completed_24"]) == sum(int(r["completed_ABC"]) for r in sub)
        assert int(f5["safe_completed_24"]) == sum(int(r["safe_completed_ABC"]) for r in sub)
        assert abs(float(f5["mean_C_capped"]) - float(np.mean(c_vals))) < 1e-4
        assert abs(float(f5["median_C_capped"]) - float(np.median(c_vals))) < 1e-4
        assert abs(float(f5["paired_gate_minus_arm_mean"]) - float(np.mean(diffs))) < 1e-4
        assert abs(float(f5["paired_gate_minus_arm_median"]) - float(np.median(diffs))) < 1e-4
        assert int(f5["active_contact_frames"]) == sum(int(r["active_contact_frames"]) for r in sub)
        assert int(f5["active_overlap_frames"]) == sum(int(r["active_overlap_frames"]) for r in sub)
        assert abs(float(f5["min_literal_gap_mm"]) - min(float(r["min_literal_gap_mm"]) for r in sub)) < 1e-4
        assert int(f5["entrance_occ_frames_total"]) == sum(int(r["entrance_occ_frames_stage1"]) for r in sub)
        assert int(f5["bridge_h20_fallbacks"]) == sum(int(r["bridge_h20_triggered"]) for r in sub)
        assert int(f5["total_osqp_calls_600"]) == sum(int(r["total_osqp_calls_600"]) for r in sub)
        assert int(f5["soft_lp_calls_600"]) == sum(int(r["soft_lp_calls_600"]) for r in sub)
        proto_4batch_el = sum(float(sota14_proto["per_batch"][b][arm]["elapsed_seconds"]) for b in ("u0", "u1", "u2", "u3"))
        assert abs(float(f5["internal_elapsed_s"]) - proto_4batch_el) < 1e-4
        if arm.endswith("_serial_gpu0"):
            short = arm.replace("_serial_gpu0", "")
            assert abs(float(f5["internal_elapsed_s"]) - float(fig4_rows[short]["total_internal_elapsed_s"])) < 2e-2

    # 8. Asymmetric corridor suite (120 episode rows + 20 batch timing rows + 24 Fig. 6b paired rows)
    asym_rows = datasets["asymmetric_24scenes_5arms_summary.csv"]
    asym_timing = datasets["asymmetric_20runs_batch_timing_and_solver_summary.csv"]
    fig6_paired = datasets["fig6_asymmetric_24scenes_paired_summary.csv"]
    exp_asym_scenes = {f"a{b}_ep{e}" for b in range(4) for e in range(6)}
    exp_asym_arms = {"pd_cbf_only", "pd_point_proj", "point_proj", "v3_ungated", "v3_b_exit_base"}
    assert len(asym_rows) == 120 and len(asym_timing) == 20 and len(fig6_paired) == 24
    asym_by_sa = {(r["scene_id"], r["arm"]): r for r in asym_rows}
    assert set(asym_by_sa.keys()) == {(s, a) for s in exp_asym_scenes for a in exp_asym_arms}
    assert {(r["batch"], r["arm"]) for r in asym_timing} == {(f"a{b}", a) for b in range(4) for a in exp_asym_arms}
    assert {r["scene_id"] for r in fig6_paired} == exp_asym_scenes

    asym_lock = json.loads((REPO_ROOT / "protocols/asymmetric_corridor_input_lock.json").read_text(encoding="utf-8"))
    asym_batch_seeds = {
        b["batch"]: (int(b["scene_seed"]), int(b["fault_seed"]), int(b["offset_seed"]))
        for b in asym_lock["batches"]
    }
    for r in asym_rows:
        sid = r["scene_id"]
        assert sid == f"{r['batch']}_ep{int(r['ep_in_batch'])}" and 0 <= int(r["ep_in_batch"]) < 6
        assert (int(r["scene_seed"]), int(r["fault_seed"]), int(r["offset_seed"])) == asym_batch_seeds[r["batch"]]
        assert (
            int(r["completed_A"]) in (0, 1)
            and int(r["completed_B"]) in (0, 1)
            and int(r["completed_ABC"]) in (0, 1)
            and int(r["safe_completed"]) in (0, 1)
        )
        cc = int(r["C_step_capped"])
        assert 1 <= cc <= 600
        if int(r["completed_ABC"]) == 1:
            assert int(r["completed_B"]) == 1
        else:
            assert cc == 600
        if int(r["completed_A"]) == 1:
            assert r["A_step"] != "" and 1 <= int(r["A_step"]) <= cc
        else:
            assert r["A_step"] == "" and int(r["completed_B"]) == 0 and int(r["completed_ABC"]) == 0
        if int(r["completed_B"]) == 1:
            assert int(r["completed_A"]) == 1 and r["B_step"] != ""
            assert int(r["A_step"]) <= int(r["B_step"]) <= cc
        else:
            assert r["B_step"] == "" and int(r["completed_ABC"]) == 0
        assert -140.0 <= float(r["min_literal_gap_mm"]) < 200.0
        assert int(r["ab_sightline_blocked_frames_600"]) == 600
        assert int(r["delta_C_gate_minus_arm"]) == int(asym_by_sa[(sid, "v3_b_exit_base")]["C_step_capped"]) - cc
        assert int(r["delta_C_arm_minus_point_proj"]) == cc - int(asym_by_sa[(sid, "point_proj")]["C_step_capped"])
        assert int(r["delta_C_arm_minus_v3_ungated"]) == cc - int(asym_by_sa[(sid, "v3_ungated")]["C_step_capped"])
        assert int(r["safe_completed"]) == (
            1
            if (int(r["completed_ABC"]) == 1 and int(r["active_contact_frames"]) == 0 and int(r["active_overlap_frames"]) == 0)
            else 0
        )
        if r["arm"] != "pd_cbf_only":
            assert int(r["active_contact_frames"]) == 0 and int(r["all600_contact_frames"]) == 0
            assert int(r["active_overlap_frames"]) == 0 and int(r["all600_overlap_frames"]) == 0
        assert int(r["hard_osqp_calls_600"]) + int(r["soft_osqp_calls_600"]) == int(r["total_osqp_calls_600"])
        assert int(r["hard_osqp_iters_600"]) + int(r["soft_osqp_iters_600"]) == int(r["total_osqp_iters_600"])

    for at in asym_timing:
        b = at["batch"]
        arm = at["arm"]
        sub_ep = [r for r in asym_rows if r["batch"] == b and r["arm"] == arm]
        assert len(sub_ep) == 6
        assert int(at["scene_seed"]) == int(sub_ep[0]["scene_seed"])
        assert int(at["fault_seed"]) == int(sub_ep[0]["fault_seed"])
        assert int(at["offset_seed"]) == int(sub_ep[0]["offset_seed"])
        assert int(at["upstream_nominal_rollouts_per_root"]) == (0 if arm.startswith("pd_") else 4052)
        part_s = (
            float(at["upstream_planning_s"])
            + float(at["bridge_total_s"])
            + float(at["point_proj_total_s"])
            + float(at["world_step_plus_glue_s"])
        )
        el_s = float(at["internal_elapsed_s"])
        assert abs(part_s - el_s) < 2e-2
        assert el_s < float(at["outer_subprocess_wall_clock_s"]) < el_s + 120.0
        h12_sum = sum(float(r["bridge_h12_seconds"]) for r in sub_ep if r["bridge_h12_seconds"] != "")
        h20_sum = sum(float(r["bridge_h20_seconds"]) for r in sub_ep if r["bridge_h20_seconds"] != "")
        assert abs(float(at["bridge_h12_query_s"]) - h12_sum) < 2e-2
        assert abs(float(at["bridge_h20_query_s"]) - h20_sum) < 2e-2
        assert int(at["hard_osqp_calls_600"]) == sum(int(r["hard_osqp_calls_600"]) for r in sub_ep)
        assert int(at["hard_osqp_iters_600"]) == sum(int(r["hard_osqp_iters_600"]) for r in sub_ep)
        assert int(at["soft_lp_calls_600"]) == sum(int(r["soft_lp_calls_600"]) for r in sub_ep)
        assert int(at["soft_osqp_calls_600"]) == sum(int(r["soft_osqp_calls_600"]) for r in sub_ep)
        assert int(at["soft_osqp_iters_600"]) == sum(int(r["soft_osqp_iters_600"]) for r in sub_ep)
        assert int(at["total_osqp_calls_600"]) == sum(int(r["total_osqp_calls_600"]) for r in sub_ep)
        assert int(at["total_osqp_iters_600"]) == sum(int(r["total_osqp_iters_600"]) for r in sub_ep)

    for f6 in fig6_paired:
        sid = f6["scene_id"]
        rg = asym_by_sa[(sid, "v3_b_exit_base")]
        ru = asym_by_sa[(sid, "v3_ungated")]
        rp = asym_by_sa[(sid, "point_proj")]
        rpd = asym_by_sa[(sid, "pd_point_proj")]
        assert f6["batch"] == rg["batch"]
        assert abs(float(f6["b_perp_m"]) - float(rg["b_perp_m"])) < 1e-5
        assert abs(float(f6["b_par_m"]) - float(rg["b_par_m"])) < 1e-5
        assert abs(float(f6["beta_0_deg"]) - float(rg["beta_0_deg"])) < 1e-4
        assert int(f6["C_pd_point_proj"]) == int(rpd["C_step_capped"])
        assert int(f6["C_point_proj"]) == int(rp["C_step_capped"])
        assert int(f6["C_v3_ungated"]) == int(ru["C_step_capped"])
        assert int(f6["C_v3_b_exit_base"]) == int(rg["C_step_capped"])
        assert int(f6["delta_C_gate_minus_ung"]) == int(rg["C_step_capped"]) - int(ru["C_step_capped"])
        yu = float(ru["waypoint_B_abs_y_corr_at_cross_050_m"])
        yg = float(rg["waypoint_B_abs_y_corr_at_cross_050_m"])
        assert abs(float(f6["yb_abs_at_cross_050_ung_m"]) - yu) < 1e-5
        assert abs(float(f6["yb_abs_at_cross_050_gate_m"]) - yg) < 1e-5
        assert abs(float(f6["yb_abs_at_cross_050_paired_mean_m"]) - 0.5 * (yu + yg)) < 1e-5
        assert int(f6["ung_bridge_attempted"]) == int(ru["bridge_attempted"])
        assert int(f6["gate_bridge_attempted"]) == int(rg["bridge_attempted"])

    # 9. Bottom-up recomputation of ALL 44 batch timing rows AND ALL 16 rows (11 follow-up + 5 reference) of sensitivity summary
    sens_sum_list = datasets["interface_and_schedule_sensitivity_summary.csv"]
    sens_sum = {(r["suite"], r["arm"]): r for r in sens_sum_list}
    sens_eps = datasets["interface_and_schedule_sensitivity_episodes.csv"]
    sens_b44 = datasets["interface_and_schedule_sensitivity_44runs_batch_timing.csv"]
    assert len(sens_sum_list) == 16 and len(sens_sum) == 16 and len(sens_eps) == 264 and len(sens_b44) == 44

    # Cross-check all 264 sensitivity episode rows (primary-key completeness, seeds, step monotonicity, zero contacts/overlaps)
    sens_lock = json.loads((REPO_ROOT / "protocols/interface_and_schedule_sensitivity_input_lock.json").read_text(encoding="utf-8"))
    sens_batch_seeds = {
        (item["suite"], item["batch"]): (int(item["scene_seed"]), int(item["fault_seed"]))
        for item in sens_lock["schedule"]
    }
    exp_sens_ep_keys = (
        {("unseen_24", s, a) for s in exp_uns_scenes for a in ("u_ferr_gate", "u_dlb_screen_defer", "u_h12_retry_defer", "v3_ungated_no_bridge", "sched_x0_035", "sched_x0_065", "sched_hard_050", "fixed_compromise_wt")}
        | {("asymmetric_24", s, a) for s in exp_asym_scenes for a in ("v3_ungated_no_bridge", "v3_exit_no_bridge", "sched_x0_065")}
    )
    assert {(r["suite"], r["scene_id"], r["arm"]) for r in sens_eps} == exp_sens_ep_keys
    for er in sens_eps:
        assert er["scene_id"] == f"{er['batch']}_ep{int(er['ep_in_batch'])}" and 0 <= int(er["ep_in_batch"]) < 6
        assert (int(er["scene_seed"]), int(er["fault_seed"])) == sens_batch_seeds[(er["suite"], er["batch"])]
        assert int(er["completed_B"]) in (0, 1) and int(er["completed_ABC"]) in (0, 1) and int(er["safe_completed_ABC"]) in (0, 1)
        c_cap_ep = int(er["C_step_capped"])
        assert 1 <= c_cap_ep <= 600
        if int(er["completed_ABC"]) == 1:
            assert int(er["completed_B"]) == 1
            assert er["C_step"] != "" and 1 <= int(er["C_step"]) <= 600
            assert int(er["C_step"]) == c_cap_ep
        else:
            assert er["C_step"] == "" and c_cap_ep == 600
        assert er["A_step"] != "" and 1 <= int(er["A_step"]) <= c_cap_ep
        if int(er["completed_B"]) == 1:
            assert er["B_step"] != "" and int(er["A_step"]) <= int(er["B_step"]) <= c_cap_ep
        else:
            assert er["B_step"] == "" and int(er["completed_ABC"]) == 0
        assert int(er["active_contact_frames"]) == 0 and int(er["active_overlap_frames"]) == 0
        assert int(er["safe_completed_ABC"]) == (
            1
            if (int(er["completed_ABC"]) == 1 and int(er["active_contact_frames"]) == 0 and int(er["active_overlap_frames"]) == 0)
            else 0
        )
        assert 0.0 < float(er["min_literal_gap_mm"]) < 200.0

    # Cross-check every single batch row of sens_b44 against precommitted protocol schedule & 6 matching episodes
    sens_sched_by_idx = {int(item["index"]): item for item in sens_lock["schedule"]}
    assert len(sens_sched_by_idx) == 44
    seen_s44_idx: set[int] = set()
    batch_digests: dict[tuple[str, str], set[str]] = {}
    for br in sens_b44:
        sidx = int(br["schedule_index"])
        seen_s44_idx.add(sidx)
        sch = sens_sched_by_idx[sidx]
        su, ba, ar = br["suite"], br["batch"], br["arm"]
        assert br["block"] == sch["block"] and br["run_name"] == sch["run_name"]
        assert su == sch["suite"] and ba == sch["batch"] and ar == sch["arm_mode"]
        assert int(br["scene_seed"]) == int(sch["scene_seed"])
        assert int(br["fault_seed"]) == int(sch["fault_seed"])
        assert int(br["offset_seed"]) == int(sch["offset_seed"])
        sub_ep = [r for r in sens_eps if r["suite"] == su and r["batch"] == ba and r["arm"] == ar]
        assert len(sub_ep) == 6
        assert int(br["private_parameter_reads"]) == 0
        assert int(br["active_contact_frames"]) == 0 and int(br["all600_contact_frames"]) == 0
        assert int(br["active_overlap_frames"]) == 0 and int(br["all600_overlap_frames"]) == 0
        assert int(br["upstream_nominal_rollouts_per_root"]) == 4052
        assert int(br["safe_completed_6"]) == sum(int(r["safe_completed_ABC"]) for r in sub_ep)
        assert int(br["active_contact_frames"]) == sum(int(r["active_contact_frames"]) for r in sub_ep)
        assert int(br["active_overlap_frames"]) == sum(int(r["active_overlap_frames"]) for r in sub_ep)
        assert abs(float(br["mean_C_capped"]) - float(np.mean([int(r["C_step_capped"]) for r in sub_ep]))) < 1e-2
        assert int(br["bridge_h20_fallbacks"]) == sum(int(r["bridge_h20_triggered"]) for r in sub_ep)
        assert int(br["ferr_gate_defer_frames"]) == sum(int(r["ferr_gate_defer_frames"]) for r in sub_ep)
        assert int(br["screen_defers"]) == sum(int(r["screen_defer_count"]) for r in sub_ep)
        assert int(br["h12_fail_defers"]) == sum(int(r["h12_fail_defer_count"]) for r in sub_ep)
        assert abs(float(br["deferred_query_s"]) - sum(float(r["deferred_query_s"]) for r in sub_ep)) < 2e-2
        assert abs(float(br["bridge_h12_committed_s"]) - sum(float(r["bridge_h12_committed_s"]) for r in sub_ep)) < 2e-2
        assert abs(float(br["bridge_h20_committed_s"]) - sum(float(r["bridge_h20_committed_s"]) for r in sub_ep)) < 2e-2
        assert int(br["soft_lp_calls_600"]) == sum(int(r["soft_lp_calls_600"]) for r in sub_ep)
        assert int(br["total_osqp_calls_600"]) == sum(int(r["total_osqp_calls_600"]) for r in sub_ep)
        assert int(br["total_osqp_iters_600"]) == sum(int(r["total_osqp_iters_600"]) for r in sub_ep)
        assert int(br["hard_osqp_calls_600"]) + int(br["soft_osqp_calls_600"]) == int(br["total_osqp_calls_600"])
        assert int(br["hard_osqp_iters_600"]) + int(br["soft_osqp_iters_600"]) == int(br["total_osqp_iters_600"])
        part_sum = (
            float(br["upstream_planning_s"])
            + float(br["bridge_total_s"])
            + float(br["point_proj_total_s"])
            + float(br["world_step_plus_glue_s"])
        )
        assert abs(part_sum - float(br["internal_elapsed_s"])) < 1e-3
        assert float(br["internal_elapsed_s"]) < float(br["outer_subprocess_wall_clock_s"]) < float(br["internal_elapsed_s"]) + 120.0
        batch_digests.setdefault((su, ba), set()).add(br["paired_input_sha256"])
    assert len(seen_s44_idx) == 44 and len(batch_digests) == 8 and all(len(v) == 1 for v in batch_digests.values())

    ref_gate = {
        "unseen_24": [int(r["C_step"]) for r in uns_rows if r["arm"] == "v3_b_exit_base"],
        "asymmetric_24": [int(r["C_step_capped"]) for r in asym_rows if r["arm"] == "v3_b_exit_base"],
    }
    ref_ung = {
        "unseen_24": [int(r["C_step"]) for r in uns_rows if r["arm"] == "v3_ungated"],
        "asymmetric_24": [int(r["C_step_capped"]) for r in asym_rows if r["arm"] == "v3_ungated"],
    }

    def _assert_sens_summary_common(
        srow: dict[str, str],
        c_cap: np.ndarray,
        a_vals: list[int],
        b_vals: list[int],
        gaps: list[float],
        dg: np.ndarray,
        du: np.ndarray,
    ) -> None:
        assert float(srow["mean_A"]) == round(float(np.mean(a_vals)), 2)
        assert float(srow["mean_B"]) == round(float(np.mean(b_vals)), 2)
        assert float(srow["mean_C_capped"]) == round(float(c_cap.mean()), 2)
        assert float(srow["median_C_capped"]) == round(float(np.median(c_cap)), 2)
        assert float(srow["Gate_minus_Arm_mean"]) == round(float(dg.mean()), 2)
        assert float(srow["Gate_minus_Arm_median"]) == round(float(np.median(dg)), 2)
        assert srow["Gate_minus_Arm_FTM"] == f"{int((dg < 0).sum())}/{int((dg == 0).sum())}/{int((dg > 0).sum())}"
        excl_idx = int(np.argmin(dg))
        assert float(srow["Gate_minus_Arm_23scene_excl_mean"]) == round(float(np.delete(dg, excl_idx).mean()), 2)
        assert float(srow["Arm_minus_Ung_mean"]) == round(float(du.mean()), 2)
        assert float(srow["Arm_minus_Ung_median"]) == round(float(np.median(du)), 2)
        assert srow["Arm_minus_Ung_FTM"] == f"{int((du < 0).sum())}/{int((du == 0).sum())}/{int((du > 0).sum())}"
        assert srow["active_contacts_ep_fr"] == "0/0"
        assert srow["active_overlaps_ep_fr"] == "0/0"
        assert srow["all600_contacts_overlaps_fr"] == "0/0"
        assert abs(float(srow["min_literal_gap_mm"]) - min(gaps)) < 1e-2
        assert int(srow["scenes_below_8mm"]) == sum(1 for g in gaps if g < 8.0)

    # 9a. Recompute all 11 follow-up rows of interface_and_schedule_sensitivity_summary.csv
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
        gaps = [float(r["min_literal_gap_mm"]) for r in erows]
        dg = np.asarray(ref_gate[suite], dtype=float) - c_cap
        du = c_cap - np.asarray(ref_ung[suite], dtype=float)
        assert [int(r["delta_C_capped_Gate_minus_Arm"]) for r in erows] == dg.astype(int).tolist()
        assert [int(r["delta_C_capped_vs_v3_ungated"]) for r in erows] == du.astype(int).tolist()

        _assert_sens_summary_common(srow, c_cap, a_vals, b_vals, gaps, dg, du)

        assert int(srow["completed_B"]) == sum(int(r["completed_B"]) for r in erows)
        assert int(srow["completed_ABC"]) == sum(int(r["completed_ABC"]) for r in erows)
        assert int(srow["safe_completed_ABC"]) == sum(int(r["safe_completed_ABC"]) for r in erows)
        assert int(srow["safe_completed_ABC"]) == sum(int(r["safe_completed_6"]) for r in brows)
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
        else:
            assert srow["query_ferr_mean"] == ""

        assert float(srow["deferred_query_s"]) == round(sum(float(r["deferred_query_s"]) for r in brows), 2)
        assert float(srow["h12_committed_s"]) == round(sum(float(r["bridge_h12_committed_s"]) for r in brows), 2)
        assert float(srow["h20_committed_s"]) == round(sum(float(r["bridge_h20_committed_s"]) for r in brows), 2)
        assert float(srow["upstream_planning_s"]) == round(sum(float(r["upstream_planning_s"]) for r in brows), 2)
        assert float(srow["bridge_total_s"]) == round(sum(float(r["bridge_total_s"]) for r in brows), 2)
        assert float(srow["point_proj_s"]) == round(sum(float(r["point_proj_total_s"]) for r in brows), 2)
        assert float(srow["world_step_plus_glue_s"]) == round(sum(float(r["world_step_plus_glue_s"]) for r in brows), 2)
        assert float(srow["elapsed_s"]) == round(sum(float(r["internal_elapsed_s"]) for r in brows), 2)
        assert int(srow["total_osqp_calls_600"]) == sum(int(r["total_osqp_calls_600"]) for r in brows)
        assert int(srow["total_osqp_iters_600"]) == sum(int(r["total_osqp_iters_600"]) for r in brows)
        assert int(srow["soft_lp_calls_600"]) == sum(int(r["soft_lp_calls_600"]) for r in brows)

    # 9b. Recompute ALL 5 reference rows of interface_and_schedule_sensitivity_summary.csv bottom-up!
    ref_pairs = sorted(set(sens_sum.keys()) - set(followup_pairs))
    assert ref_pairs == [
        ("asymmetric_24", "v3_b_exit_base"),
        ("asymmetric_24", "v3_ungated"),
        ("unseen_24", "v3_b_exit_base"),
        ("unseen_24", "v3_exit_no_bridge"),
        ("unseen_24", "v3_ungated"),
    ], ref_pairs

    for suite, arm in ref_pairs:
        srow = sens_sum[(suite, arm)]
        assert int(srow["ferr_gate_defer_frames"]) == 0
        assert int(srow["screen_defers"]) == 0
        assert int(srow["h12_fail_defers"]) == 0
        assert float(srow["deferred_query_s"]) == 0.0
        if suite == "unseen_24" and arm in ("v3_ungated", "v3_b_exit_base"):
            erows = [r for r in uns_rows if r["arm"] == arm]
            trows = [r for r in uns_timing if r["arm"] == arm]
            c_cap = np.asarray([int(r["C_step"]) for r in erows], dtype=float)
            a_vals = [int(r["A_step"]) for r in erows]
            b_vals = [int(r["B_step"]) for r in erows]
            gaps = [float(r["min_literal_gap_mm"]) for r in erows]
            dg = np.asarray(ref_gate[suite], dtype=float) - c_cap
            du = c_cap - np.asarray(ref_ung[suite], dtype=float)
            _assert_sens_summary_common(srow, c_cap, a_vals, b_vals, gaps, dg, du)
            assert int(srow["completed_B"]) == 24 and int(srow["completed_ABC"]) == 24 and int(srow["safe_completed_ABC"]) == 24
            assert int(srow["entrance_occ_frames"]) == sum(int(r["entrance_occ_frames_stage1"]) for r in erows)
            qfs = [float(r["bridge_query_ferr"]) for r in erows if r["bridge_query_ferr"] != ""]
            assert int(srow["bridge_committed_entries"]) == len(qfs)
            assert int(srow["direct_no_bridge_B"]) == 24 - len(qfs)
            assert float(srow["query_ferr_mean"]) == round(float(np.mean(qfs)), 4)
            assert int(srow["h20_fallbacks"]) == sum(int(r["bridge_h20_triggered"]) for r in erows)
            assert float(srow["h12_committed_s"]) == round(sum(float(r["bridge_h12_query_s"]) for r in trows), 2)
            assert float(srow["h20_committed_s"]) == round(sum(float(r["bridge_h20_query_s"]) for r in trows), 2)
            assert float(srow["upstream_planning_s"]) == round(sum(float(r["upstream_planning_s"]) for r in trows), 2)
            assert float(srow["bridge_total_s"]) == round(sum(float(r["bridge_total_s"]) for r in trows), 2)
            assert float(srow["point_proj_s"]) == round(sum(float(r["point_proj_total_s"]) for r in trows), 2)
            assert float(srow["world_step_plus_glue_s"]) == round(sum(float(r["world_step_plus_glue_s"]) for r in trows), 2)
            assert float(srow["elapsed_s"]) == round(sum(float(r["internal_elapsed_s"]) for r in trows), 2)
            assert int(srow["total_osqp_calls_600"]) == sum(int(r["total_osqp_calls_600"]) for r in trows)
            assert int(srow["total_osqp_iters_600"]) == sum(int(r["total_osqp_iters_600"]) for r in trows)
            assert int(srow["soft_lp_calls_600"]) == sum(int(r["soft_lp_calls_600"]) for r in trows)
        elif suite == "unseen_24" and arm == "v3_exit_no_bridge":
            erows = [r for r in b14_rows if r["arm"] == "v3_exit_no_bridge"]
            f5 = next(r for r in fig5_rows if r["arm"] == "v3_exit_no_bridge")
            c_cap = np.asarray([int(r["C_step_capped"]) for r in erows], dtype=float)
            a_vals = [int(r["A_step"]) for r in erows if r["A_step"] != ""]
            b_vals = [int(r["B_step"]) for r in erows if r["B_step"] != ""]
            gaps = [float(r["min_literal_gap_mm"]) for r in erows]
            dg = np.asarray(ref_gate[suite], dtype=float) - c_cap
            du = c_cap - np.asarray(ref_ung[suite], dtype=float)
            _assert_sens_summary_common(srow, c_cap, a_vals, b_vals, gaps, dg, du)
            assert int(srow["completed_B"]) == sum(int(r["completed_B"]) for r in erows)
            assert int(srow["completed_ABC"]) == int(f5["completed_24"])
            assert int(srow["safe_completed_ABC"]) == int(f5["safe_completed_24"])
            assert int(srow["entrance_occ_frames"]) == int(f5["entrance_occ_frames_total"])
            assert int(srow["direct_no_bridge_B"]) == 24 and int(srow["bridge_committed_entries"]) == 0
            assert srow["query_ferr_mean"] == "" and int(srow["h20_fallbacks"]) == 0
            assert float(srow["h12_committed_s"]) == 0.0 and float(srow["h20_committed_s"]) == 0.0
            nb_batches = [sota14_proto["per_batch"][b]["v3_exit_no_bridge"] for b in ("u0", "u1", "u2", "u3")]
            assert float(srow["upstream_planning_s"]) == round(sum(float(x["upstream_planning_stage_seconds"]) for x in nb_batches), 2)
            assert float(srow["bridge_total_s"]) == round(sum(float(x["bridge_wall_seconds"]) for x in nb_batches), 2)
            assert float(srow["point_proj_s"]) == round(sum(float(x["qp_wall_seconds"]) for x in nb_batches), 2)
            assert float(srow["world_step_plus_glue_s"]) == round(
                sum(float(x["world_step_seconds"]) + float(x["residual_glue_seconds"]) for x in nb_batches), 2
            )
            assert abs(float(srow["elapsed_s"]) - float(f5["internal_elapsed_s"])) < 2e-2
            part_s = (
                float(srow["upstream_planning_s"])
                + float(srow["bridge_total_s"])
                + float(srow["point_proj_s"])
                + float(srow["world_step_plus_glue_s"])
            )
            assert abs(part_s - float(srow["elapsed_s"])) < 2e-2
            assert int(srow["total_osqp_calls_600"]) == sum(int(r["total_osqp_calls_600"]) for r in erows)
            assert int(srow["total_osqp_iters_600"]) == sum(int(r["total_osqp_iters_600"]) for r in erows)
            assert int(srow["soft_lp_calls_600"]) == sum(int(r["soft_lp_calls_600"]) for r in erows)
        elif suite == "asymmetric_24":
            erows = [r for r in asym_rows if r["arm"] == arm]
            trows = [r for r in asym_timing if r["arm"] == arm]
            c_cap = np.asarray([int(r["C_step_capped"]) for r in erows], dtype=float)
            a_vals = [int(r["A_step"]) for r in erows if r["A_step"] != ""]
            b_vals = [int(r["B_step"]) for r in erows if r["B_step"] != ""]
            gaps = [float(r["min_literal_gap_mm"]) for r in erows]
            dg = np.asarray(ref_gate[suite], dtype=float) - c_cap
            du = c_cap - np.asarray(ref_ung[suite], dtype=float)
            _assert_sens_summary_common(srow, c_cap, a_vals, b_vals, gaps, dg, du)
            assert int(srow["completed_B"]) == sum(int(r["completed_B"]) for r in erows)
            assert int(srow["completed_ABC"]) == sum(int(r["completed_ABC"]) for r in erows)
            assert int(srow["safe_completed_ABC"]) == sum(int(r["safe_completed"]) for r in erows)
            assert int(srow["entrance_occ_frames"]) == sum(int(r["entrance_occ_frames_stage1"]) for r in erows)
            assert int(srow["direct_no_bridge_B"]) == sum(int(r["direct_stageB_without_bridge"]) for r in erows)
            assert int(srow["bridge_committed_entries"]) == sum(int(r["bridge_attempted"]) for r in erows)
            qfs = [float(r["bridge_query_ferr"]) for r in erows if r["bridge_query_ferr"] != ""]
            assert float(srow["query_ferr_mean"]) == round(float(np.mean(qfs)), 4)
            assert int(srow["h20_fallbacks"]) == sum(int(r["bridge_h20_triggered"]) for r in erows)
            assert float(srow["h12_committed_s"]) == round(sum(float(r["bridge_h12_query_s"]) for r in trows), 2)
            assert float(srow["h20_committed_s"]) == round(sum(float(r["bridge_h20_query_s"]) for r in trows), 2)
            assert float(srow["upstream_planning_s"]) == round(sum(float(r["upstream_planning_s"]) for r in trows), 2)
            assert float(srow["bridge_total_s"]) == round(sum(float(r["bridge_total_s"]) for r in trows), 2)
            assert float(srow["point_proj_s"]) == round(sum(float(r["point_proj_total_s"]) for r in trows), 2)
            assert float(srow["world_step_plus_glue_s"]) == round(sum(float(r["world_step_plus_glue_s"]) for r in trows), 2)
            assert float(srow["elapsed_s"]) == round(sum(float(r["internal_elapsed_s"]) for r in trows), 2)
            assert int(srow["total_osqp_calls_600"]) == sum(int(r["total_osqp_calls_600"]) for r in trows)
            assert int(srow["total_osqp_iters_600"]) == sum(int(r["total_osqp_iters_600"]) for r in trows)
            assert int(srow["soft_lp_calls_600"]) == sum(int(r["soft_lp_calls_600"]) for r in trows)

    # 10. JSON snapshot & trajectory cross-validation against episode summary tables
    snap = datasets["fig1_panel_c_u0_ep4_snapshots.json"]
    fig6a_traj = datasets["fig6_panel_a_a2_ep0_trajectories.json"]
    u0_ep4_pp = uns_by_sa[("u0_ep4", "point_proj")]
    u0_ep4_ung = uns_by_sa[("u0_ep4", "v3_ungated")]
    u0_ep4_gate = uns_by_sa[("u0_ep4", "v3_b_exit_base")]
    assert int(snap["point_proj_reference_C_step"]) == int(u0_ep4_pp["C_step"])
    assert round(float(snap["v3_ungated"]["robot5_x_corr_m"]), 6) == 0.429666
    assert round(float(snap["v3_b_exit_base"]["robot5_x_corr_m"]), 6) == 0.491228
    for arm_k, ref_row in (("v3_ungated", u0_ep4_ung), ("v3_b_exit_base", u0_ep4_gate)):
        sd = snap[arm_k]
        assert sd["arm"] == arm_k and sd["scene_id"] == "u0_ep4"
        assert int(sd["handover_trigger_step_k"]) == int(ref_row["bridge_entry_root_frame"])
        assert int(sd["mission_completion_step_C"]) == int(ref_row["C_step"])
        assert int(sd["accepted_horizon_Hb"]) == int(ref_row["bridge_accepted_horizon"])
        assert sd["h12_status"] == ref_row["bridge_h12_status"]
        assert abs(float(sd["h12_query_seconds"]) - float(ref_row["bridge_h12_query_s"])) < 1e-4
        assert abs(float(sd["h20_query_seconds"]) - float(ref_row["bridge_h20_query_s"])) < 1e-4
        assert abs(float(sd["centroid_to_target_dist_m"]) - float(ref_row["bridge_public_center_dist_m"])) < 1e-5
        assert abs(float(sd["query_ferr"]) - float(ref_row["bridge_query_ferr"])) < 1e-5
        assert abs(float(sd["corridor_exit_x_m"]) - 0.60) < 1e-6
        assert abs(float(sd["robot5_x_corr_m"]) - float(ref_row["bridge_query_min_x_corr_m"])) < 1e-5
        assert sd["robot5_inside_corridor_exit"] is True
        assert abs(float(sd["team_longitudinal_spread_dx_m"]) - float(ref_row["bridge_query_spread_dx_m"])) < 1e-5
        assert len(sd["robot_positions_corr_m"]) == 5 and len(sd["rotated_stage_B_slots_corr_m"]) == 5
        for coord_key in (
            "upper_wall_inner_y_m",
            "lower_wall_inner_y_m",
            "centroid_corr_m",
            "target_corr_m",
            "robot_positions_corr_m",
            "rotated_stage_B_slots_corr_m",
            "preceding_25step_trail_corr_m",
        ):
            arr = np.asarray(sd[coord_key], dtype=float)
            assert np.all(np.isfinite(arr)) and float(np.max(np.abs(arr))) <= 5.0
        assert float(sd["lower_wall_inner_y_m"]) < float(sd["upper_wall_inner_y_m"])

    a2_ep0_pd = asym_by_sa[("a2_ep0", "pd_point_proj")]
    a2_ep0_gate = asym_by_sa[("a2_ep0", "v3_b_exit_base")]
    assert fig6a_traj["scene_id"] == "a2_ep0"
    assert abs(float(fig6a_traj["b_perp_m"]) - float(a2_ep0_gate["b_perp_m"])) < 1e-5
    assert abs(float(fig6a_traj["b_par_m"]) - float(a2_ep0_gate["b_par_m"])) < 1e-5
    assert abs(float(fig6a_traj["beta_0_deg"]) - float(a2_ep0_gate["beta_0_deg"])) < 1e-4
    for arm_k, ref_row, exp_end in (("pd_point_proj", a2_ep0_pd, 600), ("v3_b_exit_base", a2_ep0_gate, 379)):
        td = fig6a_traj[arm_k]
        assert isinstance(td["completed_ABC"], bool) and td["completed_ABC"] is bool(int(ref_row["completed_ABC"]))
        assert int(td["T_end_step"]) == int(ref_row["C_step_capped"]) == exp_end
        assert len(td["waypoints_ABC_m"]) == 3 and len(td["true_robot_gains"]) == 5
        assert sorted(round(float(g), 2) for g in td["true_robot_gains"]) == [0.4, 0.4, 1.0, 1.0, 1.0]
        traj_arr = np.asarray(td["trajectories_world_m"], dtype=float)
        walls_arr = np.asarray(td["wall_polygons_at_k_ref_m"], dtype=float)
        wps_arr = np.asarray(td["waypoints_ABC_m"], dtype=float)
        assert traj_arr.shape == (exp_end + 1, 5, 2)
        for arr in (traj_arr, walls_arr, wps_arr):
            assert np.all(np.isfinite(arr)) and float(np.max(np.abs(arr))) <= 5.0

    return actor_sha, pgnn_sha


def main() -> None:
    datasets = load_all_datasets(DATA_DIR)
    actor_sha, pgnn_sha = verify_all_loaded_datasets(datasets)
    print("ALL 17 BENCHMARK DATASETS (10,019 CELLS CROSS-CHECKED/RECOMPUTED/BOUNDED + KEY/SEED/RANGE INVARIANTS) & CHECKPOINT SHA-256 PASSED:")
    print(f"  - actor_seed22 full SHA-256 : {actor_sha}")
    print(f"  - Passage-GNN full SHA-256  : {pgnn_sha}")
    print("  - Fig. 1b 600x8 closed-form spatial schedule & Fig. 1c u0_ep4 snapshot cross-checked")
    print("  - Dev/Unseen 72+72 episode rows, 36 stage/b3 timing rows, Fig. 2 (24x8), Fig. 3 (72x13), Fig. 4 (3x11) recomputed")
    print("  - 14-arm 336 episode rows -> Fig. 5 (14x15) recomputed")
    print("  - Asymmetric 120 episode rows + 20 batch timing rows -> Fig. 6b (24x15) & Fig. 6a a2_ep0 cross-checked")
    print("  - Sensitivity 264 episode rows + 44 batch timing rows -> ALL 16x40 summary rows (11 follow-up + 5 reference) recomputed")


if __name__ == "__main__":
    main()
