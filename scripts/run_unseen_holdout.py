"""
Driver, input-lock verifier, and post-run audited evaluator for:
`unseen_seed_holdout_v1` — Precommitted 24-Scene (4 Batches x 6 Worlds) Unseen-Seed Holdout Verification.

Strictly read-only on `<WORKSPACE_ROOT>`. Never deletes or overwrites prior runs.
"""

from __future__ import annotations

import os

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

import csv
import numpy as np
from release_runtime import (
    is_complete_raw_run_archive,
    is_standalone_release,
    standalone_runtime_context,
    verify_release_manifest,
)

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CHS_WORKSPACE_ROOT", str(Path(__file__).resolve().parents[1])))
B0_DIR = Path(
    r"<ARCHIVE_ROOT>\b0_stage_b_exit_weight_control_v1"
)
B13_DIR = Path(
    r"<ARCHIVE_ROOT>\b1_b3_dev_extension_v1"
)
VENV_PY = (
    Path(sys.executable)
    if (ROOT / "protocols/RELEASE_MANIFEST.json").exists()
    else (
        (ROOT / ".venv/Scripts/python.exe")
        if (ROOT / ".venv/Scripts/python.exe").exists()
        else ((ROOT / ".venv/bin/python") if (ROOT / ".venv/bin/python").exists() else Path(sys.executable))
    )
)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
if (ROOT / "third_party/VMAS").exists():
    sys.path.insert(0, str(ROOT / "third_party/VMAS"))
sys.path.insert(0, str(HERE))

from common_eval import (  # noqa: E402
    ARM_CHOICES,
    compare_paired_lists,
    evaluate_single_run,
    run_custom_job,
    run_subprocess_with_telemetry,
    scene_geometry_hashes,
    sha256_file,
    verify_paired_inputs_across_runs,
)

P_ARM = "point_proj_serial_gpu0"
U_ARM = "v3_ungated_serial_gpu0"
G_ARM = "v3_b_exit_base_serial_gpu0"

# Precommitted unseen batches and counterbalanced non-repeating arm schedule (P,U,G -> U,G,P -> G,P,U -> P,G,U)
PRECOMMITTED_BATCHES = [
    {
        "batch": "u0",
        "scene_seed": 847531201,
        "fault_seed": 947531201,
        "arm_order": [P_ARM, U_ARM, G_ARM],
    },
    {
        "batch": "u1",
        "scene_seed": 847531202,
        "fault_seed": 947531202,
        "arm_order": [U_ARM, G_ARM, P_ARM],
    },
    {
        "batch": "u2",
        "scene_seed": 847531203,
        "fault_seed": 947531203,
        "arm_order": [G_ARM, P_ARM, U_ARM],
    },
    {
        "batch": "u3",
        "scene_seed": 847531204,
        "fault_seed": 947531204,
        "arm_order": [P_ARM, G_ARM, U_ARM],
    },
]

OUT_DIR = Path(os.environ.get("CHS_HOLDOUT_OUT_DIR", str(ROOT / "outputs/unseen_seed_holdout")))
STANDALONE_LOCK_PATH = ROOT / "protocols/unseen_seed_holdout_input_lock.json"
LOCK_PATH = STANDALONE_LOCK_PATH if STANDALONE_LOCK_PATH.exists() else (HERE / "input_lock.json")
MANIFEST_PATH = OUT_DIR / "driver_manifest.json"
SUMMARY_PATH = OUT_DIR / "holdout_summary.json"


def build_schedule() -> list[dict]:
    jobs = []
    idx = 0
    for b in PRECOMMITTED_BATCHES:
        for arm in b["arm_order"]:
            jobs.append(
                {
                    "index": idx,
                    "batch": b["batch"],
                    "scene_seed": b["scene_seed"],
                    "fault_seed": b["fault_seed"],
                    "arm_mode": arm,
                    "gpu": 0,
                    "run_name": f"{b['batch']}_{arm}",
                }
            )
            idx += 1
    # Verify zero consecutive identical arms
    for i in range(1, len(jobs)):
        assert jobs[i]["arm_mode"] != jobs[i - 1]["arm_mode"]
    return jobs


def locked_script_paths() -> dict[str, Path]:
    return {
        "protocol_md": HERE / "PROTOCOL.md",
        "common_eval_py": HERE / "common_eval.py",
        "run_holdout_py": Path(__file__).resolve(),
        "b0_run_serial_control_py": B0_DIR / "run_serial_control.py",
    }


def write_input_lock() -> dict:
    from research.native_24scene_mechanism_ablation_v1.common import hashes, verify

    if LOCK_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing precommitted lock: {LOCK_PATH}")
    verify()
    ws_hashes = hashes()
    script_hashes = {k: sha256_file(p) for k, p in locked_script_paths().items()}
    payload = {
        "experiment": "unseen_seed_holdout_v1",
        "physical_gpu": 0,
        "episodes_per_batch": 6,
        "horizon": 600,
        "actor": "actor_seed22",
        "precommitted_batches": PRECOMMITTED_BATCHES,
        "schedule": build_schedule(),
        "script_sha256": script_hashes,
        "workspace_locked_file_count": len(ws_hashes),
        "workspace_hashes": ws_hashes,
    }
    LOCK_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def verify_input_lock() -> dict:
    if is_standalone_release(ROOT):
        verify_release_manifest(ROOT)
        lock = json.loads(LOCK_PATH.read_text(encoding='utf-8'))
        assert build_schedule() == lock['schedule'], 'Precommitted schedule drifted!'
        return lock
    from research.native_24scene_mechanism_ablation_v1.common import hashes, verify

    assert LOCK_PATH.exists(), f"Missing precommitted lock file: {LOCK_PATH}"
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    verify()
    assert hashes() == lock["workspace_hashes"], "Workspace locked file hashes drifted!"
    cur_scripts = {k: sha256_file(p) for k, p in locked_script_paths().items()}
    assert cur_scripts == lock["script_sha256"], f"Script/protocol hashes drifted: {cur_scripts} vs {lock['script_sha256']}"
    assert build_schedule() == lock["schedule"], "Precommitted schedule drifted!"
    return lock


def run_driver() -> None:
    lock = verify_input_lock()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logs_dir = OUT_DIR / "logs"
    tel_dir = OUT_DIR / "telemetry"
    logs_dir.mkdir(parents=True, exist_ok=True)
    tel_dir.mkdir(parents=True, exist_ok=True)

    schedule = lock["schedule"]
    manifest = {
        "experiment": "unseen_seed_holdout_v1",
        "total_jobs": len(schedule),
        "completed_jobs": 0,
        "runs": {},
    }
    t0_all = perf_counter()
    for job in schedule:
        verify_input_lock()
        rname = job["run_name"]
        run_dir = OUT_DIR / "runs" / rname
        if run_dir.exists():
            raise FileExistsError(f"Run directory already exists before launch: {run_dir}")
        cmd = [
            str(VENV_PY),
            str(Path(__file__).resolve()),
            "--worker",
            rname,
            str(job["index"]),
            str(job["scene_seed"]),
            str(job["fault_seed"]),
            job["arm_mode"],
            str(job["gpu"]),
        ]
        print(
            f"[holdout {job['index'] + 1}/{len(schedule)}] Launching {rname} "
            f"(scene={job['scene_seed']}, fault={job['fault_seed']})...",
            flush=True,
        )
        tel_summary = run_subprocess_with_telemetry(
            cmd=cmd,
            log_path=logs_dir / f"{rname}.log",
            telemetry_path=tel_dir / f"{rname}_telemetry.json",
            gpu=job["gpu"],
            sample_interval_s=5.0,
        )
        manifest["runs"][rname] = {
            "job": job,
            "returncode": tel_summary["returncode"],
            "subprocess_wall_seconds": tel_summary["subprocess_wall_seconds"],
            "telemetry_summary": tel_summary,
        }
        if tel_summary["returncode"] == 0:
            manifest["completed_jobs"] += 1
        manifest["driver_elapsed_seconds"] = perf_counter() - t0_all
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"[holdout {job['index'] + 1}/{len(schedule)}] Finished {rname}: "
            f"rc={tel_summary['returncode']}, wall={tel_summary['subprocess_wall_seconds']:.2f}s",
            flush=True,
        )

    verify_input_lock()


def _aggregate_arm_across_batches(batch_dicts: list[dict], subproc_walls: list[float]) -> dict:
    completed = int(sum(d["completed"] for d in batch_dicts))
    A_all = [x for d in batch_dicts for x in d["A_frames"]]
    B_att_all = [x for d in batch_dicts for x in d["B_att_frames"]]
    B_all = [x for d in batch_dicts for x in d["B_frames"]]
    C_all = [x for d in batch_dicts for x in d["C_frames"]]
    cap_C_all = [x for d in batch_dicts for x in d["capped_C_frames"]]
    act_con_all = [x for d in batch_dicts for x in d["contact_frames_per_ep"]]
    all600_con_all = [x for d in batch_dicts for x in d["all600_contact_frames_per_ep"]]
    act_ov_all = [x for d in batch_dicts for x in d["overlap_frames_per_ep"]]
    all600_ov_all = [x for d in batch_dicts for x in d["all600_overlap_frames_per_ep"]]
    gaps_mm_all = [x for d in batch_dicts for x in d["min_literal_gap_mm_per_ep"]]
    q_ferrs = [x for d in batch_dicts for x in d["query_time_bridge_ferr_per_ep"] if x is not None]

    rej_counter: Counter = Counter()
    qp_stat_all600: Counter = Counter()
    qp_stat_act: Counter = Counter()
    for d in batch_dicts:
        rej_counter.update(d["bridge_h12_reject_reasons"])
        qp_stat_all600.update(d["qp_status_counts_all600"])
        qp_stat_act.update(d["qp_status_counts_active"])

    valid_A = [x for x in A_all if x is not None]
    valid_B = [x for x in B_all if x is not None]
    return {
        "total_scenes": len(cap_C_all),
        "completed": completed,
        "incomplete": len(cap_C_all) - completed,
        "mean_A": float(np.mean(valid_A)) if valid_A else None,
        "mean_B_att": float(np.mean(B_att_all)),
        "mean_B": float(np.mean(valid_B)) if valid_B else None,
        "mean_C": float(np.mean(cap_C_all)),
        "median_C": float(np.median(cap_C_all)),
        "capped_C_frames": cap_C_all,
        "C_frames": C_all,
        "contact_scenes": int(sum(x > 0 for x in act_con_all)),
        "contact_frames": int(sum(act_con_all)),
        "contact_frames_per_scene": act_con_all,
        "all600_contact_scenes": int(sum(x > 0 for x in all600_con_all)),
        "all600_contact_frames": int(sum(all600_con_all)),
        "all600_contact_frames_per_scene": all600_con_all,
        "overlap_scenes": int(sum(x > 0 for x in act_ov_all)),
        "overlap_frames": int(sum(act_ov_all)),
        "overlap_frames_per_scene": act_ov_all,
        "act_overlap_sub_frames": int(sum(d["act_overlap_sub_frames"] for d in batch_dicts)),
        "act_overlap_end_frames": int(sum(d["act_overlap_end_frames"] for d in batch_dicts)),
        "all600_overlap_scenes": int(sum(x > 0 for x in all600_ov_all)),
        "all600_overlap_frames": int(sum(all600_ov_all)),
        "all600_overlap_frames_per_scene": all600_ov_all,
        "all600_overlap_sub_frames": int(sum(d["all600_overlap_sub_frames"] for d in batch_dicts)),
        "all600_overlap_end_frames": int(sum(d["all600_overlap_end_frames"] for d in batch_dicts)),
        "min_literal_gap_mm": float(min(gaps_mm_all)),
        "min_literal_gap_mm_per_scene": gaps_mm_all,
        "scenes_below_qp_nominal_8mm_target": int(sum(g < 8.0 for g in gaps_mm_all)),
        "mean_query_time_bridge_ferr": float(np.mean(q_ferrs)) if q_ferrs else None,
        "bridge_h12_event_count": int(sum(d["bridge_h12_event_count"] for d in batch_dicts)),
        "bridge_h20_count": int(sum(d["bridge_h20_count"] for d in batch_dicts)),
        "bridge_h12_reject_reasons": dict(rej_counter),
        "bridge_h12_query_seconds": float(sum(d["bridge_h12_query_seconds"] for d in batch_dicts)),
        "bridge_h20_query_seconds": float(sum(d["bridge_h20_query_seconds"] for d in batch_dicts)),
        "bridge_wall_seconds": float(sum(d["bridge_wall_seconds"] for d in batch_dicts)),
        "bridge_active_world_roots": int(sum(d["bridge_active_world_roots"] for d in batch_dicts)),
        "bridge_all_accepted": all(d["bridge_all_accepted"] for d in batch_dicts),
        "qp_wall_seconds": float(sum(d["qp_wall_seconds"] for d in batch_dicts)),
        "qp_triggered_wall_seconds": float(sum(d["qp_triggered_wall_seconds"] for d in batch_dicts)),
        "qp_triggered_frames_all600": int(sum(d["qp_triggered_frames_all600"] for d in batch_dicts)),
        "qp_triggered_frames_active": int(sum(d["qp_triggered_frames_active"] for d in batch_dicts)),
        "qp_solver_calls_all600": int(sum(d["qp_solver_calls_all600"] for d in batch_dicts)),
        "qp_solver_calls_active": int(sum(d["qp_solver_calls_active"] for d in batch_dicts)),
        "qp_total_iterations_all600": int(sum(d["qp_total_iterations_all600"] for d in batch_dicts)),
        "qp_max_iterations": int(max(d["qp_max_iterations"] for d in batch_dicts)),
        "qp_status_counts_all600": dict(qp_stat_all600),
        "qp_status_counts_active": dict(qp_stat_act),
        "active_qp_mod_frames": int(sum(d["active_qp_mod_frames"] for d in batch_dicts)),
        "all600_qp_mod_frames": int(sum(d["all600_qp_mod_frames"] for d in batch_dicts)),
        "upstream_planning_stage_seconds": float(sum(d["upstream_planning_stage_seconds"] for d in batch_dicts)),
        "world_step_seconds": float(sum(d["world_step_seconds"] for d in batch_dicts)),
        "residual_glue_seconds": float(sum(d["residual_glue_seconds"] for d in batch_dicts)),
        "elapsed_seconds": float(sum(d["elapsed_seconds"] for d in batch_dicts)),
        "subprocess_wall_seconds": float(sum(subproc_walls)) if subproc_walls else None,
    }


def _pair_compare_from_agg(cand: dict, ref: dict, labels: list[str], is_batch: bool = False) -> dict:
    c_key = "contact_frames_per_ep" if is_batch else "contact_frames_per_scene"
    o_key = "overlap_frames_per_ep" if is_batch else "overlap_frames_per_scene"
    g_key = "min_literal_gap_mm_per_ep" if is_batch else "min_literal_gap_mm_per_scene"
    c600_key = "all600_contact_frames_per_ep" if is_batch else "all600_contact_frames_per_scene"
    o600_key = "all600_overlap_frames_per_ep" if is_batch else "all600_overlap_frames_per_scene"

    out = compare_paired_lists(
        cand_C=cand["capped_C_frames"],
        ref_C=ref["capped_C_frames"],
        cand_contacts=cand[c_key],
        ref_contacts=ref[c_key],
        cand_overlaps=cand[o_key],
        ref_overlaps=ref[o_key],
        cand_gaps_mm=cand[g_key],
        ref_gaps_mm=ref[g_key],
        scene_labels=labels,
        cand_h20=cand["bridge_h20_count"],
        ref_h20=ref["bridge_h20_count"],
        cand_h12_sec=cand["bridge_h12_query_seconds"],
        ref_h12_sec=ref["bridge_h12_query_seconds"],
        cand_h20_sec=cand["bridge_h20_query_seconds"],
        ref_h20_sec=ref["bridge_h20_query_seconds"],
        cand_bridge_sec=cand["bridge_wall_seconds"],
        ref_bridge_sec=ref["bridge_wall_seconds"],
        cand_up_sec=cand["upstream_planning_stage_seconds"],
        ref_up_sec=ref["upstream_planning_stage_seconds"],
        cand_qp_sec=cand["qp_wall_seconds"],
        ref_qp_sec=ref["qp_wall_seconds"],
        cand_el_sec=cand["elapsed_seconds"],
        ref_el_sec=ref["elapsed_seconds"],
    )
    # Also attach 600-frame contact/overlap win-tie-loss
    n = len(labels)
    c6_imp = [labels[i] for i in range(n) if cand[c600_key][i] < ref[c600_key][i]]
    c6_deg = [labels[i] for i in range(n) if cand[c600_key][i] > ref[c600_key][i]]
    o6_imp = [labels[i] for i in range(n) if cand[o600_key][i] < ref[o600_key][i]]
    o6_deg = [labels[i] for i in range(n) if cand[o600_key][i] > ref[o600_key][i]]
    out["all600_contact_win_tie_loss"] = {
        "net_contact_frames_diff": int(sum(cand[c600_key]) - sum(ref[c600_key])),
        "improved_scenes": c6_imp,
        "tied_count": n - len(c6_imp) - len(c6_deg),
        "degraded_scenes": c6_deg,
    }
    out["all600_overlap_win_tie_loss"] = {
        "net_overlap_frames_diff": int(sum(cand[o600_key]) - sum(ref[o600_key])),
        "improved_scenes": o6_imp,
        "tied_count": n - len(o6_imp) - len(o6_deg),
        "degraded_scenes": o6_deg,
    }
    return out


def evaluate_holdout() -> dict:
    lock = verify_input_lock()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {"runs": {}}

    per_batch: dict[str, dict] = {}
    paired_checks: dict[str, bool] = {}
    holdout_geom_hashes: list[str] = []

    for b in PRECOMMITTED_BATCHES:
        bkey = b["batch"]
        run_roots = [OUT_DIR / "runs" / f"{bkey}_{arm}" for arm in ARM_CHOICES]
        paired_checks[bkey] = verify_paired_inputs_across_runs(run_roots)
        per_batch[bkey] = {}
        for arm in ARM_CHOICES:
            rname = f"{bkey}_{arm}"
            ev = evaluate_single_run(OUT_DIR / "runs" / rname)
            if rname in manifest.get("runs", {}):
                ev["subprocess_wall_seconds"] = manifest["runs"][rname]["subprocess_wall_seconds"]
                ev["telemetry_summary"] = manifest["runs"][rname]["telemetry_summary"]
            per_batch[bkey][arm] = ev
        holdout_geom_hashes.extend(per_batch[bkey][P_ARM]["scene_geometry_hashes"])
        b_labels = [f"{bkey}_ep{ep}" for ep in range(6)]
        per_batch[bkey]["paired_comparisons"] = {
            "gate_vs_point_proj": _pair_compare_from_agg(
                per_batch[bkey][G_ARM], per_batch[bkey][P_ARM], b_labels, is_batch=True
            ),
            "gate_vs_v3_ungated": _pair_compare_from_agg(
                per_batch[bkey][G_ARM], per_batch[bkey][U_ARM], b_labels, is_batch=True
            ),
            "v3_ungated_vs_point_proj": _pair_compare_from_agg(
                per_batch[bkey][U_ARM], per_batch[bkey][P_ARM], b_labels, is_batch=True
            ),
        }

    # Check geometry hash uniqueness across u0..u3 and disjointness from b0..b3 dev scenes
    dev_geom_hashes: list[str] = []
    dev_csv = ROOT / "data/dev_24scenes_episode_summary.csv"
    has_raw_dev = is_complete_raw_run_archive(B0_DIR / f"runs/b0_{P_ARM}") and all(
        is_complete_raw_run_archive(B13_DIR / f"runs/b{b_idx}_{P_ARM}") for b_idx in (1, 2, 3)
    )
    if has_raw_dev:
        for b_idx in range(4):
            dev_root = B0_DIR / f"runs/b0_{P_ARM}" if b_idx == 0 else B13_DIR / f"runs/b{b_idx}_{P_ARM}"
            dev_geom_hashes.extend(scene_geometry_hashes(dev_root))
    elif dev_csv.exists():
        with dev_csv.open("r", encoding="utf-8", newline="") as fh:
            dev_geom_hashes = [r["scene_geometry_sha256"] for r in csv.DictReader(fh) if r["arm"] == "point_proj"]

    unique_holdout_count = len(set(holdout_geom_hashes))
    unique_dev_count = len(set(dev_geom_hashes))
    overlap_with_dev = len(set(holdout_geom_hashes) & set(dev_geom_hashes))
    assert unique_holdout_count == 24, f"Expected 24 unique unseen scenes, got {unique_holdout_count}"
    assert unique_dev_count == 24, f"Expected 24 unique dev scenes, got {unique_dev_count}"
    assert overlap_with_dev == 0, f"Unseen holdout overlapped {overlap_with_dev} dev scenes!"

    # 24-scene aggregation
    agg_24: dict[str, dict] = {}
    for arm in ARM_CHOICES:
        b_list = [per_batch[b["batch"]][arm] for b in PRECOMMITTED_BATCHES]
        sw_list = [
            manifest["runs"][f"{b['batch']}_{arm}"]["subprocess_wall_seconds"]
            for b in PRECOMMITTED_BATCHES
            if f"{b['batch']}_{arm}" in manifest.get("runs", {})
        ]
        agg_24[arm] = _aggregate_arm_across_batches(b_list, sw_list)

    all_labels = [f"{b['batch']}_ep{ep}" for b in PRECOMMITTED_BATCHES for ep in range(6)]
    agg_paired = {
        "gate_vs_point_proj": _pair_compare_from_agg(agg_24[G_ARM], agg_24[P_ARM], all_labels, is_batch=False),
        "gate_vs_v3_ungated": _pair_compare_from_agg(agg_24[G_ARM], agg_24[U_ARM], all_labels, is_batch=False),
        "v3_ungated_vs_point_proj": _pair_compare_from_agg(agg_24[U_ARM], agg_24[P_ARM], all_labels, is_batch=False),
    }

    # Per-scene 24-row table
    per_scene_table = []
    for b in PRECOMMITTED_BATCHES:
        bkey = b["batch"]
        dp, du, dg = per_batch[bkey][P_ARM], per_batch[bkey][U_ARM], per_batch[bkey][G_ARM]
        for ep in range(6):
            bp = dp["bridge_per_ep"][ep]
            bu = du["bridge_per_ep"][ep]
            bg = dg["bridge_per_ep"][ep]
            per_scene_table.append(
                {
                    "scene": f"{bkey}_ep{ep}",
                    "C_frames": {
                        "point_proj": dp["C_frames"][ep],
                        "v3_ungated": du["C_frames"][ep],
                        "v3_b_exit_base": dg["C_frames"][ep],
                        "capped_point_proj": dp["capped_C_frames"][ep],
                        "capped_v3_ungated": du["capped_C_frames"][ep],
                        "capped_v3_b_exit_base": dg["capped_C_frames"][ep],
                        "diff_gate_vs_pp": dg["capped_C_frames"][ep] - dp["capped_C_frames"][ep],
                        "diff_gate_vs_ung": dg["capped_C_frames"][ep] - du["capped_C_frames"][ep],
                    },
                    "active_contact_frames": {
                        "point_proj": dp["contact_frames_per_ep"][ep],
                        "v3_ungated": du["contact_frames_per_ep"][ep],
                        "v3_b_exit_base": dg["contact_frames_per_ep"][ep],
                    },
                    "active_overlap_frames": {
                        "point_proj": dp["overlap_frames_per_ep"][ep],
                        "v3_ungated": du["overlap_frames_per_ep"][ep],
                        "v3_b_exit_base": dg["overlap_frames_per_ep"][ep],
                    },
                    "min_literal_gap_mm": {
                        "point_proj": round(dp["min_literal_gap_mm_per_ep"][ep], 6),
                        "v3_ungated": round(du["min_literal_gap_mm_per_ep"][ep], 6),
                        "v3_b_exit_base": round(dg["min_literal_gap_mm_per_ep"][ep], 6),
                        "diff_gate_vs_pp": round(
                            dg["min_literal_gap_mm_per_ep"][ep] - dp["min_literal_gap_mm_per_ep"][ep], 6
                        ),
                        "diff_gate_vs_ung": round(
                            dg["min_literal_gap_mm_per_ep"][ep] - du["min_literal_gap_mm_per_ep"][ep], 6
                        ),
                    },
                    "bridge": {
                        "point_proj_ferr": bp["query_time_bridge_ferr"] if bp else None,
                        "v3_ungated_ferr": bu["query_time_bridge_ferr"] if bu else None,
                        "v3_b_exit_base_ferr": bg["query_time_bridge_ferr"] if bg else None,
                        "point_proj_h20": bp["h20_triggered"] if bp else False,
                        "v3_ungated_h20": bu["h20_triggered"] if bu else False,
                        "v3_b_exit_base_h20": bg["h20_triggered"] if bg else False,
                        "point_proj_h12_sec": round(bp["h12_query_seconds"], 4) if bp else 0.0,
                        "point_proj_h20_sec": round(bp["h20_query_seconds"], 4) if bp else 0.0,
                        "v3_ungated_h12_sec": round(bu["h12_query_seconds"], 4) if bu else 0.0,
                        "v3_ungated_h20_sec": round(bu["h20_query_seconds"], 4) if bu else 0.0,
                        "v3_b_exit_base_h12_sec": round(bg["h12_query_seconds"], 4) if bg else 0.0,
                        "v3_b_exit_base_h20_sec": round(bg["h20_query_seconds"], 4) if bg else 0.0,
                    },
                }
            )

    summary = {
        "experiment": "unseen_seed_holdout_v1",
        "locked_workspace_verified": True,
        "input_lock_verified": True,
        "precommitted_batches": lock["precommitted_batches"],
        "paired_scene_and_fault_tapes_exact": paired_checks,
        "scene_geometry_uniqueness": {
            "holdout_unique_scenes": unique_holdout_count,
            "dev_b0_b3_unique_scenes": unique_dev_count,
            "overlap_with_dev_b0_b3": overlap_with_dev,
        },
        "aggregate_24_scenes": agg_24,
        "aggregate_24_paired_comparisons": agg_paired,
        "per_batch": per_batch,
        "per_scene_24": per_scene_table,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved holdout summary to {SUMMARY_PATH}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--worker", nargs=6, metavar=("RUN_NAME", "INDEX", "SCENE_SEED", "FAULT_SEED", "ARM_MODE", "GPU"))
    args = parser.parse_args()

    if args.lock_only:
        payload = write_input_lock()
        print(
            f"Locked unseen_seed_holdout_v1 ({payload['workspace_locked_file_count']} workspace files, "
            f"{len(payload['schedule'])} scheduled jobs) -> {LOCK_PATH}",
            flush=True,
        )
        return

    if args.worker:
        rname, idx_s, s_seed_s, f_seed_s, arm_mode, gpu_s = args.worker
        verify_input_lock()
        run_custom_job(
            run_name=rname,
            index=int(idx_s),
            scene_seed=int(s_seed_s),
            fault_seed=int(f_seed_s),
            arm_mode=arm_mode,
            gpu=int(gpu_s),
            output_base_dir=OUT_DIR,
        )
        return

    if args.eval_only:
        evaluate_holdout()
        return

    run_driver()
    evaluate_holdout()


if __name__ == "__main__":
    main()
