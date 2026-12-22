"""
Driver, input-lock verifier, and post-run audited evaluator for:
`b3_repeated_timing_audit_v1` — Dedicated Counterbalanced 3x3 Alternating Timing & Telemetry Audit on `b3`.

Preserves the original `b1_b3_dev_extension_v1/runs/b3_*` archives (`228.01 s`, `265.03 s`, `357.75 s`) untouched
and reports them alongside the 3 fresh counterbalanced repeats (`r1, r2, r3`).
Strictly read-only on `<WORKSPACE_ROOT>`.
"""

from __future__ import annotations

import os

import argparse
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
HOLDOUT_DIR = Path(
    r"<ARCHIVE_ROOT>\unseen_seed_holdout_v1"
)
B0_DIR = Path(
    r"<ARCHIVE_ROOT>\b0_stage_b_exit_weight_control_v1"
)
B13_DIR = Path(
    r"<ARCHIVE_ROOT>\b1_b3_dev_extension_v1"
)
FROZEN_B3_PP = ROOT / "research/native_24scene_mechanism_ablation_v1/runs/b3_point_proj"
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
sys.path.insert(0, str(HOLDOUT_DIR))

from common_eval import (  # noqa: E402
    ARM_CHOICES,
    check_archive_equivalence,
    evaluate_single_run,
    run_custom_job,
    run_subprocess_with_telemetry,
    sha256_file,
    verify_paired_inputs_across_runs,
)

P_ARM = "point_proj_serial_gpu0"
U_ARM = "v3_ungated_serial_gpu0"
G_ARM = "v3_b_exit_base_serial_gpu0"

B3_SCENE_SEED = 827530904
B3_FAULT_SEED = 927530904

# 3x3 Latin square counterbalanced schedule: every arm runs once in slot 1, 2, 3; zero back-to-back repeats
REPEAT_BLOCKS = [
    {"repeat": "r1", "arm_order": [P_ARM, U_ARM, G_ARM]},
    {"repeat": "r2", "arm_order": [U_ARM, G_ARM, P_ARM]},
    {"repeat": "r3", "arm_order": [G_ARM, P_ARM, U_ARM]},
]

OUT_DIR = Path(os.environ.get("CHS_B3_OUT_DIR", str(ROOT / "outputs/b3_timing_audit")))
STANDALONE_LOCK_PATH = ROOT / "protocols/b3_timing_audit_input_lock.json"
LOCK_PATH = STANDALONE_LOCK_PATH if STANDALONE_LOCK_PATH.exists() else (HERE / "input_lock.json")
MANIFEST_PATH = OUT_DIR / "driver_manifest.json"
SUMMARY_PATH = OUT_DIR / "b3_timing_audit_summary.json"


def build_schedule() -> list[dict]:
    jobs = []
    idx = 0
    for blk in REPEAT_BLOCKS:
        rkey = blk["repeat"]
        for slot_idx, arm in enumerate(blk["arm_order"], start=1):
            jobs.append(
                {
                    "index": idx,
                    "repeat": rkey,
                    "slot_in_block": slot_idx,
                    "scene_seed": B3_SCENE_SEED,
                    "fault_seed": B3_FAULT_SEED,
                    "arm_mode": arm,
                    "gpu": 0,
                    "run_name": f"b3_{rkey}_{arm}",
                }
            )
            idx += 1
    for i in range(1, len(jobs)):
        assert jobs[i]["arm_mode"] != jobs[i - 1]["arm_mode"]
    return jobs


def locked_script_paths() -> dict[str, Path]:
    return {
        "protocol_md": HERE / "PROTOCOL.md",
        "common_eval_py": HOLDOUT_DIR / "common_eval.py",
        "run_b3_timing_py": Path(__file__).resolve(),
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
        "experiment": "b3_repeated_timing_audit_v1",
        "target_batch": "b3",
        "scene_seed": B3_SCENE_SEED,
        "fault_seed": B3_FAULT_SEED,
        "physical_gpu": 0,
        "repeat_blocks": REPEAT_BLOCKS,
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
        "experiment": "b3_repeated_timing_audit_v1",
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
            f"[b3_timing {job['index'] + 1}/{len(schedule)}] Launching {rname} "
            f"(repeat={job['repeat']}, slot={job['slot_in_block']})...",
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
            f"[b3_timing {job['index'] + 1}/{len(schedule)}] Finished {rname}: "
            f"rc={tel_summary['returncode']}, wall={tel_summary['subprocess_wall_seconds']:.2f}s",
            flush=True,
        )

    verify_input_lock()


def bucket_100_stage_timings(run_root: Path) -> dict:
    from research.native_24scene_mechanism_ablation_v1.common import load, read

    native_dir = run_root / "source_reproduced/runs/neither"
    strong_dir = native_dir / "native_run/strongest_arm"
    tb = read(native_dir / "timing.json")
    jp = read(strong_dir / "joint_projection.json")
    cb = load(native_dir / "capture_bridge_trace.npz")
    assert len(tb) == 600 and len(jp) == 3600

    up_100 = []
    br_100 = []
    qp_100 = []
    qp_calls_100 = []
    for b_idx in range(6):
        f0, f1 = b_idx * 100, (b_idx + 1) * 100
        up_100.append(round(float(sum(tb[f]["original_planning_seconds"] for f in range(f0, f1))), 3))
        br_100.append(round(float(cb["elapsed_seconds"][f0:f1, 0].sum()), 3))
        j0, j1 = f0 * 6, f1 * 6
        qp_100.append(round(float(sum(jp[j]["elapsed_seconds"] for j in range(j0, j1))), 3))
        qp_calls_100.append(int(sum(len(jp[j]["solver"]) for j in range(j0, j1))))
    return {
        "upstream_planning_100_buckets_s": up_100,
        "bridge_100_buckets_s": br_100,
        "qp_100_buckets_s": qp_100,
        "sum_up_br_qp_100_buckets_s": [
            round(u + b + q, 3) for u, b, q in zip(up_100, br_100, qp_100)
        ],
        "qp_solver_calls_100_buckets": qp_calls_100,
    }


def inspect_b3_v3_divergence(ung_root: Path, gate_root: Path) -> list[dict]:
    from research.native_24scene_mechanism_ablation_v1.common import load

    tu = load(next((ung_root / "source_reproduced/runs/neither/native_run/strongest_arm").glob("task_preserving*.npz")))
    tg = load(next((gate_root / "source_reproduced/runs/neither/native_run/strongest_arm").glob("task_preserving*.npz")))
    rows = []
    for ep in range(6):
        act_diff = np.linalg.norm(tu["action"][ep] - tg["action"][ep], axis=-1)
        pos_diff = np.linalg.norm(tu["positions"][ep] - tg["positions"][ep], axis=-1)
        # Max across the 5 robots per frame
        act_max = act_diff.max(axis=-1)
        pos_max = pos_diff.max(axis=-1)
        f_act0 = np.where(act_max > 0.0)[0]
        f_act1e4 = np.where(act_max > 1e-4)[0]
        f_pos1mm = np.where(pos_max > 1e-3)[0]
        rows.append(
            {
                "episode": ep,
                "first_action_diff_gt_0_frame": int(f_act0[0]) if len(f_act0) else None,
                "first_action_diff_gt_1e4_frame": int(f_act1e4[0]) if len(f_act1e4) else None,
                "first_pos_diff_gt_1mm_frame": int(f_pos1mm[0]) if len(f_pos1mm) else None,
            }
        )
    return rows


def _stat_series(vals: list[float]) -> dict | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=float)
    return {
        "n": len(vals),
        "values": [round(float(v), 4) for v in vals],
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.median(arr)), 4),
        "std_ddof0": round(float(arr.std(ddof=0)), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def evaluate_b3_timing() -> dict:
    lock = verify_input_lock()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {"runs": {}}
    has_hist_b13 = (B13_DIR / "b1_b3_serial_extension_summary.json").exists() and all(
        is_complete_raw_run_archive(B13_DIR / "runs" / f"b3_{arm}") for arm in ARM_CHOICES
    )
    r0_original: dict[str, dict] = {}
    if has_hist_b13:
        orig_summary = json.loads((B13_DIR / "b1_b3_serial_extension_summary.json").read_text(encoding="utf-8"))
        for arm in ARM_CHOICES:
            orig_name = f"b3_{arm}"
            orig_root = B13_DIR / "runs" / orig_name
            ev = evaluate_single_run(orig_root)
            ev["subprocess_wall_seconds"] = orig_summary["subprocess_wall_seconds"][orig_name]
            ev["telemetry_summary"] = None
            ev["stage_100_buckets"] = bucket_100_stage_timings(orig_root)
            r0_original[arm] = ev

    # Evaluate fresh r1, r2, r3 runs
    repeats_eval: dict[str, dict[str, dict]] = {}
    archive_determinism: dict[str, dict] = {}
    paired_checks: dict[str, bool] = {}

    for blk in REPEAT_BLOCKS:
        rkey = blk["repeat"]
        repeats_eval[rkey] = {}
        archive_determinism[rkey] = {}
        run_roots = [OUT_DIR / "runs" / f"b3_{rkey}_{arm}" for arm in ARM_CHOICES]
        paired_checks[rkey] = verify_paired_inputs_across_runs(run_roots)

        for arm in ARM_CHOICES:
            rname = f"b3_{rkey}_{arm}"
            rroot = OUT_DIR / "runs" / rname
            ev = evaluate_single_run(rroot)
            if rname in manifest.get("runs", {}):
                ev["subprocess_wall_seconds"] = manifest["runs"][rname]["subprocess_wall_seconds"]
                ev["telemetry_summary"] = manifest["runs"][rname]["telemetry_summary"]
                ev["execution_order_index"] = manifest["runs"][rname]["job"]["index"]
                ev["slot_in_block"] = manifest["runs"][rname]["job"]["slot_in_block"]
            else:
                ev["subprocess_wall_seconds"] = None
                ev["telemetry_summary"] = None
            ev["stage_100_buckets"] = bucket_100_stage_timings(rroot)
            repeats_eval[rkey][arm] = ev

            if has_hist_b13:
                eq_orig = check_archive_equivalence(rroot, B13_DIR / "runs" / f"b3_{arm}")
                eq_entry = {
                    "vs_r0_original": eq_orig,
                    "osqp_solver_calls_match_r0": ev["qp_solver_calls_all600"] == r0_original[arm]["qp_solver_calls_all600"],
                    "osqp_iterations_match_r0": (
                        ev["qp_total_iterations_all600"] == r0_original[arm]["qp_total_iterations_all600"]
                    ),
                }
                if arm == P_ARM and FROZEN_B3_PP.exists():
                    eq_entry["vs_frozen_native_24scene_b3_point_proj"] = check_archive_equivalence(rroot, FROZEN_B3_PP)
            else:
                eq_entry = {
                    "vs_r1_repeat": check_archive_equivalence(rroot, OUT_DIR / "runs" / f"b3_r1_{arm}"),
                    "historical_r0_raw_npz_present": False,
                }
            archive_determinism[rkey][arm] = eq_entry

    # Per-arm timing and solver summaries (both r1..r3 fresh repeats AND all 4 runs including r0_original)
    timing_keys = (
        "elapsed_seconds",
        "subprocess_wall_seconds",
        "upstream_planning_stage_seconds",
        "bridge_h12_query_seconds",
        "bridge_h20_query_seconds",
        "bridge_wall_seconds",
        "qp_wall_seconds",
        "world_step_seconds",
        "residual_glue_seconds",
    )
    arm_summaries: dict[str, dict] = {}
    for arm in ARM_CHOICES:
        r123_list = [repeats_eval[r][arm] for r in ("r1", "r2", "r3")]
        ref_ev = r0_original[arm] if has_hist_b13 else repeats_eval["r1"][arm]
        all_list = ([r0_original[arm]] + r123_list) if has_hist_b13 else r123_list
        arm_summaries[arm] = {
            "historical_r0_raw_npz_present": bool(has_hist_b13),
            "work_counters": {
                "completed_episodes": ref_ev["completed"],
                "C_frames": ref_ev["C_frames"],
                "forward_only_calls": ref_ev["engine"]["forward_only_calls"],
                "gradient_calls": ref_ev["engine"]["gradient_calls"],
                "bridge_h12_event_count": ref_ev["bridge_h12_event_count"],
                "bridge_h20_count": ref_ev["bridge_h20_count"],
                "qp_triggered_frames_all600_per_run": [x["qp_triggered_frames_all600"] for x in all_list],
                "qp_solver_calls_all600_per_run": [x["qp_solver_calls_all600"] for x in all_list],
                "qp_total_iterations_all600_per_run": [x["qp_total_iterations_all600"] for x in all_list],
            },
            "r0_original_preserved": (
                {k: round(float(r0_original[arm][k]), 4) for k in timing_keys} if has_hist_b13 else None
            ),
            "r0_original_stage_100_buckets": (
                r0_original[arm]["stage_100_buckets"] if has_hist_b13 else None
            ),
            "stats_fresh_repeats_r1_r3": {
                k: _stat_series([float(x[k]) for x in r123_list if x.get(k) is not None]) for k in timing_keys
            },
            "stats_all_4_runs_including_r0_original": (
                {k: _stat_series([float(x[k]) for x in all_list if x.get(k) is not None]) for k in timing_keys}
                if has_hist_b13
                else None
            ),
            "per_repeat_telemetry_and_buckets": {
                r: {
                    "execution_order_index": repeats_eval[r][arm].get("execution_order_index"),
                    "slot_in_block": repeats_eval[r][arm].get("slot_in_block"),
                    "elapsed_seconds": round(repeats_eval[r][arm]["elapsed_seconds"], 4),
                    "subprocess_wall_seconds": (
                        round(repeats_eval[r][arm]["subprocess_wall_seconds"], 4)
                        if repeats_eval[r][arm].get("subprocess_wall_seconds") is not None
                        else None
                    ),
                    "frame_100_deltas_seconds": repeats_eval[r][arm]["frame_100_deltas_seconds"],
                    "stage_100_buckets": repeats_eval[r][arm]["stage_100_buckets"],
                    "telemetry_summary": repeats_eval[r][arm].get("telemetry_summary"),
                }
                for r in ("r1", "r2", "r3")
            },
        }

    v3_divergence_on_b3 = inspect_b3_v3_divergence(
        (B13_DIR / f"runs/b3_{U_ARM}") if has_hist_b13 else (OUT_DIR / f"runs/b3_r1_{U_ARM}"),
        (B13_DIR / f"runs/b3_{G_ARM}") if has_hist_b13 else (OUT_DIR / f"runs/b3_r1_{G_ARM}"),
    )

    summary = {
        "experiment": "b3_repeated_timing_audit_v1",
        "locked_workspace_verified": True,
        "input_lock_verified": True,
        "target_batch": {"batch": "b3", "scene_seed": B3_SCENE_SEED, "fault_seed": B3_FAULT_SEED},
        "schedule": lock["schedule"],
        "paired_scene_and_fault_tapes_exact": paired_checks,
        "archive_and_solver_determinism": archive_determinism,
        "b3_v3_ungated_vs_gate_divergence_frames": v3_divergence_on_b3,
        "arm_timing_and_telemetry_summaries": arm_summaries,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved b3 timing audit summary to {SUMMARY_PATH}", flush=True)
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
            f"Locked b3_repeated_timing_audit_v1 ({payload['workspace_locked_file_count']} workspace files, "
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
        evaluate_b3_timing()
        return

    run_driver()
    evaluate_b3_timing()


if __name__ == "__main__":
    main()
