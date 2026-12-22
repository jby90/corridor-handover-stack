"""
Shared locked worker, zero-dependency Win32/GPU telemetry collector, and audited evaluator
for:
  1) `unseen_seed_holdout_v1`: Precommitted 24-scene (4 batches x 6 worlds) unseen-seed verification
  2) `b3_repeated_timing_audit_v1`: Counterbalanced 3x3 alternating repeated timing audit on `b3`

Strictly read-only on `<WORKSPACE_ROOT>`. Imports `make_raw_cost` directly from
`b0_stage_b_exit_weight_control_v1/run_serial_control.py` with zero edits.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from time import perf_counter
import traceback
from unittest.mock import patch

import numpy as np

ROOT = Path(os.environ.get("CHS_WORKSPACE_ROOT", str(Path(__file__).resolve().parents[1])))
B0_DIR = Path(os.environ["CHS_ARCHIVE_ROOT"]) / "b0_stage_b_exit_weight_control_v1" if "CHS_ARCHIVE_ROOT" in os.environ else Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
if (ROOT / "third_party/VMAS").exists():
    sys.path.insert(0, str(ROOT / "third_party/VMAS"))
sys.path.insert(0, str(B0_DIR))

from run_serial_control import ARM_CHOICES, make_raw_cost  # Locked V3 / gate cost function


# ---------------------------------------------------------------------------
# Zero-dependency Win32 + nvidia-smi telemetry helpers
# ---------------------------------------------------------------------------
class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


class _MEMSTAT(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _PROC_POWER_INFO(ctypes.Structure):
    _fields_ = [
        ("Number", ctypes.c_ulong),
        ("MaxMhz", ctypes.c_ulong),
        ("CurrentMhz", ctypes.c_ulong),
        ("MhzLimit", ctypes.c_ulong),
        ("MaxIdleState", ctypes.c_ulong),
        ("CurrentIdleState", ctypes.c_ulong),
    ]


def _ft_to_seconds(ft: _FILETIME) -> float:
    ticks_100ns = (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)
    return ticks_100ns * 1e-7


def get_system_cpu_times() -> tuple[float, float, float]:
    idle, kern, user = _FILETIME(), _FILETIME(), _FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
    return _ft_to_seconds(idle), _ft_to_seconds(kern), _ft_to_seconds(user)


def get_process_cpu_times(proc_handle: int) -> dict[str, float] | None:
    try:
        create, exit_t, kern, user = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
        ok = ctypes.windll.kernel32.GetProcessTimes(
            ctypes.c_void_p(proc_handle),
            ctypes.byref(create),
            ctypes.byref(exit_t),
            ctypes.byref(kern),
            ctypes.byref(user),
        )
        if not ok:
            return None
        ks, us = _ft_to_seconds(kern), _ft_to_seconds(user)
        return {"kernel_seconds": ks, "user_seconds": us, "cpu_seconds": ks + us}
    except Exception:
        return None


def get_host_snapshot() -> dict:
    snap: dict = {}
    try:
        ms = _MEMSTAT()
        ms.dwLength = ctypes.sizeof(_MEMSTAT)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            snap["ram_load_pct"] = int(ms.dwMemoryLoad)
            snap["avail_phys_gb"] = round(ms.ullAvailPhys / (1024**3), 3)
    except Exception:
        pass
    try:
        ncpu = os.cpu_count() or 1
        arr = (_PROC_POWER_INFO * ncpu)()
        st = ctypes.windll.powrprof.CallNtPowerInformation(
            11, None, 0, ctypes.byref(arr), ctypes.sizeof(arr)
        )
        if st == 0:
            cur = [int(x.CurrentMhz) for x in arr]
            lim = [int(x.MhzLimit) for x in arr]
            snap["cpu_mean_mhz"] = round(sum(cur) / len(cur), 1)
            snap["cpu_min_mhz"] = min(cur)
            snap["cpu_max_mhz"] = max(cur)
            snap["cpu_limit_mhz"] = min(lim)
    except Exception:
        pass
    return snap


def get_gpu_snapshot(gpu: int = 0) -> dict:
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,utilization.memory,temperature.gpu,power.draw,clocks.current.graphics,pstate",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu),
            ],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 6:
                return {
                    "gpu_util_pct": float(parts[0]),
                    "gpu_mem_util_pct": float(parts[1]),
                    "gpu_temp_c": float(parts[2]),
                    "gpu_power_w": float(parts[3]),
                    "gpu_clock_mhz": float(parts[4]),
                    "gpu_pstate": parts[5],
                }
    except Exception:
        pass
    return {}


def summarize_telemetry(samples: list[dict], proc_cpu: dict | None, wall_seconds: float) -> dict:
    def _stats(key: str):
        vals = [float(s[key]) for s in samples if key in s and s[key] is not None]
        if not vals:
            return None
        arr = np.asarray(vals, dtype=float)
        return {
            "mean": round(float(arr.mean()), 2),
            "median": round(float(np.median(arr)), 2),
            "min": round(float(arr.min()), 2),
            "max": round(float(arr.max()), 2),
        }

    pstates = Counter(s["gpu_pstate"] for s in samples if "gpu_pstate" in s)
    out = {
        "sample_count": len(samples),
        "subprocess_wall_seconds": wall_seconds,
        "process_cpu": proc_cpu,
        "process_cpu_to_wall_ratio": (
            round(proc_cpu["cpu_seconds"] / wall_seconds, 4)
            if (proc_cpu and wall_seconds > 0)
            else None
        ),
        "system_cpu_busy_pct": _stats("system_cpu_busy_pct"),
        "cpu_mean_mhz": _stats("cpu_mean_mhz"),
        "cpu_limit_mhz": _stats("cpu_limit_mhz"),
        "ram_load_pct": _stats("ram_load_pct"),
        "gpu_util_pct": _stats("gpu_util_pct"),
        "gpu_mem_util_pct": _stats("gpu_mem_util_pct"),
        "gpu_temp_c": _stats("gpu_temp_c"),
        "gpu_power_w": _stats("gpu_power_w"),
        "gpu_clock_mhz": _stats("gpu_clock_mhz"),
        "gpu_pstate_counts": dict(pstates),
    }
    return out


def run_subprocess_with_telemetry(
    cmd: list[str],
    log_path: Path,
    telemetry_path: Path,
    gpu: int = 0,
    sample_interval_s: float = 5.0,
) -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[k] = "1"

    samples: list[dict] = []
    stop_evt = threading.Event()
    t0_wall = perf_counter()

    def _sampler():
        prev_idle, prev_kern, prev_user = get_system_cpu_times()
        while not stop_evt.wait(sample_interval_s):
            cur_idle, cur_kern, cur_user = get_system_cpu_times()
            d_idle = cur_idle - prev_idle
            d_tot = (cur_kern - prev_kern) + (cur_user - prev_user)
            prev_idle, prev_kern, prev_user = cur_idle, cur_kern, cur_user
            row: dict = {
                "t_seconds": round(perf_counter() - t0_wall, 2),
                "system_cpu_busy_pct": round(100.0 * (1.0 - d_idle / max(d_tot, 1e-6)), 2),
            }
            row.update(get_host_snapshot())
            row.update(get_gpu_snapshot(gpu))
            samples.append(row)

    sampler_thread = threading.Thread(target=_sampler, daemon=True)
    sampler_thread.start()
    proc_cpu = None
    returncode = -1
    try:
        with log_path.open("w", encoding="utf-8") as logf:
            proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=logf, stderr=subprocess.STDOUT)
            returncode = proc.wait()
            proc_cpu = get_process_cpu_times(int(proc._handle))
    finally:
        wall_seconds = perf_counter() - t0_wall
        stop_evt.set()
        sampler_thread.join(timeout=5.0)

    summary = summarize_telemetry(samples, proc_cpu, wall_seconds)
    summary["returncode"] = returncode
    telemetry_payload = {"summary": summary, "samples": samples}
    telemetry_path.write_text(json.dumps(telemetry_payload, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# Locked single-arm worker (supports arbitrary scene_seed / fault_seed / run_name)
# ---------------------------------------------------------------------------
def run_custom_job(
    run_name: str,
    index: int,
    scene_seed: int,
    fault_seed: int,
    arm_mode: str,
    gpu: int,
    output_base_dir: Path,
):
    import torch
    from research.native_24scene_mechanism_ablation_v1.common import (
        HERE as NATIVE_HERE,
        UPSTREAM_ROLLOUTS_PLAIN992,
        verify,
        hashes,
        read,
        write,
        load,
    )
    from research.B_native_restoration_baseline_v1 import native_run as base
    from research.parameter_information_routing_v1 import common as source_common
    from research.public_model_validation_native_v1 import controller as public
    from research.native_admission_reference_v1 import controller as native
    from research.mppi_execution_reference_v1.model import RolloutModel
    from research.mission_external_reference_v1 import run_job as external
    from vmas.simulator.core import World

    assert arm_mode in ARM_CHOICES, f"Unexpected arm_mode: {arm_mode}"
    from release_runtime import is_standalone_release, standalone_runtime_context, verify_release_manifest
    if is_standalone_release(ROOT):
        verify_release_manifest(ROOT)
    else:
        if is_standalone_release(ROOT):
            verify_release_manifest(ROOT)
        else:
            verify()
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    assert read(((ROOT / f"protocols/preflight_gpu{gpu}.json") if (ROOT / f"protocols/preflight_gpu{gpu}.json").exists() else (((ROOT / f"protocols/preflight_gpu{gpu}.json") if (ROOT / f"protocols/preflight_gpu{gpu}.json").exists() else (((ROOT / f"protocols/preflight_gpu{gpu}.json") if (ROOT / f"protocols/preflight_gpu{gpu}.json").exists() else (((ROOT / f"protocols/preflight_gpu{gpu}.json") if (ROOT / f"protocols/preflight_gpu{gpu}.json").exists() else (NATIVE_HERE / f"preflight_gpu{gpu}.json")))))))))["passed"]

    job = dict(
        index=int(index),
        mode=arm_mode,
        gpu=int(gpu),
        scene_seed=int(scene_seed),
        fault_seed=int(fault_seed),
        name=run_name,
    )

    output = output_base_dir / "runs" / run_name
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing run directory: {output}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "source_reproduced").mkdir()
    bootstrap = (ROOT / "protocols/tests_bootstrap.xml") if (ROOT / "protocols/tests_bootstrap.xml").exists() else (ROOT / "research/scenario_cvar_native_pilot_v1/native/runs/s15_m8/source_reproduced/tests.xml")
    shutil.copy2(bootstrap, output / "source_reproduced/tests.xml")

    specification = dict(
        id="neither",
        actor="actor_seed22",
        scene_seed=job["scene_seed"],
        fault_seed=job["fault_seed"],
        episodes=6,
        horizon=600,
        DASR_enabled=False,
        prediction_horizon=12,
        physical_gpu=gpu,
    )
    routed_jobs = copy.deepcopy(source_common.JOBS)
    routed_jobs["neither"] = specification
    original_delegate = native.AuditedDelegate.__call__
    original_step, original_installed = World.step, external.installed
    specs, traces, checkpoints_100 = [], [], []
    work = dict(
        attempt_calls=0,
        completed_calls=0,
        attempted_world_frames=0,
        completed_world_frames=0,
        step_seconds=0.0,
    )
    started = perf_counter()
    result = dict(
        complete=False,
        job=job,
        specification=specification,
        from_reset=True,
        original_theory=False,
        independent_superiority=False,
        GPU=torch.cuda.get_device_name(0),
        GPU_properties=str(torch.cuda.get_device_properties(0)),
        logical_gpu=0,
    )

    def delegated(self, intended):
        assert len(public.CREATED) == 1
        owner = public.CREATED[0]
        assert self is owner.delegate
        t = owner.calls
        u_before = owner.controller.optimizer.U.detach().clone()
        answer = original_delegate(self, intended)
        assert torch.equal(owner.controller.optimizer.U, u_before)
        if (t + 1) % 100 == 0:
            now_el = perf_counter() - started
            checkpoints_100.append({"frame": int(t + 1), "elapsed_seconds": now_el})
            print(dict(job=job["name"], frame=t + 1, mode=arm_mode, elapsed_seconds=now_el), flush=True)
        write(output / "progress.json", dict(frame=t + 1, elapsed_seconds=perf_counter() - started))
        return answer

    def charged(world):
        now = perf_counter()
        work["attempt_calls"] += 1
        work["attempted_world_frames"] += world.batch_dim
        try:
            answer = original_step(world)
            work["completed_calls"] += 1
            work["completed_world_frames"] += world.batch_dim
            if public.CREATED and world is public.CREATED[0].scenario.world:
                traces.append(
                    dict(
                        positions=torch.stack([a.state.pos for a in world.agents], 1).numpy().copy(),
                        velocities=torch.stack([a.state.vel for a in world.agents], 1).numpy().copy(),
                    )
                )
            return answer
        finally:
            work["step_seconds"] += perf_counter() - now

    @contextmanager
    def installed(parent, where, projection, actual_job):
        assert actual_job == specification
        with original_installed(parent, where, projection, actual_job) as state:
            try:
                yield state
            finally:
                specs.extend(copy.deepcopy(state[1]))

    native_path = output / "source_reproduced/runs/neither"
    custom_raw_cost = make_raw_cost(arm_mode)
    try:
        with patch.object(base, "HERE", output), patch.object(base, "native", lambda *a: native_path), patch.object(
            base, "verify", verify
        ), patch.object(base, "hashes", hashes), patch.object(base, "PROCESS_STARTED", started), patch.object(
            source_common, "JOBS", routed_jobs
        ), patch.object(
            native.AuditedDelegate, "__call__", delegated
        ), patch.object(
            RolloutModel, "raw_cost", custom_raw_cost
        ), patch.object(
            World, "step", charged
        ), patch.object(
            external, "installed", installed
        ):
            with standalone_runtime_context(ROOT):
                base.main("source_reproduced")
        assert len(specs) == 1
        for k in ("actor", "scene_seed", "fault_seed", "episodes", "horizon"):
            assert specs[0][k] == specification[k]
        assert len(traces) == 600
        assert read(native_path / "result.json")["private_parameter_reads"] == 0
        val = load(native_path / "validation.npz")
        assert val["evaluated"].shape == (600, 6) and not bool(val["evaluated"].any())
        eng = public.CREATED[0].controller.engine.audit()
        assert eng["forward_only_calls"] == 7800 and eng["gradient_calls"] == 4800
        result.update(
            complete=True,
            actual_specification=specs[0],
            engine=eng,
            upstream_rollouts_per_world_root=UPSTREAM_ROLLOUTS_PLAIN992,
            validation_rollouts_per_world_root=0,
            from_step_zero=True,
            all_issued_commands_verified=True,
            projection_after_safety_filter=False,
            tail_plan_writeback=False,
        )
        if is_standalone_release(ROOT):
            verify_release_manifest(ROOT)
        else:
            verify()
    except BaseException as exc:
        result.update(error_type=type(exc).__name__, failure=traceback.format_exc(), actual_specifications=specs)
        raise
    finally:
        result.update(
            elapsed_seconds=perf_counter() - started,
            checkpoints_100=checkpoints_100,
            physical_work=work,
            root_frames_recorded=len(traces),
            filter_calls=0,
        )
        write(output / "result.json", result)
        if traces:
            np.savez_compressed(output / "root_trace.npz", **{k: np.stack([r[k] for r in traces]) for k in traces[0]})
        print({k: v for k, v in result.items() if k not in ("failure", "actual_specifications")}, flush=True)


# ---------------------------------------------------------------------------
# Audited evaluation & paired comparison helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        arr = np.ascontiguousarray(a)
        h.update(str(arr.shape).encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def compute_bridge_query_ferr(tp: dict, ep: int, root_t: int) -> float:
    from research.strong_reference_seed_transfer_v1.analysis.profile import canonical_templates
    from research.causal_capture_planning_reference_v1.planner import assignments

    d = tp["corridor_direction_trace"][ep, root_t - 1]
    rot = np.array([[d[0], -d[1]], [d[1], d[0]]], dtype=np.float32)
    local = np.einsum("k,kij->ij", tp["task_commands"][ep, 1], canonical_templates())
    slots = local @ rot.T
    p = tp["positions"][ep, root_t]
    rel = p - p.mean(0)
    perms = assignments(5)
    perm_errs = np.linalg.norm(rel[None, :, :] - slots[perms], axis=-1).mean(-1)
    return float(perm_errs.min())


def verify_paired_inputs_across_runs(run_roots: list[Path]) -> bool:
    from research.native_24scene_mechanism_ablation_v1.common import load

    anchor = None
    for rr in run_roots:
        sdir = rr / "source_reproduced/runs/neither/native_run/strongest_arm"
        tp = load(next(sdir.glob("task_preserving*.npz")))
        walls = load(sdir / "actual_walls.npz")
        exe = load(sdir / "execution.npz")
        cur = (tp, walls, exe)
        if anchor is None:
            anchor = cur
            continue
        for k in ("waypoint_positions", "task_commands"):
            np.testing.assert_array_equal(tp[k], anchor[0][k])
        np.testing.assert_array_equal(tp["positions"][:, 0], anchor[0]["positions"][:, 0])
        for k in walls:
            np.testing.assert_array_equal(walls[k], anchor[1][k])
        for k in ("gains", "delays", "held", "noise"):
            np.testing.assert_array_equal(exe[k], anchor[2][k])
    return True


def check_archive_equivalence(run_a: Path, run_b: Path) -> dict:
    from research.native_24scene_mechanism_ablation_v1.common import load

    sa = run_a / "source_reproduced/runs/neither/native_run/strongest_arm"
    sb = run_b / "source_reproduced/runs/neither/native_run/strongest_arm"
    tpa = load(next(sa.glob("task_preserving*.npz")))
    tpb = load(next(sb.glob("task_preserving*.npz")))
    assert set(tpa.keys()) == set(tpb.keys())
    exact = 0
    diffs = {}
    for k in sorted(tpa.keys()):
        if np.array_equal(tpa[k], tpb[k]):
            exact += 1
        else:
            if np.issubdtype(tpa[k].dtype, np.number):
                diffs[k] = float(np.max(np.abs(tpa[k].astype(float) - tpb[k].astype(float))))
            else:
                diffs[k] = int(np.sum(tpa[k] != tpb[k]))
    return {"total_arrays": len(tpa), "exact_arrays": exact, "differing_arrays": diffs}


def scene_geometry_hashes(run_root: Path) -> list[str]:
    from research.native_24scene_mechanism_ablation_v1.common import load

    sdir = run_root / "source_reproduced/runs/neither/native_run/strongest_arm"
    tp = load(next(sdir.glob("task_preserving*.npz")))
    walls = load(sdir / "actual_walls.npz")
    out = []
    for ep in range(6):
        out.append(
            sha256_arrays(
                tp["positions"][ep, 0],
                tp["waypoint_positions"][ep],
                tp["task_commands"][ep],
                walls["centers"][ep],
                walls["angles"][ep],
            )
        )
    return out


def evaluate_single_run(run_root: Path) -> dict:
    from research.paired_margin_future_check_v1.metrics import task_metrics
    from research.physical_clearance_audit_v1.geometry import gaps
    from research.native_24scene_mechanism_ablation_v1.common import load, read

    res = read(run_root / "result.json")
    assert res["complete"], f"Run incomplete: {run_root}"
    native_dir = run_root / "source_reproduced/runs/neither"
    strong_dir = native_dir / "native_run/strongest_arm"

    tp = load(next(strong_dir.glob("task_preserving*.npz")))
    walls = load(strong_dir / "actual_walls.npz")
    sub = load(strong_dir / "native_substeps.npz")
    jct = load(strong_dir / "joint_command_trace.npz")
    cb = load(native_dir / "capture_bridge_trace.npz")
    cap_events = read(native_dir / "capture_events.json")
    tb = read(native_dir / "timing.json")
    jp = read(strong_dir / "joint_projection.json")

    metric, active = task_metrics(tp, sub)
    gs = gaps(sub["positions"], walls["centers"][:, :, None], walls["angles"][:, :, None])
    ge = gaps(tp["positions"][:, 1:], walls["centers"], walls["angles"])
    overlap_sub = (gs < 0).any((2, 3))
    overlap_end = (ge < 0).any(2)
    overlap = overlap_sub | overlap_end

    abc = metric["first_A_B_C"]
    A_frames = [int(x[0]) if x[0] is not None else None for x in abc]
    B_frames = [int(x[1]) if x[1] is not None else None for x in abc]
    C_frames = [int(x[2]) if x[2] is not None else None for x in abc]
    capped_C_frames = [int(x[2]) if x[2] is not None else 600 for x in abc]
    min_gap_per_ep = [float(min(gs[e, active[e]].min(), ge[e, active[e]].min())) for e in range(6)]

    # Contacts (active window through first C inclusive, and all 600 frames)
    act_contact_per_ep = [int(x) for x in metric["force_contact_frames"]]
    all600_contact_per_ep = ((sub["contact"] > 0).any(-1) | (tp["contact"] > 0)).sum(1).astype(int).tolist()
    act_overlap_per_ep = [int((overlap[e] & active[e]).sum()) for e in range(6)]
    all600_overlap_per_ep = [int(overlap[e].sum()) for e in range(6)]

    # Bridge query details with H=12 and H=20 separated!
    B_att_frames = []
    for ep in range(6):
        att = np.where(cb["attempted"][:, ep])[0]
        B_att_frames.append(int(att[0]) + 1 if len(att) else (B_frames[ep] if B_frames[ep] is not None else 600))

    bridge_per_ep: list[dict | None] = [None] * 6
    h12_total_seconds = 0.0
    h20_total_seconds = 0.0
    h12_event_count = 0
    h20_event_count = 0
    h12_reject_reasons: Counter = Counter()

    ev_list = cap_events["events"] if isinstance(cap_events, dict) and "events" in cap_events else cap_events
    for ev in ev_list:
        if not (isinstance(ev, dict) and ev.get("kind") == "entry"):
            continue
        ep = int(ev["episode"])
        r_frame = int(ev["root"])
        q_ferr = compute_bridge_query_ferr(tp, ep, r_frame)
        qs = []
        ep_h12_sec = 0.0
        ep_h20_sec = 0.0
        for q in ev["queries"]:
            h = int(q["horizon"])
            q_sec = float(q.get("elapsed_with_terminal_prediction_seconds", q.get("elapsed_seconds", 0.0)))
            acc = bool(q["accepted"])
            rsn = str(q.get("reason"))
            if h == 12:
                h12_event_count += 1
                h12_total_seconds += q_sec
                ep_h12_sec += q_sec
                if not acc:
                    h12_reject_reasons[rsn] += 1
            elif h == 20:
                h20_event_count += 1
                h20_total_seconds += q_sec
                ep_h20_sec += q_sec
            qs.append(
                {
                    "horizon": h,
                    "accepted": acc,
                    "reason": rsn,
                    "nominal_lower_bound": q.get("nominal_lower_bound"),
                    "endpoint_solver_status": q.get("endpoint_solver_status"),
                    "elapsed_seconds": float(q.get("elapsed_seconds", 0.0)),
                    "elapsed_with_terminal_prediction_seconds": q_sec,
                }
            )
        # Note: if multiple entry attempts ever occurred in one episode, accumulate seconds and keep full list
        prev_b = bridge_per_ep[ep]
        if prev_b is None:
            bridge_per_ep[ep] = {
                "entry_count": 1,
                "entry_root_frame": r_frame,
                "public_center_distance": float(ev["public_center_distance"]),
                "query_time_bridge_ferr": q_ferr,
                "post_step_exact_error": float(tp["exact_error"][ep, r_frame]),
                "accepted": bool(ev["accepted"]),
                "accepted_horizon": ev.get("horizon"),
                "h20_triggered": any(q["horizon"] == 20 for q in qs),
                "h12_query_seconds": ep_h12_sec,
                "h20_query_seconds": ep_h20_sec,
                "total_query_seconds": ep_h12_sec + ep_h20_sec,
                "queries": qs,
            }
        else:
            prev_b["entry_count"] += 1
            prev_b["accepted"] = prev_b["accepted"] or bool(ev["accepted"])
            if ev.get("horizon") is not None:
                prev_b["accepted_horizon"] = ev.get("horizon")
            prev_b["h20_triggered"] = prev_b["h20_triggered"] or any(q["horizon"] == 20 for q in qs)
            prev_b["h12_query_seconds"] += ep_h12_sec
            prev_b["h20_query_seconds"] += ep_h20_sec
            prev_b["total_query_seconds"] += ep_h12_sec + ep_h20_sec
            prev_b["queries"].extend(qs)

    q_ferrs = [b["query_time_bridge_ferr"] for b in bridge_per_ep if b is not None]

    # Joint projection QP detailed solver & wall-clock audit
    qp_wall_seconds = float(sum(float(item["elapsed_seconds"]) for item in jp))
    qp_triggered_wall_seconds = float(sum(float(item["elapsed_seconds"]) for item in jp if item["triggered"]))
    qp_triggered_frames_all600 = int(sum(1 for item in jp if item["triggered"]))
    qp_solver_calls_all600 = int(sum(len(item["solver"]) for item in jp))
    qp_total_iterations_all600 = int(
        sum(int(s.get("iterations", 0)) for item in jp for s in item["solver"] if s.get("iterations") is not None)
    )
    qp_max_iterations = max(
        [int(s.get("iterations", 0)) for item in jp for s in item["solver"] if s.get("iterations") is not None] or [0]
    )
    qp_status_counts_all600 = Counter(str(s.get("status")) for item in jp for s in item["solver"])

    # Active-window QP counts (jp is ordered frame 0..599, episode 0..5)
    assert len(jp) == 3600
    qp_triggered_frames_active = 0
    qp_solver_calls_active = 0
    qp_status_counts_active: Counter = Counter()
    for idx_jp, item in enumerate(jp):
        f_idx = idx_jp // 6
        e_idx = int(item["episode"])
        assert e_idx == idx_jp % 6
        if active[e_idx, f_idx]:
            if item["triggered"]:
                qp_triggered_frames_active += 1
            qp_solver_calls_active += len(item["solver"])
            for s in item["solver"]:
                qp_status_counts_active[str(s.get("status"))] += 1

    qp_diff = np.linalg.norm(jct["after"] - jct["before"], axis=(-1, -2)) > 1e-5
    active_qp_mod_frames = int((qp_diff & active).sum())
    all600_qp_mod_frames = int(qp_diff.sum())

    # Timing breakdown
    timing_totals = {
        tk: float(sum(row[tk] for row in tb))
        for tk in ("controller_seconds", "original_planning_seconds", "post_planning_seconds")
    }
    bridge_wall_seconds = float(cb["elapsed_seconds"][:, 0].sum())
    upstream_planning_stage_seconds = timing_totals["original_planning_seconds"]
    world_step_seconds = float(res["physical_work"]["step_seconds"])
    elapsed_seconds = float(res["elapsed_seconds"])
    residual_glue_seconds = elapsed_seconds - (
        upstream_planning_stage_seconds + bridge_wall_seconds + qp_wall_seconds + world_step_seconds
    )

    ckpts = res.get("checkpoints_100", [])
    frame_100_deltas = []
    if len(ckpts) == 6:
        prev_t = 0.0
        for c in ckpts:
            frame_100_deltas.append(round(float(c["elapsed_seconds"]) - prev_t, 3))
            prev_t = float(c["elapsed_seconds"])

    valid_A = [x for x in A_frames if x is not None]
    valid_B = [x for x in B_frames if x is not None]
    return {
        "completed": int(sum(metric["completed"])),
        "A_frames": A_frames,
        "B_att_frames": B_att_frames,
        "B_frames": B_frames,
        "C_frames": C_frames,
        "capped_C_frames": capped_C_frames,
        "mean_A": float(np.mean(valid_A)) if valid_A else None,
        "mean_B_att": float(np.mean(B_att_frames)),
        "mean_B": float(np.mean(valid_B)) if valid_B else None,
        "mean_C": float(np.mean(capped_C_frames)),
        "median_C": float(np.median(capped_C_frames)),
        "contact_scenes": int(sum(x > 0 for x in act_contact_per_ep)),
        "contact_frames": int(sum(act_contact_per_ep)),
        "contact_frames_per_ep": act_contact_per_ep,
        "all600_contact_scenes": int(sum(x > 0 for x in all600_contact_per_ep)),
        "all600_contact_frames": int(sum(all600_contact_per_ep)),
        "all600_contact_frames_per_ep": all600_contact_per_ep,
        "overlap_scenes": int(sum(x > 0 for x in act_overlap_per_ep)),
        "overlap_frames": int(sum(act_overlap_per_ep)),
        "overlap_frames_per_ep": act_overlap_per_ep,
        "act_overlap_sub_frames": int((overlap_sub & active).sum()),
        "act_overlap_end_frames": int((overlap_end & active).sum()),
        "all600_overlap_scenes": int(sum(x > 0 for x in all600_overlap_per_ep)),
        "all600_overlap_frames": int(sum(all600_overlap_per_ep)),
        "all600_overlap_frames_per_ep": all600_overlap_per_ep,
        "all600_overlap_sub_frames": int(overlap_sub.sum()),
        "all600_overlap_end_frames": int(overlap_end.sum()),
        "min_literal_gap_m": float(min(min_gap_per_ep)),
        "min_literal_gap_mm": float(min(min_gap_per_ep) * 1000.0),
        "min_literal_gap_m_per_ep": min_gap_per_ep,
        "min_literal_gap_mm_per_ep": [g * 1000.0 for g in min_gap_per_ep],
        "mean_query_time_bridge_ferr": float(np.mean(q_ferrs)) if q_ferrs else None,
        "query_time_bridge_ferr_per_ep": [b["query_time_bridge_ferr"] if b else None for b in bridge_per_ep],
        "bridge_h12_event_count": h12_event_count,
        "bridge_h20_count": h20_event_count,
        "bridge_h12_reject_reasons": dict(h12_reject_reasons),
        "bridge_h12_query_seconds": h12_total_seconds,
        "bridge_h20_query_seconds": h20_total_seconds,
        "bridge_wall_seconds": bridge_wall_seconds,
        "bridge_active_world_roots": int(cb["active"].sum()),
        "bridge_active_per_ep": [int(cb["active"][:, e].sum()) for e in range(6)],
        "bridge_exhausted_per_ep": [int(cb["exhausted"][:, e].sum()) for e in range(6)],
        "bridge_all_accepted": all((b is not None and b["accepted"]) for b in bridge_per_ep),
        "bridge_per_ep": bridge_per_ep,
        "qp_wall_seconds": qp_wall_seconds,
        "qp_triggered_wall_seconds": qp_triggered_wall_seconds,
        "qp_triggered_frames_all600": qp_triggered_frames_all600,
        "qp_triggered_frames_active": qp_triggered_frames_active,
        "qp_solver_calls_all600": qp_solver_calls_all600,
        "qp_solver_calls_active": qp_solver_calls_active,
        "qp_total_iterations_all600": qp_total_iterations_all600,
        "qp_max_iterations": qp_max_iterations,
        "qp_status_counts_all600": dict(qp_status_counts_all600),
        "qp_status_counts_active": dict(qp_status_counts_active),
        "active_qp_mod_frames": active_qp_mod_frames,
        "all600_qp_mod_frames": all600_qp_mod_frames,
        "upstream_planning_stage_seconds": upstream_planning_stage_seconds,
        "world_step_seconds": world_step_seconds,
        "residual_glue_seconds": residual_glue_seconds,
        "elapsed_seconds": elapsed_seconds,
        "frame_100_deltas_seconds": frame_100_deltas,
        "engine": res["engine"],
        "scene_geometry_hashes": scene_geometry_hashes(run_root),
    }


def compare_paired_lists(
    cand_C: list[int],
    ref_C: list[int],
    cand_contacts: list[int],
    ref_contacts: list[int],
    cand_overlaps: list[int],
    ref_overlaps: list[int],
    cand_gaps_mm: list[float],
    ref_gaps_mm: list[float],
    scene_labels: list[str],
    cand_h20: int,
    ref_h20: int,
    cand_h12_sec: float,
    ref_h12_sec: float,
    cand_h20_sec: float,
    ref_h20_sec: float,
    cand_bridge_sec: float,
    ref_bridge_sec: float,
    cand_up_sec: float,
    ref_up_sec: float,
    cand_qp_sec: float,
    ref_qp_sec: float,
    cand_el_sec: float,
    ref_el_sec: float,
) -> dict:
    n = len(scene_labels)
    c_diffs = [int(c - r) for c, r in zip(cand_C, ref_C)]
    gap_diffs_mm = [float(cg - rg) for cg, rg in zip(cand_gaps_mm, ref_gaps_mm)]

    # Single-scene leave-one-out sensitivity (largest |diff|, best gain, worst regression)
    def _loo_at(idx: int) -> dict:
        rem = [c_diffs[i] for i in range(n) if i != idx]
        return {
            "excluded_scene": scene_labels[idx],
            "excluded_C_diff": c_diffs[idx],
            "remaining_scene_count": len(rem),
            "remaining_net_C_diff_sum": int(sum(rem)),
            "remaining_mean_C_diff": float(np.mean(rem)) if rem else 0.0,
            "remaining_paired_median_C_diff": float(np.median(rem)) if rem else 0.0,
        }

    max_abs_idx = int(np.argmax([abs(d) for d in c_diffs]))
    best_gain_idx = int(np.argmin(c_diffs))
    worst_reg_idx = int(np.argmax(c_diffs))

    # Contact & overlap per-scene win/tie/loss
    contact_improved = [scene_labels[i] for i in range(n) if cand_contacts[i] < ref_contacts[i]]
    contact_degraded = [scene_labels[i] for i in range(n) if cand_contacts[i] > ref_contacts[i]]
    overlap_improved = [scene_labels[i] for i in range(n) if cand_overlaps[i] < ref_overlaps[i]]
    overlap_degraded = [scene_labels[i] for i in range(n) if cand_overlaps[i] > ref_overlaps[i]]

    # Gap tolerance bands: tol_1e3_mm (1e-6 m) and tol_1e2_mm (1e-5 m)
    def _gap_band(tol_mm: float):
        wider = [scene_labels[i] for i in range(n) if gap_diffs_mm[i] > tol_mm]
        tied = [scene_labels[i] for i in range(n) if abs(gap_diffs_mm[i]) <= tol_mm]
        narrower = [scene_labels[i] for i in range(n) if gap_diffs_mm[i] < -tol_mm]
        return {
            "tolerance_mm": tol_mm,
            "wider_count": len(wider),
            "within_tol_count": len(tied),
            "narrower_count": len(narrower),
            "wider_scenes": wider,
            "within_tol_scenes": tied,
            "narrower_scenes": narrower,
        }

    return {
        "scene_count": n,
        "net_C_diff_sum": int(sum(c_diffs)),
        "mean_C_diff": float(np.mean(c_diffs)),
        "paired_median_C_diff": float(np.median(c_diffs)),
        "group_median_diff_separate": float(np.median(cand_C) - np.median(ref_C)),
        "faster_count": int(sum(d < 0 for d in c_diffs)),
        "same_count": int(sum(d == 0 for d in c_diffs)),
        "slower_count": int(sum(d > 0 for d in c_diffs)),
        "slower_scenes": [f"{scene_labels[i]}({c_diffs[i]:+d})" for i in range(n) if c_diffs[i] > 0],
        "C_diff_per_scene": dict(zip(scene_labels, c_diffs)),
        "leave_one_out_sensitivity": {
            "exclude_largest_abs": _loo_at(max_abs_idx),
            "exclude_best_gain": _loo_at(best_gain_idx),
            "exclude_worst_regression": _loo_at(worst_reg_idx),
        },
        "contact_win_tie_loss": {
            "net_contact_frames_diff": int(sum(cand_contacts) - sum(ref_contacts)),
            "improved_scenes": contact_improved,
            "tied_count": n - len(contact_improved) - len(contact_degraded),
            "degraded_scenes": contact_degraded,
        },
        "overlap_win_tie_loss": {
            "net_overlap_frames_diff": int(sum(cand_overlaps) - sum(ref_overlaps)),
            "improved_scenes": overlap_improved,
            "tied_count": n - len(overlap_improved) - len(overlap_degraded),
            "degraded_scenes": overlap_degraded,
        },
        "min_gap_comparison": {
            "tol_0p001_mm": _gap_band(1e-3),
            "tol_0p01_mm": _gap_band(1e-2),
            "raw_gap_diff_mm_per_scene": {
                scene_labels[i]: round(gap_diffs_mm[i], 6) for i in range(n)
            },
        },
        "bridge_fallback_and_timing": {
            "ref_h20_count": ref_h20,
            "cand_h20_count": cand_h20,
            "h20_diff": cand_h20 - ref_h20,
            "fallback_informative_in_ref": bool(ref_h20 > 0),
            "h12_query_seconds_diff": cand_h12_sec - ref_h12_sec,
            "h20_query_seconds_diff": cand_h20_sec - ref_h20_sec,
            "bridge_wall_seconds_diff": cand_bridge_sec - ref_bridge_sec,
        },
        "stage_timing_diffs_seconds": {
            "upstream_planning_stage_seconds_diff": cand_up_sec - ref_up_sec,
            "qp_wall_seconds_diff": cand_qp_sec - ref_qp_sec,
            "elapsed_seconds_diff": cand_el_sec - ref_el_sec,
        },
    }
