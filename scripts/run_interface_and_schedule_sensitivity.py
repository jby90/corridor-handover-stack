"""
Precommitted Runner, Input-Lock Verifier, and Unified Evaluator for:
`interface_and_schedule_sensitivity_v1` across:
  - Block 1 (`u0-u3`, 16 runs): Downstream interface gating/deferral & no-Bridge controls on `v3_ungated`
      (`u_ferr_gate`, `u_dlb_screen_defer`, `u_h12_retry_defer`, `v3_ungated_no_bridge`)
  - Block 2 (`u0-u3`, 16 runs): Schedule parameter & functional-form sensitivity
      (`sched_x0_035`, `sched_x0_065`, `sched_hard_050`, `fixed_compromise_wt`)
  - Block 3 (`a0-a3`, 12 runs): Asymmetric offset corridor 2x2 Bridge factorial & delayed-midpoint transfer
      (`v3_ungated_no_bridge`, `v3_exit_no_bridge`, `sched_x0_065`)

Strictly read-only over all 58 locked workspace files in `<WORKSPACE_ROOT>` and all
previously sealed `scratch/` run directories.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from time import perf_counter
import traceback
from unittest.mock import patch

import numpy as np
from release_runtime import (
    is_complete_raw_run_archive,
    is_standalone_release,
    standalone_runtime_context,
    verify_release_manifest,
)

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CHS_WORKSPACE_ROOT", str(Path(__file__).resolve().parents[1])))
SCRATCH_ROOT = HERE.parent
HOLDOUT_DIR = (ROOT / "outputs/unseen_seed_holdout") if (ROOT / "outputs/unseen_seed_holdout/runs").exists() else ((SCRATCH_ROOT / "unseen_seed_holdout_v1") if (SCRATCH_ROOT / "unseen_seed_holdout_v1").exists() else HERE)
B0_DIR = (SCRATCH_ROOT / "b0_stage_b_exit_weight_control_v1") if (SCRATCH_ROOT / "b0_stage_b_exit_weight_control_v1").exists() else HERE
SOTA_DIR = (ROOT / "outputs/sota_14arms") if (ROOT / "outputs/sota_14arms/runs").exists() else ((SCRATCH_ROOT / "sota_traditional_ablation_suite_v1") if (SCRATCH_ROOT / "sota_traditional_ablation_suite_v1").exists() else HERE)
ASYM_DIR = (ROOT / "outputs/asymmetric_corridor") if (ROOT / "outputs/asymmetric_corridor/runs").exists() else ((SCRATCH_ROOT / "asymmetric_offset_corridor_v1") if (SCRATCH_ROOT / "asymmetric_offset_corridor_v1").exists() else HERE)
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
sys.path.insert(0, str(B0_DIR))
sys.path.insert(0, str(ASYM_DIR))

import common_eval  # noqa: E402
try:
    from run_asymmetric_corridor_suite import ASYM_BATCHES, ASYM_PARAMS, make_asymmetric_reset_wrapper  # noqa: E402
except ImportError:
    from run_asymmetric_suite import ASYM_BATCHES, ASYM_PARAMS, make_asymmetric_reset_wrapper  # noqa: E402

# Development-set (`b0-b3`, 24 scenes) pre-selected downstream thresholds (zero unseen peeking):
# - On b0-b3, all 7 H20 fallbacks have Ferr >= 0.293792 m (`b0_ep1`), highest lower non-fallback = 0.292747 m (`b3_ep3`) -> midpoint 0.293 m.
# - On b0-b3, all 7 H20 fallbacks have d_LB >= 0.146395 m (`b0_ep1`), 16/17 non-fallbacks <= 0.137791 m (`b3_ep3`) -> midpoint 0.142 m.
THETA_FERR_DEV_M = 0.293
THETA_DLB_DEV_M = 0.142
DEFER_WAIT_STEPS = 3
DEFER_MAX_RETRIES = 3

UNSEEN_BATCHES = [
    {"batch": "u0", "scene_seed": 847531201, "fault_seed": 947531201, "suite": "unseen_24", "offset_seed": 0},
    {"batch": "u1", "scene_seed": 847531202, "fault_seed": 947531202, "suite": "unseen_24", "offset_seed": 0},
    {"batch": "u2", "scene_seed": 847531203, "fault_seed": 947531203, "suite": "unseen_24", "offset_seed": 0},
    {"batch": "u3", "scene_seed": 847531204, "fault_seed": 947531204, "suite": "unseen_24", "offset_seed": 0},
]

ASYM_SUITE_BATCHES = [
    {**b, "suite": "asymmetric_24"} for b in ASYM_BATCHES
]

BLOCK1_INTERFACE_ARMS = (
    "u_ferr_gate",
    "u_dlb_screen_defer",
    "u_h12_retry_defer",
    "v3_ungated_no_bridge",
)

BLOCK2_SCHEDULE_ARMS = (
    "sched_x0_035",
    "sched_x0_065",
    "sched_hard_050",
    "fixed_compromise_wt",
)

BLOCK3_ASYM_ARMS = (
    "v3_ungated_no_bridge",
    "v3_exit_no_bridge",
    "sched_x0_065",
)

ALL_SUPPORTED_ARMS = tuple(dict.fromkeys(BLOCK1_INTERFACE_ARMS + BLOCK2_SCHEDULE_ARMS + BLOCK3_ASYM_ARMS))

OUT_DIR = Path(os.environ.get("CHS_SENS_OUT_DIR", str(ROOT / "outputs/interface_and_schedule_sensitivity")))
STANDALONE_LOCK_PATH = ROOT / "protocols/interface_and_schedule_sensitivity_input_lock.json"
LOCK_PATH = STANDALONE_LOCK_PATH if STANDALONE_LOCK_PATH.exists() else (HERE / "input_lock.json")
MANIFEST_PATH = OUT_DIR / "driver_manifest.json"
SUMMARY_PATH = OUT_DIR / "sensitivity_suite_summary.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_schedule() -> list[dict]:
    """Counterbalanced 44-job schedule across Blocks 1, 2, and 3 with zero consecutive arm repeats."""
    blocks = [
        ("block1_unseen_interface", UNSEEN_BATCHES, list(BLOCK1_INTERFACE_ARMS)),
        ("block2_unseen_schedule", UNSEEN_BATCHES, list(BLOCK2_SCHEDULE_ARMS)),
        ("block3_asym_factorial_and_shift", ASYM_SUITE_BATCHES, list(BLOCK3_ASYM_ARMS)),
    ]
    jobs: list[dict] = []
    idx = 0
    for block_name, batch_list, arms in blocks:
        k = len(arms)
        for b_i, b in enumerate(batch_list):
            rotated = arms[b_i % k :] + arms[: b_i % k]
            if jobs and rotated[0] == jobs[-1]["arm_mode"]:
                rotated = rotated[1:] + rotated[:1]
            for arm in rotated:
                rname = f"{b['batch']}_{arm}"
                jobs.append(
                    {
                        "index": idx,
                        "block": block_name,
                        "suite": b["suite"],
                        "batch": b["batch"],
                        "scene_seed": int(b["scene_seed"]),
                        "fault_seed": int(b["fault_seed"]),
                        "offset_seed": int(b["offset_seed"]),
                        "arm_mode": arm,
                        "gpu": 0,
                        "run_name": rname,
                    }
                )
                idx += 1
    assert len(jobs) == 44, f"Expected 44 jobs, got {len(jobs)}"
    for i in range(1, len(jobs)):
        assert jobs[i]["arm_mode"] != jobs[i - 1]["arm_mode"], f"Consecutive repeat at {i}: {jobs[i]}"
    return jobs


def locked_aux_paths() -> dict[str, Path]:
    return {
        "protocol_md": HERE / "PROTOCOL.md",
        "run_sensitivity_suite_py": Path(__file__).resolve(),
        "holdout_common_eval_py": HOLDOUT_DIR / "common_eval.py",
        "b0_run_serial_control_py": B0_DIR / "run_serial_control.py",
        "asym_run_suite_py": ASYM_DIR / "run_asymmetric_suite.py",
    }


def write_input_lock() -> dict:
    from research.native_24scene_mechanism_ablation_v1.common import hashes, verify

    if LOCK_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing lock: {LOCK_PATH}")
    verify_release_manifest(ROOT) if is_standalone_release(ROOT) else verify()
    ws_hashes = hashes()
    aux_hashes = {k: sha256_file(p) for k, p in locked_aux_paths().items()}
    payload = {
        "experiment": "interface_and_schedule_sensitivity_v1",
        "physical_gpu": 0,
        "episodes_per_batch": 6,
        "horizon": 600,
        "dev_calibrated_downstream_parameters": {
            "theta_ferr_dev_m": THETA_FERR_DEV_M,
            "theta_dlb_dev_m": THETA_DLB_DEV_M,
            "defer_wait_steps": DEFER_WAIT_STEPS,
            "defer_max_retries": DEFER_MAX_RETRIES,
        },
        "asymmetric_geometry_parameters": ASYM_PARAMS,
        "schedule": build_schedule(),
        "aux_sha256": aux_hashes,
        "workspace_locked_file_count": len(ws_hashes),
        "workspace_hashes": ws_hashes,
    }
    LOCK_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"LOCKED {LOCK_PATH} (44 jobs, {len(aux_hashes)} aux files, {len(ws_hashes)} workspace files)")
    return payload


def verify_input_lock() -> dict:
    if is_standalone_release(ROOT):
        verify_release_manifest(ROOT)
        lock = json.loads(LOCK_PATH.read_text(encoding='utf-8'))
        assert build_schedule() == lock['schedule'], 'Precommitted schedule drifted!'
        return lock
    from research.native_24scene_mechanism_ablation_v1.common import hashes, verify

    assert LOCK_PATH.exists(), f"Missing lock file: {LOCK_PATH}"
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    verify_release_manifest(ROOT) if is_standalone_release(ROOT) else verify()
    assert hashes() == lock["workspace_hashes"], "Workspace 58 locked file hashes drifted!"
    cur_aux = {k: sha256_file(p) for k, p in locked_aux_paths().items()}
    assert cur_aux == lock["aux_sha256"], f"Aux hashes drifted: {cur_aux}"
    assert build_schedule() == lock["schedule"], "Schedule drifted!"
    return lock


def make_sensitivity_raw_cost(arm_mode: str):
    import torch

    def raw_cost(self, state, action, t):
        p = state[:, :10].reshape(-1, 5, 2)
        center = p.mean(dim=1)
        goal = (center - self.target).square().sum(-1)
        change = (action - self.nominal).square().sum(-1)
        points = torch.cat((self.last_positions, p[:, None]), dim=1)
        pair = torch.linalg.vector_norm(points[:, :, self.first] - points[:, :, self.second], dim=-1) - 0.14
        pair_penalty = torch.relu(0.008 - pair).square().sum((1, 2))
        wc = torch.stack((self.centers[:, t], self.centers[:, t], self.centers[:, t], self.centers[:, t + 1]), dim=1)
        wa = torch.stack((self.angles[:, t], self.angles[:, t], self.angles[:, t], self.angles[:, t + 1]), dim=1)
        delta = points[:, :, :, None] - wc[:, :, None]
        cosine, sine = torch.cos(wa)[:, :, None], torch.sin(wa)[:, :, None]
        local = torch.stack(
            (
                cosine * delta[..., 0] + sine * delta[..., 1],
                -sine * delta[..., 0] + cosine * delta[..., 1],
            ),
            dim=-1,
        )
        q = local.abs() - self.half
        sdf = torch.linalg.vector_norm(q.clamp_min(0), dim=-1) + q.amax(-1).clamp_max(0)
        wall_gap = sdf - 0.07 - (4 / 600)
        wall_penalty = torch.relu(0.008 - wall_gap).square().sum((1, 2, 3))

        x_corr = local[:, 3, :, 0, 0]
        y_corr = 0.5 * (local[:, 3, :, 0, 1] + local[:, 3, :, 1, 1])
        h_corr = 0.5 * (local[:, 3, :, 1, 1] - local[:, 3, :, 0, 1]) - 1.5
        hc = (h_corr - 0.078).clamp_min(0.01)

        c_corr = 0.5 * (self.centers[:, t, 0] + self.centers[:, t, 1])
        th = self.angles[:, t, 0]
        ct, st = torch.cos(th), torch.sin(th)
        td = self.target - c_corr
        tx_corr = ct * td[:, 0] + st * td[:, 1]
        in_stage_B = ((tx_corr > 0.0) & (tx_corr < 1.65)).float()[:, None]

        w_in = torch.sigmoid((x_corr - (-1.45)) / 0.12) * torch.sigmoid((0.50 - x_corr) / 0.08) * in_stage_B

        rel = (p - center[:, None]) - self.slots
        err_long = ct[:, None] * rel[..., 0] + st[:, None] * rel[..., 1]
        err_lat = -st[:, None] * rel[..., 0] + ct[:, None] * rel[..., 1]

        funnel_res = torch.relu(y_corr.abs() - hc - 0.35 * torch.relu(-0.62 - x_corr))
        lat_term = (1.0 - w_in) * err_lat.square() + w_in * (y_corr.square() + 6.0 * funnel_res.square())
        shape = (err_long.square() + lat_term).mean(-1)

        is_faulty = (self.g.squeeze(-1) < 0.9).float()
        faulty_drive = (w_in * is_faulty * torch.relu(0.85 - x_corr).square()).mean(-1)

        if arm_mode in ("u_ferr_gate", "u_dlb_screen_defer", "u_h12_retry_defer", "v3_ungated_no_bridge"):
            cost = (
                5.0 * goal
                + 7.2 * shape
                + 1.5 * faulty_drive
                + 0.05 * change
                + 50000.0 * (pair_penalty + wall_penalty)
            )
            if t == self.H - 1:
                cost = cost + 24.0 * goal + 9.0 * shape
            return cost

        in_b_1d = in_stage_B.squeeze(-1)
        x_mean = x_corr.mean(dim=-1)
        if arm_mode == "v3_exit_no_bridge":
            w_b_exit = in_b_1d * torch.sigmoid((x_mean - 0.50) / 0.08)
        elif arm_mode == "sched_x0_035":
            w_b_exit = in_b_1d * torch.sigmoid((x_mean - 0.35) / 0.08)
        elif arm_mode == "sched_x0_065":
            w_b_exit = in_b_1d * torch.sigmoid((x_mean - 0.65) / 0.08)
        elif arm_mode == "sched_hard_050":
            w_b_exit = in_b_1d * (x_mean >= 0.50).float()
        elif arm_mode == "fixed_compromise_wt":
            w_b_exit = in_b_1d * 0.5
        else:
            raise ValueError(f"Unsupported arm_mode in make_sensitivity_raw_cost: {arm_mode}")

        w_goal = 5.0 - 1.0 * w_b_exit
        w_shape = 7.2 + 0.8 * w_b_exit
        cost = (
            w_goal * goal
            + w_shape * shape
            + 1.5 * faulty_drive
            + 0.05 * change
            + 50000.0 * (pair_penalty + wall_penalty)
        )
        if t == self.H - 1:
            cost = cost + (24.0 - 4.0 * w_b_exit) * goal + (9.0 + 1.0 * w_b_exit) * shape
        return cost

    return raw_cost


def fast_public_h12_endpoint_screen(public_ctx: dict) -> dict:
    """
    Executes ONLY the causal forecast + H_b=12 free-endpoint relaxation SOCP (`EndpointSolver`)
    already used inside `plan_handoff` (~0.11 s), returning `nominal_lower_bound` and `elapsed_seconds`.
    """
    from research.causal_capture_planning_reference_v1.planner import (
        Config,
        EndpointSolver,
        endpoint_intervals,
        validate,
    )
    from research.rotating_capture_reference_v1.planner import forecast_context

    t0 = time.perf_counter()
    predicted, omega = forecast_context(public_ctx, 12)
    c = validate(predicted)
    cfg = Config()
    lo, hi = endpoint_intervals(
        c["positions"][None],
        c["velocities"][None],
        c["queue"][None],
        c["gains"][None],
        c["delays"][None],
        12,
        np.eye(2),
    )
    lo, hi = lo[0].T, hi[0].T
    ep_sol = EndpointSolver().solve(lo, hi, c["slots"], c["target"], cfg.capture)
    dt = time.perf_counter() - t0
    return dict(
        horizon=12,
        screen_only=True,
        accepted=False,
        reason="dlb_screen_deferred",
        nominal_lower_bound=float(ep_sol["lower"].min()),
        endpoint_solver_status=str(ep_sol["status"]),
        angular_increment_per_frame=float(omega),
        elapsed_seconds=dt,
        elapsed_with_terminal_prediction_seconds=dt,
    )


def make_patched_bridge_modify(arm_mode: str):
    """
    Returns an in-memory `Bridge.modify` replacement for `u_ferr_gate`, `u_dlb_screen_defer`,
    and `u_h12_retry_defer` obeying the exact same public-context contract (`KEYS`) and recording
    all deferral events and solver seconds inside `self.events` and `self.rows['elapsed_seconds']`.
    """
    from research.capture_tracking_reference_v1.controller import Tracker
    from research.causal_capture_planning_reference_v1.planner import assignments
    from research.mppi_solver_diagnostic_v1.model import KEYS
    from research.strong_reference_seed_transfer_v1.analysis.profile import canonical_templates

    perms_5 = assignments(5)

    def patched_modify(
        self, base, context, *, frame, stage, previous_stage, distance, command, direction, next_target
    ):
        if set(context) != set(KEYS):
            raise ValueError("Only inherited public predictive context allowed")
        next_target = np.asarray(next_target, float)
        if next_target.shape != (self.e, 2) or not np.isfinite(next_target).all():
            raise ValueError("One finite known Cwaypoint per scene required")
        base = np.asarray(base)
        if base.shape != (self.e, 5, 2):
            raise ValueError("Original bounded five-agent proposal batch required")
        if self.pending:
            raise RuntimeError("Previous root must commit actual issued commands")
        if not hasattr(self, "_defer_counts"):
            self._defer_counts = np.zeros(self.e, dtype=int)
            self._next_allowed_frame = np.zeros(self.e, dtype=int)

        started = time.perf_counter()
        stage, previous_stage, distance, command, direction = map(
            np.asarray, (stage, previous_stage, distance, command, direction)
        )
        now = dict(
            centers=np.array(context["wall_centers"][:, 0], copy=True),
            angles=np.array(context["wall_angles"][:, 0], copy=True),
            direction=direction.copy(),
        )
        used, activated, expired = np.zeros(self.e, bool), np.zeros(self.e, bool), np.zeros(self.e, bool)
        try:
            if self.enabled:
                for ep in list(self.active):
                    tracker = self.active[ep]
                    reason = (
                        "stage_changed"
                        if stage[ep] != 1
                        else "plan_exhausted"
                        if tracker.step == len(tracker.nominal)
                        else None
                    )
                    if reason:
                        self.events.append(
                            dict(kind="exit", episode=ep, root=int(frame), reason=reason, steps=tracker.step)
                        )
                        expired[ep] = reason == "plan_exhausted"
                        del self.active[ep]
                if self.previous is not None:
                    ready = (
                        (stage == 1)
                        & (previous_stage == 1)
                        & (distance <= np.float32(0.16))
                        & (~self.attempted)
                        & (int(frame) >= self._next_allowed_frame)
                    )
                    for ep0 in np.flatnonzero(ready):
                        ep = int(ep0)
                        d = self.previous["direction"][ep]
                        rotation = np.array([[d[0], -d[1]], [d[1], d[0]]], dtype=np.float32)
                        local = np.einsum("k,kij->ij", command[ep], canonical_templates())
                        slots = local @ rotation.T
                        pos = np.asarray(context["positions"][ep], dtype=np.float32)
                        rel = pos - pos.mean(0)
                        ferr_pub = float(np.linalg.norm(rel[None, :, :] - slots[perms_5], axis=-1).mean(-1).min())

                        if arm_mode == "u_ferr_gate":
                            if ferr_pub > THETA_FERR_DEV_M:
                                self.events.append(
                                    dict(
                                        kind="ferr_gate_defer",
                                        episode=ep,
                                        root=int(frame),
                                        public_center_distance=float(distance[ep]),
                                        public_ferr=ferr_pub,
                                        threshold_ferr_m=THETA_FERR_DEV_M,
                                    )
                                )
                                continue

                        public = {
                            k: np.array(context[k][ep], copy=True)
                            for k in ("positions", "velocities", "queue", "gains", "delays", "target")
                        }
                        public.update(
                            slots=slots,
                            wall_centers_history=np.stack((self.previous["centers"][ep], now["centers"][ep])),
                            wall_angles_history=np.stack((self.previous["angles"][ep], now["angles"][ep])),
                        )

                        if arm_mode in ("u_dlb_screen_defer", "u_h12_retry_defer"):
                            if self._defer_counts[ep] < DEFER_MAX_RETRIES:
                                scr = fast_public_h12_endpoint_screen(public)
                                if scr["nominal_lower_bound"] > THETA_DLB_DEV_M:
                                    self._defer_counts[ep] += 1
                                    self._next_allowed_frame[ep] = int(frame) + DEFER_WAIT_STEPS
                                    self.events.append(
                                        dict(
                                            kind="screen_defer",
                                            episode=ep,
                                            root=int(frame),
                                            defer_index=int(self._defer_counts[ep]),
                                            public_center_distance=float(distance[ep]),
                                            public_ferr=ferr_pub,
                                            threshold_dlb_m=THETA_DLB_DEV_M,
                                            queries=[scr],
                                        )
                                    )
                                    continue

                        if arm_mode == "u_h12_retry_defer" and self._defer_counts[ep] < DEFER_MAX_RETRIES:
                            # Screen passed (d_LB <= THETA_DLB_DEV_M): run H_b = 12; if rejected, defer instead of H_b = 20!
                            res12, plan12 = self.planner((public, 12, next_target[ep].copy()))
                            if res12["accepted"]:
                                self.attempted[ep] = True
                                event = dict(
                                    kind="entry",
                                    episode=ep,
                                    root=int(frame),
                                    queries=[res12],
                                    accepted=True,
                                    horizon=12,
                                    prior_deferrals=int(self._defer_counts[ep]),
                                    public_center_distance=float(distance[ep]),
                                    next_target=next_target[ep].tolist(),
                                )
                                tracker = Tracker(public, plan12, enabled=True)
                                self.active[ep] = tracker
                                activated[ep] = True
                                event["tracker_construction_seconds"] = tracker.construction_seconds
                                self.events.append(event)
                                self.plans.append(
                                    dict(
                                        episode=ep,
                                        root=int(frame),
                                        horizon=12,
                                        commands=plan12.copy(),
                                        context=dict(public, next_target=next_target[ep].copy()),
                                    )
                                )
                            else:
                                self._defer_counts[ep] += 1
                                self._next_allowed_frame[ep] = int(frame) + DEFER_WAIT_STEPS
                                self.events.append(
                                    dict(
                                        kind="h12_fail_defer",
                                        episode=ep,
                                        root=int(frame),
                                        defer_index=int(self._defer_counts[ep]),
                                        public_center_distance=float(distance[ep]),
                                        public_ferr=ferr_pub,
                                        queries=[res12],
                                    )
                                )
                            continue

                        # Standard committed entry query (12, then 20 fallback)
                        self.attempted[ep] = True
                        event = dict(
                            kind="entry",
                            episode=ep,
                            root=int(frame),
                            queries=[],
                            accepted=False,
                            prior_deferrals=int(self._defer_counts[ep]),
                            public_center_distance=float(distance[ep]),
                            next_target=next_target[ep].tolist(),
                        )
                        self.events.append(event)
                        for horizon in (12, 20):
                            result, plan = self.planner((public, horizon, next_target[ep].copy()))
                            event["queries"].append(result)
                            if result["accepted"]:
                                tracker = Tracker(public, plan, enabled=True)
                                self.active[ep] = tracker
                                activated[ep] = True
                                event.update(
                                    accepted=True,
                                    horizon=horizon,
                                    tracker_construction_seconds=tracker.construction_seconds,
                                )
                                self.plans.append(
                                    dict(
                                        episode=ep,
                                        root=int(frame),
                                        horizon=horizon,
                                        commands=plan.copy(),
                                        context=dict(public, next_target=next_target[ep].copy()),
                                    )
                                )
                                break
            proposed = base if not self.active else base.copy()
            for ep, tracker in self.active.items():
                np.testing.assert_array_equal(tracker.queue, context["queue"][ep])
                proposed[ep] = tracker.command(context["positions"][ep], context["velocities"][ep])
                self.pending.append(ep)
                used[ep] = True
            self.rows.append(
                dict(
                    frame=np.full(self.e, frame),
                    stage=stage.copy(),
                    previous_stage=previous_stage.copy(),
                    distance=distance.copy(),
                    attempted=self.attempted.copy(),
                    active=used,
                    activated=activated,
                    exhausted=expired,
                    mpc_proposed=base.copy(),
                    overlay_proposed=proposed.copy(),
                    proposal_change_norm=np.linalg.norm(proposed - base, axis=(-1, -2)),
                    qp_change_norm=np.zeros(self.e),
                    elapsed_seconds=np.full(self.e, time.perf_counter() - started),
                )
            )
            return proposed
        finally:
            self.previous = now

    return patched_modify


def run_sensitivity_worker(
    run_name: str,
    index: int,
    suite: str,
    scene_seed: int,
    fault_seed: int,
    offset_seed: int,
    arm_mode: str,
    gpu: int,
) -> None:
    import torch
    from research.native_24scene_mechanism_ablation_v1.common import (
        HERE as NATIVE_HERE,
        hashes,
        load,
        read,
        verify,
        write,
    )
    from research.B_native_restoration_baseline_v1 import native_run as base
    from research.handoff_preview_reference_v1 import bridge as handoff_bridge
    from research.mission_external_reference_v1 import run_job as external
    from research.mppi_execution_reference_v1.model import RolloutModel
    from research.native_admission_reference_v1 import controller as native
    from research.parameter_information_routing_v1 import common as source_common
    from research.public_model_validation_native_v1 import controller as public
    from tcfm_mappo.affine_bottleneck import AffineBottleneckScenario
    from vmas.simulator.core import World

    assert arm_mode in ALL_SUPPORTED_ARMS, f"Unexpected arm_mode: {arm_mode}"
    assert suite in ("unseen_24", "asymmetric_24"), f"Unexpected suite: {suite}"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    verify_release_manifest(ROOT) if is_standalone_release(ROOT) else verify()
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    assert read(((ROOT / f"protocols/preflight_gpu{gpu}.json") if (ROOT / f"protocols/preflight_gpu{gpu}.json").exists() else (NATIVE_HERE / f"preflight_gpu{gpu}.json")))["passed"]

    job = dict(
        index=int(index),
        suite=suite,
        mode=arm_mode,
        gpu=int(gpu),
        scene_seed=int(scene_seed),
        fault_seed=int(fault_seed),
        offset_seed=int(offset_seed),
        name=run_name,
    )

    output = OUT_DIR / "runs" / run_name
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
    asym_meta: dict = {}
    work = dict(
        attempt_calls=0,
        completed_calls=0,
        attempted_world_frames=0,
        completed_world_frames=0,
        step_seconds=0.0,
    )
    started = perf_counter()
    disable_bridge = arm_mode in ("v3_ungated_no_bridge", "v3_exit_no_bridge")
    patch_bridge_rule = arm_mode in ("u_ferr_gate", "u_dlb_screen_defer", "u_h12_retry_defer")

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
        if t == 0 and suite == "asymmetric_24" and not asym_meta:
            sc_root = owner.scenario
            asym_meta["b_perp_m"] = sc_root.asym_b_perp.detach().cpu().numpy().tolist()
            asym_meta["b_par_m"] = sc_root.asym_b_par.detach().cpu().numpy().tolist()
            asym_meta["beta_0_deg"] = np.degrees(sc_root.asym_beta_0_rad.detach().cpu().numpy()).tolist()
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

    try:
        with ExitStack() as stack:
            setter = type(os.environ).__setitem__

            def enforce_env(environ, key, value):
                return setter(environ, key, str(gpu) if key == "CUDA_VISIBLE_DEVICES" else value)

            stack.enter_context(patch.object(type(os.environ), "__setitem__", enforce_env))
            stack.enter_context(patch.object(base, "HERE", output))
            stack.enter_context(patch.object(base, "native", lambda *a: native_path))
            stack.enter_context(patch.object(base, "verify", verify))
            stack.enter_context(patch.object(base, "hashes", hashes))
            stack.enter_context(patch.object(base, "PROCESS_STARTED", started))
            stack.enter_context(patch.object(source_common, "JOBS", routed_jobs))
            stack.enter_context(patch.object(native.AuditedDelegate, "__call__", delegated))
            stack.enter_context(patch.object(World, "step", charged))
            stack.enter_context(patch.object(external, "installed", installed))

            if suite == "asymmetric_24":
                stack.enter_context(
                    patch.object(
                        AffineBottleneckScenario,
                        "reset_world_at",
                        make_asymmetric_reset_wrapper(AffineBottleneckScenario.reset_world_at, int(offset_seed)),
                    )
                )

            if disable_bridge:
                orig_bridge_init = handoff_bridge.Bridge.__init__

                def bridge_disabled_init(self_b, environments, *, enabled=True, planner=handoff_bridge.query):
                    orig_bridge_init(self_b, environments, enabled=False, planner=planner)

                stack.enter_context(patch.object(handoff_bridge.Bridge, "__init__", bridge_disabled_init))
            elif patch_bridge_rule:
                stack.enter_context(
                    patch.object(handoff_bridge.Bridge, "modify", make_patched_bridge_modify(arm_mode))
                )

            custom_raw_cost = make_sensitivity_raw_cost(arm_mode)
            stack.enter_context(patch.object(RolloutModel, "raw_cost", custom_raw_cost))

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
            asymmetric_metadata=asym_meta if suite == "asymmetric_24" else None,
            engine=eng,
            upstream_rollouts_per_world_root=4052,
            validation_rollouts_per_world_root=0,
            from_step_zero=True,
            all_issued_commands_verified=True,
            projection_after_safety_filter=False,
            tail_plan_writeback=False,
        )
        verify_release_manifest(ROOT) if is_standalone_release(ROOT) else verify()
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


def evaluate_sensitivity_run(run_root: Path) -> dict:
    """Evaluates standard metrics plus deferral counts, deferred screen/SCP durations, and direct Stage-B captures."""
    from research.native_24scene_mechanism_ablation_v1.common import load, read
    from research.paired_margin_future_check_v1.metrics import task_metrics

    ev = common_eval.evaluate_single_run(run_root)
    native_dir = run_root / "source_reproduced/runs/neither"
    strong_dir = native_dir / "native_run/strongest_arm"
    tp = load(next(strong_dir.glob("task_preserving*.npz")))
    sub = load(strong_dir / "native_substeps.npz")
    jp = read(strong_dir / "joint_projection.json")
    cap_events = read(native_dir / "capture_events.json")

    _, active = task_metrics(tp, sub)
    pos = tp["positions"][:, :600]
    cdir = tp["corridor_direction_trace"]
    cnorm = np.stack([-cdir[..., 1], cdir[..., 0]], axis=-1)
    ccen = tp["corridor_center_trace"]
    rel = pos - ccen[:, :, None, :]
    long_pos = (rel * cdir[:, :, None, :]).sum(-1)
    lat_pos = (rel * cnorm[:, :, None, :]).sum(-1)
    h_eval = tp["corridor_width"] / 2.0 - 0.078
    in_stage_b = (tp["stage_before"] == 1) & active
    reg_mask = (
        in_stage_b[:, :, None]
        & (long_pos > -0.85)
        & (long_pos < -0.58)
        & (np.abs(lat_pos) > h_eval[:, :, None] + 0.05)
    )
    ev["entrance_occ_frames_per_ep"] = reg_mask.any(-1).sum(1).astype(int).tolist()
    ev["entrance_occ_frames_total"] = int(sum(ev["entrance_occ_frames_per_ep"]))

    hard_calls = hard_iters = soft_lp_calls = soft_qp_calls = soft_qp_iters = 0
    for item in jp:
        hc = len(item.get("solver", []))
        hi = sum(int(s.get("iterations", 0)) for s in item.get("solver", []) if s.get("iterations") is not None)
        hard_calls += hc
        hard_iters += hi
        rest = item.get("restoration")
        if isinstance(rest, dict) and rest.get("attempted", True):
            for it in rest.get("iterations", []):
                if it.get("LP_status") is not None:
                    soft_lp_calls += 1
                if it.get("QP_iterations") is not None or it.get("QP_status") is not None:
                    soft_qp_calls += 1
                    soft_qp_iters += int(it.get("QP_iterations", 0) or 0)

    ev["layer3_full_accounting"] = {
        "hard_osqp_calls_600": hard_calls,
        "hard_osqp_iters_600": hard_iters,
        "soft_lp_calls_600": soft_lp_calls,
        "soft_osqp_calls_600": soft_qp_calls,
        "soft_osqp_iters_600": soft_qp_iters,
        "total_osqp_calls_600": hard_calls + soft_qp_calls,
        "total_osqp_iters_600": hard_iters + soft_qp_iters,
    }

    # Count deferrals and extra deferred query times
    ev_list = cap_events["events"] if isinstance(cap_events, dict) and "events" in cap_events else cap_events
    ferr_defers = [0] * 6
    screen_defers = [0] * 6
    h12_fail_defers = [0] * 6
    deferred_query_sec = [0.0] * 6
    for e in ev_list:
        if not isinstance(e, dict):
            continue
        knd = e.get("kind")
        ep = int(e.get("episode", -1))
        if knd == "ferr_gate_defer":
            ferr_defers[ep] += 1
        elif knd == "screen_defer":
            screen_defers[ep] += 1
            for q in e.get("queries", []):
                deferred_query_sec[ep] += float(q.get("elapsed_with_terminal_prediction_seconds", q.get("elapsed_seconds", 0.0)))
        elif knd == "h12_fail_defer":
            h12_fail_defers[ep] += 1
            for q in e.get("queries", []):
                deferred_query_sec[ep] += float(q.get("elapsed_with_terminal_prediction_seconds", q.get("elapsed_seconds", 0.0)))

    comp_b_ep = [bool(tp["reached"][e, :][tp["stage_before"][e, :] == 1].any()) for e in range(6)]
    comp_c_ep = tp["complete"].any(1).astype(bool).tolist()
    ev["comp_b_ep"] = comp_b_ep
    ev["comp_c_ep"] = comp_c_ep
    direct_b_count = sum(
        1 for ep in range(6) if comp_b_ep[ep] and ev["bridge_per_ep"][ep] is None
    )
    ev["deferral_accounting"] = {
        "ferr_gate_defer_frames_per_ep": ferr_defers,
        "screen_defer_count_per_ep": screen_defers,
        "h12_fail_defer_count_per_ep": h12_fail_defers,
        "deferred_query_seconds_per_ep": deferred_query_sec,
        "total_ferr_gate_defer_frames": int(sum(ferr_defers)),
        "total_screen_defers": int(sum(screen_defers)),
        "total_h12_fail_defers": int(sum(h12_fail_defers)),
        "total_deferred_query_seconds": float(sum(deferred_query_sec)),
        "direct_no_bridge_B_captures": int(direct_b_count),
    }
    return ev


def run_driver() -> None:
    lock = verify_input_lock()
    logs_dir = OUT_DIR / "logs"
    tel_dir = OUT_DIR / "telemetry"
    runs_dir = OUT_DIR / "runs"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    tel_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    schedule = lock["schedule"]
    manifest = (
        json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if MANIFEST_PATH.exists()
        else {
            "experiment": "interface_and_schedule_sensitivity_v1",
            "total_jobs": len(schedule),
            "completed_jobs": 0,
            "runs": {},
        }
    )

    t0_all = perf_counter()
    for job in schedule:
        rname = job["run_name"]
        run_dir = runs_dir / rname
        if run_dir.exists() and (run_dir / "result.json").exists():
            res = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
            if res.get("complete"):
                print(f"[sensitivity {job['index'] + 1}/{len(schedule)}] Skipping already completed {rname}", flush=True)
                continue
        if run_dir.exists():
            raise FileExistsError(f"Incomplete run directory exists: {run_dir}")

        verify_input_lock()
        cmd = [
            str(VENV_PY),
            str(Path(__file__).resolve()),
            "--worker",
            rname,
            str(job["index"]),
            job["suite"],
            str(job["scene_seed"]),
            str(job["fault_seed"]),
            str(job["offset_seed"]),
            job["arm_mode"],
            str(job["gpu"]),
        ]
        print(
            f"[sensitivity {job['index'] + 1}/{len(schedule)}] Launching {rname} "
            f"({job['block']}, suite={job['suite']})...",
            flush=True,
        )
        tel_summary = common_eval.run_subprocess_with_telemetry(
            cmd=cmd,
            log_path=logs_dir / f"{rname}.log",
            telemetry_path=tel_dir / f"{rname}_telemetry.json",
            gpu=job["gpu"],
            sample_interval_s=5.0,
        )
        assert tel_summary["returncode"] == 0, f"Worker failed for {rname}: rc={tel_summary['returncode']}"
        manifest["runs"][rname] = {
            "job": job,
            "returncode": tel_summary["returncode"],
            "subprocess_wall_seconds": tel_summary["subprocess_wall_seconds"],
            "telemetry_summary": tel_summary,
        }
        manifest["completed_jobs"] = len(manifest["runs"])
        manifest["driver_elapsed_seconds"] = perf_counter() - t0_all
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"[sensitivity {job['index'] + 1}/{len(schedule)}] Finished {rname}: "
            f"wall={tel_summary['subprocess_wall_seconds']:.2f}s",
            flush=True,
        )

    verify_input_lock()


def _load_reference_arm_from_shipped_csv(suite_name: str, csv_arm: str, c_steps_24: list[int]) -> dict:
    rows = list(
        csv.DictReader((ROOT / "data/interface_and_schedule_sensitivity_summary.csv").open("r", encoding="utf-8"))
    )
    srow = next(r for r in rows if r["suite"] == suite_name and r["arm"] == csv_arm)

    def _split_ints(val: str) -> list[int]:
        return [int(x) for x in val.split("/")]

    return {
        "suite": suite_name,
        "arm": f"{csv_arm}_serial_gpu0" if csv_arm in ("v3_ungated", "v3_b_exit_base") else csv_arm,
        "source": "shipped_csv_fallback",
        "completed_B": int(srow["completed_B"]),
        "completed_ABC": int(srow["completed_ABC"]),
        "safe_completed_ABC": int(srow["safe_completed_ABC"]),
        "mean_A": float(srow["mean_A"]) if srow["mean_A"] != "" else None,
        "mean_B": float(srow["mean_B"]) if srow["mean_B"] != "" else None,
        "mean_C_capped": float(srow["mean_C_capped"]),
        "median_C_capped": float(srow["median_C_capped"]),
        "paired_Gate_minus_Arm_mean": float(srow["Gate_minus_Arm_mean"]),
        "paired_Gate_minus_Arm_median": float(srow["Gate_minus_Arm_median"]),
        "paired_Gate_FTM": _split_ints(srow["Gate_minus_Arm_FTM"]),
        "paired_Arm_minus_Ung_mean": float(srow["Arm_minus_Ung_mean"]),
        "paired_Arm_minus_Ung_median": float(srow["Arm_minus_Ung_median"]),
        "paired_vs_Ung_FTM": _split_ints(srow["Arm_minus_Ung_FTM"]),
        "active_contacts_ep_fr": _split_ints(srow["active_contacts_ep_fr"]),
        "active_overlaps_ep_fr": _split_ints(srow["active_overlaps_ep_fr"]),
        "min_literal_gap_mm": float(srow["min_literal_gap_mm"]),
        "scenes_below_8mm": int(srow["scenes_below_8mm"]),
        "entrance_occ_frames": int(srow["entrance_occ_frames"]),
        "direct_no_bridge_B_captures": int(srow["direct_no_bridge_B"]),
        "bridge_committed_entries": int(srow["bridge_committed_entries"]),
        "query_ferr_mean": float(srow["query_ferr_mean"]) if srow["query_ferr_mean"] != "" else None,
        "h20_fallbacks": int(srow["h20_fallbacks"]),
        "ferr_gate_defer_frames": int(srow["ferr_gate_defer_frames"]),
        "screen_defers": int(srow["screen_defers"]),
        "h12_fail_defers": int(srow["h12_fail_defers"]),
        "deferred_query_s": float(srow["deferred_query_s"]),
        "h12_committed_query_s": float(srow["h12_committed_s"]),
        "h20_committed_query_s": float(srow["h20_committed_s"]),
        "upstream_planning_s": float(srow["upstream_planning_s"]),
        "bridge_total_s": float(srow["bridge_total_s"]),
        "point_proj_s": float(srow["point_proj_s"]),
        "world_step_plus_glue_s": float(srow["world_step_plus_glue_s"]),
        "elapsed_s": float(srow["elapsed_s"]),
        "total_osqp_calls_600": int(srow["total_osqp_calls_600"]),
        "total_osqp_iters_600": int(srow["total_osqp_iters_600"]),
        "soft_lp_calls_600": int(srow["soft_lp_calls_600"]),
        "c_steps_24": list(c_steps_24),
    }


def summarize_suite() -> dict:
    verify_input_lock()
    holdout_out = Path(os.environ.get("CHS_HOLDOUT_OUT_DIR", str(ROOT / "outputs/unseen_seed_holdout")))
    sota_out = Path(os.environ.get("CHS_SOTA14_OUT_DIR", str(ROOT / "outputs/sota_14arms")))
    asym_out = Path(os.environ.get("CHS_ASYM_OUT_DIR", str(ROOT / "outputs/asymmetric_corridor")))

    def _pick_complete_base(
        candidates: list[Path], batches: list[dict], required_arms: tuple[str, ...]
    ) -> Path | None:
        for base in candidates:
            if all(
                is_complete_raw_run_archive(base / "runs" / f"{b['batch']}_{req_arm}")
                for b in batches
                for req_arm in required_arms
            ):
                return base
        return None

    holdout_ref_base = _pick_complete_base(
        [holdout_out, HOLDOUT_DIR],
        UNSEEN_BATCHES,
        ("v3_ungated_serial_gpu0", "v3_b_exit_base_serial_gpu0"),
    )
    sota_ref_base = _pick_complete_base([sota_out, SOTA_DIR], UNSEEN_BATCHES, ("v3_exit_no_bridge",))
    asym_ref_base = _pick_complete_base(
        [asym_out, ASYM_DIR],
        ASYM_SUITE_BATCHES,
        ("v3_ungated_serial_gpu0", "v3_b_exit_base_serial_gpu0"),
    )

    # Evaluate all 44 new runs + cross-check bit-identical pairing against sealed u0-u3 and a0-a3 anchors!
    for b in UNSEEN_BATCHES:
        bname = b["batch"]
        anchors = (
            [
                holdout_ref_base / "runs" / f"{bname}_v3_ungated_serial_gpu0",
                holdout_ref_base / "runs" / f"{bname}_v3_b_exit_base_serial_gpu0",
            ]
            if holdout_ref_base is not None
            else []
        )
        cands = anchors + [
            OUT_DIR / "runs" / f"{bname}_{arm}"
            for arm in (BLOCK1_INTERFACE_ARMS + BLOCK2_SCHEDULE_ARMS)
        ]
        assert common_eval.verify_paired_inputs_across_runs(cands), f"Unseen pairing mismatch in {bname}"

    for b in ASYM_SUITE_BATCHES:
        bname = b["batch"]
        anchors = (
            [
                asym_ref_base / "runs" / f"{bname}_v3_ungated_serial_gpu0",
                asym_ref_base / "runs" / f"{bname}_v3_b_exit_base_serial_gpu0",
            ]
            if asym_ref_base is not None
            else []
        )
        cands = anchors + [OUT_DIR / "runs" / f"{bname}_{arm}" for arm in BLOCK3_ASYM_ARMS]
        assert common_eval.verify_paired_inputs_across_runs(cands), f"Asymmetric pairing mismatch in {bname}"

    def _agg_arm(suite_name: str, batches: list[dict], arm: str, run_base: Path, gate_ref_steps: list[int], ung_ref_steps: list[int]) -> dict:
        evs = [evaluate_sensitivity_run(run_base / "runs" / f"{b['batch']}_{arm}") for b in batches]
        c_capped = [c for ev in evs for c in ev["capped_C_frames"]]
        a_steps = [a for ev in evs for a in ev["A_frames"] if a is not None]
        b_steps = [bb for ev in evs for bb in ev["B_frames"] if bb is not None]
        comp_abc = sum(sum(ev["comp_c_ep"]) for ev in evs)
        comp_b = sum(sum(ev["comp_b_ep"]) for ev in evs)
        act_con_ep = sum(sum(1 for x in ev["contact_frames_per_ep"] if x > 0) for ev in evs)
        act_con_fr = sum(sum(ev["contact_frames_per_ep"]) for ev in evs)
        act_ovl_ep = sum(sum(1 for x in ev["overlap_frames_per_ep"] if x > 0) for ev in evs)
        act_ovl_fr = sum(sum(ev["overlap_frames_per_ep"]) for ev in evs)
        safe_abc = sum(
            1
            for ev in evs
            for ep in range(6)
            if ev["comp_c_ep"][ep] and ev["contact_frames_per_ep"][ep] == 0 and ev["overlap_frames_per_ep"][ep] == 0
        )
        min_gap_mm = min(ev["min_literal_gap_mm"] for ev in evs)
        below_8mm = sum(1 for ev in evs for g in ev["min_literal_gap_mm_per_ep"] if g < 8.0)
        occ_total = sum(ev["entrance_occ_frames_total"] for ev in evs)
        bridge_queries = sum(sum(1 for b in ev["bridge_per_ep"] if b is not None) for ev in evs)
        direct_b = sum(ev["deferral_accounting"]["direct_no_bridge_B_captures"] for ev in evs)
        h20_count = sum(ev["bridge_h20_count"] for ev in evs)
        q_ferrs = [b["query_time_bridge_ferr"] for ev in evs for b in ev["bridge_per_ep"] if b is not None]
        ferr_mean = float(np.mean(q_ferrs)) if q_ferrs else None

        h12_entry_s = sum(ev["bridge_h12_query_seconds"] for ev in evs)
        h20_entry_s = sum(ev["bridge_h20_query_seconds"] for ev in evs)
        defer_q_s = sum(ev["deferral_accounting"]["total_deferred_query_seconds"] for ev in evs)
        bridge_total_s = sum(ev["bridge_wall_seconds"] for ev in evs)
        up_s = sum(ev["upstream_planning_stage_seconds"] for ev in evs)
        qp_s = sum(ev["qp_wall_seconds"] for ev in evs)
        elapsed_s = sum(ev["elapsed_seconds"] for ev in evs)
        world_glue_s = elapsed_s - (up_s + bridge_total_s + qp_s)

        total_osqp = sum(ev["layer3_full_accounting"]["total_osqp_calls_600"] for ev in evs)
        total_osqp_iters = sum(ev["layer3_full_accounting"]["total_osqp_iters_600"] for ev in evs)
        soft_lp = sum(ev["layer3_full_accounting"]["soft_lp_calls_600"] for ev in evs)

        diff_gate = np.asarray(gate_ref_steps, dtype=float) - np.asarray(c_capped, dtype=float)
        diff_vs_ung = np.asarray(c_capped, dtype=float) - np.asarray(ung_ref_steps, dtype=float)

        return {
            "suite": suite_name,
            "arm": arm,
            "completed_B": int(comp_b),
            "completed_ABC": int(comp_abc),
            "safe_completed_ABC": int(safe_abc),
            "mean_A": round(float(np.mean(a_steps)), 4) if a_steps else None,
            "mean_B": round(float(np.mean(b_steps)), 4) if b_steps else None,
            "mean_C_capped": round(float(np.mean(c_capped)), 4),
            "median_C_capped": round(float(np.median(c_capped)), 4),
            "paired_Gate_minus_Arm_mean": round(float(diff_gate.mean()), 4),
            "paired_Gate_minus_Arm_median": round(float(np.median(diff_gate)), 4),
            "paired_Gate_FTM": [int((diff_gate < 0).sum()), int((diff_gate == 0).sum()), int((diff_gate > 0).sum())],
            "paired_Arm_minus_Ung_mean": round(float(diff_vs_ung.mean()), 4),
            "paired_Arm_minus_Ung_median": round(float(np.median(diff_vs_ung)), 4),
            "paired_vs_Ung_FTM": [int((diff_vs_ung < 0).sum()), int((diff_vs_ung == 0).sum()), int((diff_vs_ung > 0).sum())],
            "active_contacts_ep_fr": [int(act_con_ep), int(act_con_fr)],
            "active_overlaps_ep_fr": [int(act_ovl_ep), int(act_ovl_fr)],
            "min_literal_gap_mm": round(float(min_gap_mm), 4),
            "scenes_below_8mm": int(below_8mm),
            "entrance_occ_frames": int(occ_total),
            "direct_no_bridge_B_captures": int(direct_b),
            "bridge_committed_entries": int(bridge_queries),
            "query_ferr_mean": round(ferr_mean, 4) if ferr_mean is not None else None,
            "h20_fallbacks": int(h20_count),
            "ferr_gate_defer_frames": sum(ev["deferral_accounting"]["total_ferr_gate_defer_frames"] for ev in evs),
            "screen_defers": sum(ev["deferral_accounting"]["total_screen_defers"] for ev in evs),
            "h12_fail_defers": sum(ev["deferral_accounting"]["total_h12_fail_defers"] for ev in evs),
            "deferred_query_s": round(float(defer_q_s), 3),
            "h12_committed_query_s": round(float(h12_entry_s), 3),
            "h20_committed_query_s": round(float(h20_entry_s), 3),
            "upstream_planning_s": round(float(up_s), 3),
            "bridge_total_s": round(float(bridge_total_s), 3),
            "point_proj_s": round(float(qp_s), 3),
            "world_step_plus_glue_s": round(float(world_glue_s), 3),
            "elapsed_s": round(float(elapsed_s), 3),
            "total_osqp_calls_600": int(total_osqp),
            "total_osqp_iters_600": int(total_osqp_iters),
            "soft_lp_calls_600": int(soft_lp),
            "c_steps_24": c_capped,
        }

    # Reference step vectors from sealed u0-u3 and a0-a3
    if holdout_ref_base is not None:
        u_gate_steps = [c for b in UNSEEN_BATCHES for c in evaluate_sensitivity_run(holdout_ref_base / "runs" / f"{b['batch']}_v3_b_exit_base_serial_gpu0")["capped_C_frames"]]
        u_ung_steps = [c for b in UNSEEN_BATCHES for c in evaluate_sensitivity_run(holdout_ref_base / "runs" / f"{b['batch']}_v3_ungated_serial_gpu0")["capped_C_frames"]]
    else:
        u_rows = list(csv.DictReader((ROOT / "data/unseen_24scenes_episode_summary.csv").open("r", encoding="utf-8")))
        u_gate_steps = [int(r["C_step"]) for r in u_rows if r["arm"] == "v3_b_exit_base"]
        u_ung_steps = [int(r["C_step"]) for r in u_rows if r["arm"] == "v3_ungated"]

    if asym_ref_base is not None:
        a_gate_steps = [c for b in ASYM_SUITE_BATCHES for c in evaluate_sensitivity_run(asym_ref_base / "runs" / f"{b['batch']}_v3_b_exit_base_serial_gpu0")["capped_C_frames"]]
        a_ung_steps = [c for b in ASYM_SUITE_BATCHES for c in evaluate_sensitivity_run(asym_ref_base / "runs" / f"{b['batch']}_v3_ungated_serial_gpu0")["capped_C_frames"]]
    else:
        a_rows = list(csv.DictReader((ROOT / "data/asymmetric_24scenes_5arms_summary.csv").open("r", encoding="utf-8")))
        a_gate_steps = [int(r["C_step_capped"]) for r in a_rows if r["arm"] == "v3_b_exit_base"]
        a_ung_steps = [int(r["C_step_capped"]) for r in a_rows if r["arm"] == "v3_ungated"]

    summary = {
        "experiment": "interface_and_schedule_sensitivity_v1",
        "pairing_verified_unseen_24": True,
        "pairing_verified_asymmetric_24": True,
        "reference_sources": {
            "unseen_holdout": "raw_npz" if holdout_ref_base is not None else "shipped_csv_fallback",
            "unseen_sota_no_bridge": "raw_npz" if sota_ref_base is not None else "shipped_csv_fallback",
            "asymmetric": "raw_npz" if asym_ref_base is not None else "shipped_csv_fallback",
        },
        "raw_npz_paired_arms_verified_unseen_24": (
            (["v3_ungated_serial_gpu0", "v3_b_exit_base_serial_gpu0"] if holdout_ref_base is not None else [])
            + list(BLOCK1_INTERFACE_ARMS + BLOCK2_SCHEDULE_ARMS)
        ),
        "raw_npz_paired_arms_verified_asymmetric_24": (
            (["v3_ungated_serial_gpu0", "v3_b_exit_base_serial_gpu0"] if asym_ref_base is not None else [])
            + list(BLOCK3_ASYM_ARMS)
        ),
        "unseen_24_arms": {},
        "asymmetric_24_arms": {},
    }

    # Reference arms + new unseen arms (always produces all 11 unseen arms + 5 asymmetric arms = 16 rows!)
    if holdout_ref_base is not None:
        summary["unseen_24_arms"]["v3_ungated_serial_gpu0"] = _agg_arm("unseen_24", UNSEEN_BATCHES, "v3_ungated_serial_gpu0", holdout_ref_base, u_gate_steps, u_ung_steps)
        summary["unseen_24_arms"]["v3_b_exit_base_serial_gpu0"] = _agg_arm("unseen_24", UNSEEN_BATCHES, "v3_b_exit_base_serial_gpu0", holdout_ref_base, u_gate_steps, u_ung_steps)
    else:
        summary["unseen_24_arms"]["v3_ungated_serial_gpu0"] = _load_reference_arm_from_shipped_csv("unseen_24", "v3_ungated", u_ung_steps)
        summary["unseen_24_arms"]["v3_b_exit_base_serial_gpu0"] = _load_reference_arm_from_shipped_csv("unseen_24", "v3_b_exit_base", u_gate_steps)

    if sota_ref_base is not None:
        summary["unseen_24_arms"]["v3_exit_no_bridge"] = _agg_arm("unseen_24", UNSEEN_BATCHES, "v3_exit_no_bridge", sota_ref_base, u_gate_steps, u_ung_steps)
    else:
        b14_nb = [
            int(r["C_step_capped"])
            for r in csv.DictReader((ROOT / "data/unseen_24scenes_14arms_full_benchmark.csv").open("r", encoding="utf-8"))
            if r["arm"] == "v3_exit_no_bridge"
        ]
        summary["unseen_24_arms"]["v3_exit_no_bridge"] = _load_reference_arm_from_shipped_csv("unseen_24", "v3_exit_no_bridge", b14_nb)

    for arm in BLOCK1_INTERFACE_ARMS + BLOCK2_SCHEDULE_ARMS:
        summary["unseen_24_arms"][arm] = _agg_arm("unseen_24", UNSEEN_BATCHES, arm, OUT_DIR, u_gate_steps, u_ung_steps)

    # Reference arms + new asymmetric arms
    if asym_ref_base is not None:
        summary["asymmetric_24_arms"]["v3_ungated_serial_gpu0"] = _agg_arm("asymmetric_24", ASYM_SUITE_BATCHES, "v3_ungated_serial_gpu0", asym_ref_base, a_gate_steps, a_ung_steps)
        summary["asymmetric_24_arms"]["v3_b_exit_base_serial_gpu0"] = _agg_arm("asymmetric_24", ASYM_SUITE_BATCHES, "v3_b_exit_base_serial_gpu0", asym_ref_base, a_gate_steps, a_ung_steps)
    else:
        summary["asymmetric_24_arms"]["v3_ungated_serial_gpu0"] = _load_reference_arm_from_shipped_csv("asymmetric_24", "v3_ungated", a_ung_steps)
        summary["asymmetric_24_arms"]["v3_b_exit_base_serial_gpu0"] = _load_reference_arm_from_shipped_csv("asymmetric_24", "v3_b_exit_base", a_gate_steps)

    for arm in BLOCK3_ASYM_ARMS:
        summary["asymmetric_24_arms"][arm] = _agg_arm(
            "asymmetric_24", ASYM_SUITE_BATCHES, arm, OUT_DIR, a_gate_steps, a_ung_steps
        )

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {SUMMARY_PATH}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", action="store_true")
    parser.add_argument("--driver", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--worker", nargs=8, metavar=("RUN_NAME", "IDX", "SUITE", "SCENE_SEED", "FAULT_SEED", "OFFSET_SEED", "ARM_MODE", "GPU"))
    args = parser.parse_args()

    if args.lock:
        write_input_lock()
    elif args.worker:
        rname, idx_s, suite, ss_s, fs_s, os_s, arm, gpu_s = args.worker
        run_sensitivity_worker(
            run_name=rname,
            index=int(idx_s),
            suite=suite,
            scene_seed=int(ss_s),
            fault_seed=int(fs_s),
            offset_seed=int(os_s),
            arm_mode=arm,
            gpu=int(gpu_s),
        )
    elif args.driver:
        run_driver()
        summarize_suite()
    elif args.summarize:
        summarize_suite()
    else:
        parser.error("Specify one of --lock, --driver, --summarize, or --worker")


if __name__ == "__main__":
    main()
