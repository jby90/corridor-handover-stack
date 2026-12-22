"""
Single-Factor Serial Controlled Experiment on Batch b0 (GPU 0, serial execution):
Tests ONLY whether restoring baseline goal/shape weights after the Stage-B corridor exit
(x_corr_mean > 0.50 in Stage B) preserves the task-step gains of `funnel_plus_slack` (V3)
while reducing the downstream `Bridge` (H12 -> H20 fallback) computational cost.

Arms executed strictly SERIALLY on physical GPU 0 (one clean subprocess after another):
  1. `point_proj_serial_gpu0`     : Unmodified baseline `RolloutModel.raw_cost` + `point_proj`
  2. `v3_ungated_serial_gpu0`     : Exact `funnel_plus_slack` (original V3, unmodified)
  3. `v3_b_exit_base_serial_gpu0` : Identical funnel term, identical `1.5 * faulty_drive`,
                                    identical `Bridge` & `point_proj`; ONLY transitions
                                    (w_goal, w_shape) from (5.0, 7.2) + terminal (24.0, 9.0)
                                    to baseline (4.0, 8.0) + terminal (20.0, 10.0) via
                                    w_b_exit = in_stage_B * sigmoid((x_corr.mean(-1) - 0.50) / 0.08).

Safety & Integrity Rules:
  - Strictly read-only on <WORKSPACE_ROOT> (`verify()` checked before and after each arm).
  - Never deletes or overwrites any existing directory (`exist_ok=False`, no `shutil.rmtree`).
  - Preserves all prior runs in `corridor_funnel_and_slack_smoke_v1/runs/`.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
import traceback
from unittest.mock import patch

import numpy as np

ROOT = Path(os.environ.get("CHS_WORKSPACE_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
if (ROOT / "third_party/VMAS").exists():
    sys.path.insert(0, str(ROOT / "third_party/VMAS"))

SCRATCH_HERE = Path(__file__).resolve().parent
SCRATCH_PREV = Path(os.environ.get("CHS_ARCHIVE_ROOT", str(Path(__file__).resolve().parent))) / "corridor_funnel_and_slack_smoke_v1"

ARM_CHOICES = (
    "point_proj_serial_gpu0",
    "v3_ungated_serial_gpu0",
    "v3_b_exit_base_serial_gpu0",
)


def make_raw_cost(arm_mode: str):
    import torch
    from research.mppi_execution_reference_v1.model import RolloutModel

    if arm_mode == "point_proj_serial_gpu0":
        return RolloutModel.raw_cost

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

        # Corridor-frame coordinates reconstructed from public wall_centers and wall_angles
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

        # Identical corridor gate, funnel term, and faulty-robot propulsion across both V3 arms
        w_in = torch.sigmoid((x_corr - (-1.45)) / 0.12) * torch.sigmoid((0.50 - x_corr) / 0.08) * in_stage_B

        rel = (p - center[:, None]) - self.slots
        err_long = ct[:, None] * rel[..., 0] + st[:, None] * rel[..., 1]
        err_lat = -st[:, None] * rel[..., 0] + ct[:, None] * rel[..., 1]

        funnel_res = torch.relu(y_corr.abs() - hc - 0.35 * torch.relu(-0.62 - x_corr))
        lat_term = (1.0 - w_in) * err_lat.square() + w_in * (y_corr.square() + 6.0 * funnel_res.square())
        shape = (err_long.square() + lat_term).mean(-1)

        is_faulty = (self.g.squeeze(-1) < 0.9).float()
        faulty_drive = (w_in * is_faulty * torch.relu(0.85 - x_corr).square()).mean(-1)

        if arm_mode == "v3_ungated_serial_gpu0":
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
        elif arm_mode == "v3_b_exit_base_serial_gpu0":
            # Single-factor change: restore baseline (4.0, 8.0) running and (20.0, 10.0) terminal
            # ONLY after Stage-B corridor exit (x_corr_mean > 0.50, using identical 0.50 / 0.08 exit gate)
            w_b_exit = in_stage_B.squeeze(-1) * torch.sigmoid((x_corr.mean(dim=-1) - 0.50) / 0.08)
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
                w_goal_term = 24.0 - 4.0 * w_b_exit
                w_shape_term = 9.0 + 1.0 * w_b_exit
                cost = cost + w_goal_term * goal + w_shape_term * shape
            return cost
        else:
            raise ValueError(f"Unknown arm_mode: {arm_mode}")

    return raw_cost


def run_single_arm(index: int, arm_mode: str, gpu: int):
    import torch
    from research.native_24scene_mechanism_ablation_v1.common import (
        HERE as NATIVE_HERE,
        UPSTREAM_ROLLOUTS_PLAIN992,
        jobs,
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
    ref_job = next(j for j in jobs() if j["index"] == index and j["mode"] == "point_proj")
    job = dict(
        index=index,
        mode=arm_mode,
        gpu=gpu,
        scene_seed=ref_job["scene_seed"],
        fault_seed=ref_job["fault_seed"],
        name=f"b{index}_{arm_mode}",
    )
    assert read(((ROOT / f"protocols/preflight_gpu{gpu}.json") if (ROOT / f"protocols/preflight_gpu{gpu}.json").exists() else (((ROOT / f"protocols/preflight_gpu{gpu}.json") if (ROOT / f"protocols/preflight_gpu{gpu}.json").exists() else (((ROOT / f"protocols/preflight_gpu{gpu}.json") if (ROOT / f"protocols/preflight_gpu{gpu}.json").exists() else (((ROOT / f"protocols/preflight_gpu{gpu}.json") if (ROOT / f"protocols/preflight_gpu{gpu}.json").exists() else (NATIVE_HERE / f"preflight_gpu{gpu}.json")))))))))["passed"]

    output = SCRATCH_HERE / "runs" / job["name"]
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
    specs, traces = [], []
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
            print(
                dict(job=job["name"], frame=t + 1, mode=arm_mode, elapsed_seconds=perf_counter() - started),
                flush=True,
            )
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
            physical_work=work,
            root_frames_recorded=len(traces),
            filter_calls=0,
        )
        write(output / "result.json", result)
        if traces:
            np.savez_compressed(output / "root_trace.npz", **{k: np.stack([r[k] for r in traces]) for k in traces[0]})
        print({k: v for k, v in result.items() if k not in ("failure", "actual_specifications")}, flush=True)


def evaluate_run_detailed(run_root: Path):
    from research.paired_margin_future_check_v1.metrics import task_metrics
    from research.physical_clearance_audit_v1.geometry import gaps
    from research.native_24scene_mechanism_ablation_v1.common import load, read

    res = read(run_root / "result.json")
    assert res["complete"]
    native_dir = run_root / "source_reproduced/runs/neither"
    strong_dir = native_dir / "native_run/strongest_arm"
    tp = load(next(strong_dir.glob("task_preserving*.npz")))
    walls = load(strong_dir / "actual_walls.npz")
    sub = load(strong_dir / "native_substeps.npz")
    jct = load(strong_dir / "joint_command_trace.npz")
    cb = load(native_dir / "capture_bridge_trace.npz")
    cap_events = read(native_dir / "capture_events.json")
    timing_info = read(native_dir / "timing.json") if (native_dir / "timing.json").exists() else {}

    metric, active = task_metrics(tp, sub)
    gs = gaps(sub["positions"], walls["centers"][:, :, None], walls["angles"][:, :, None])
    ge = gaps(tp["positions"][:, 1:], walls["centers"], walls["angles"])
    overlap = (gs < 0).any((2, 3)) | (ge < 0).any(2)
    metric.update(
        overlap_frames=(overlap & active).sum(1).tolist(),
        min_literal_gap_m=[float(min(gs[e, active[e]].min(), ge[e, active[e]].min())) for e in range(6)],
    )

    abc = metric["first_A_B_C"]
    A_frames = [int(x[0]) for x in abc]
    B_frames = [int(x[1]) for x in abc]
    C_frames = [int(x[2]) for x in abc]
    B_att_frames = []
    entrance_occ_frames = []
    entrance_occ_rframes = []

    pos = tp["positions"][:, :600]
    cdir = tp["corridor_direction_trace"]
    cnorm = np.stack([-cdir[..., 1], cdir[..., 0]], axis=-1)
    ccen = tp["corridor_center_trace"]
    rel = pos - ccen[:, :, None, :]
    long_pos = (rel * cdir[:, :, None, :]).sum(-1)
    lat_pos = (rel * cnorm[:, :, None, :]).sum(-1)
    hc = tp["corridor_width"] / 2.0 - 0.078

    qp_diff = np.linalg.norm(jct["after"] - jct["before"], axis=(-1, -2)) > 1e-5

    for ep in range(6):
        tA, tB = A_frames[ep] - 1, B_frames[ep] - 1
        att = np.where(cb["attempted"][:, ep])[0]
        B_att_frames.append(int(att[0]) + 1 if len(att) else B_frames[ep])

        occ_mask = (
            (long_pos[ep, tA:tB] > -0.85)
            & (long_pos[ep, tA:tB] < -0.58)
            & (np.abs(lat_pos[ep, tA:tB]) > hc[ep, tA:tB, None] + 0.05)
        )
        entrance_occ_frames.append(int(occ_mask.any(-1).sum()))
        entrance_occ_rframes.append(int(occ_mask.sum()))

    # Per-episode Bridge H12/H20 query audit
    bridge_per_ep = [None] * 6
    ev_list = cap_events["events"] if isinstance(cap_events, dict) and "events" in cap_events else cap_events
    for ev in ev_list:
        if isinstance(ev, dict) and ev.get("kind") == "entry":
            ep = int(ev["episode"])
            root_t = int(ev["root"])
            queries_summary = []
            for q in ev["queries"]:
                queries_summary.append(
                    dict(
                        horizon=int(q["horizon"]),
                        accepted=bool(q["accepted"]),
                        reason=q.get("reason"),
                        nominal_lower_bound=float(q.get("nominal_lower_bound", -1.0)),
                        endpoint_solver_status=q.get("endpoint_solver_status"),
                        elapsed_seconds=float(q.get("elapsed_seconds", 0.0)),
                        elapsed_with_terminal_prediction_seconds=float(
                            q.get("elapsed_with_terminal_prediction_seconds", 0.0)
                        ),
                    )
                )
            bridge_per_ep[ep] = dict(
                entry_root_frame=root_t,
                public_center_distance=float(ev["public_center_distance"]),
                entry_exact_error=float(tp["exact_error"][ep, root_t]),
                entry_xc_mean=float(long_pos[ep, root_t].mean()),
                entry_xc_robots=[float(x) for x in long_pos[ep, root_t]],
                accepted=bool(ev["accepted"]),
                accepted_horizon=ev.get("horizon"),
                h20_triggered=any(int(q["horizon"]) == 20 for q in ev["queries"]),
                queries=queries_summary,
                total_query_seconds=float(
                    sum(q.get("elapsed_with_terminal_prediction_seconds", 0.0) for q in ev["queries"])
                ),
            )

    all600_contact = int(((sub["contact"] > 0).any(-1) | (tp["contact"] > 0)).sum())
    all600_overlap_sub = int((gs < 0).any((2, 3)).sum())
    all600_overlap_end = int((ge < 0).any(2).sum())
    act_overlap_sub = int(((gs < 0).any((2, 3)) & active).sum())
    act_overlap_end = int(((ge < 0).any(2) & active).sum())

    ferr_A = [float(tp["exact_error"][ep, A_frames[ep] - 1]) for ep in range(6)]
    ferr_B_att = [float(tp["exact_error"][ep, B_att_frames[ep] - 1]) for ep in range(6)]
    ferr_B = [float(tp["exact_error"][ep, B_frames[ep] - 1]) for ep in range(6)]
    ferr_C = [float(tp["exact_error"][ep, C_frames[ep] - 1]) for ep in range(6)]
    cdist_A = [float(tp["distance"][ep, A_frames[ep] - 1]) for ep in range(6)]
    cdist_C = [float(tp["distance"][ep, C_frames[ep] - 1]) for ep in range(6)]

    return dict(
        completed=int(sum(metric["completed"])),
        A_frames=A_frames,
        B_att_frames=B_att_frames,
        B_frames=B_frames,
        C_frames=C_frames,
        mean_A=float(np.mean(A_frames)),
        mean_B_att=float(np.mean(B_att_frames)),
        mean_B=float(np.mean(B_frames)),
        mean_C=float(np.mean(C_frames)),
        median_C=float(np.median(C_frames)),
        entrance_occ_frames=entrance_occ_frames,
        entrance_occ_rframes=entrance_occ_rframes,
        total_entrance_occ_frames=int(sum(entrance_occ_frames)),
        total_entrance_occ_rframes=int(sum(entrance_occ_rframes)),
        contact_scenes=int(sum(x > 0 for x in metric["force_contact_frames"])),
        contact_frames=int(sum(metric["force_contact_frames"])),
        all600_contact_frames=all600_contact,
        contact_frames_per_ep=[int(x) for x in metric["force_contact_frames"]],
        overlap_scenes=int(sum(x > 0 for x in metric["overlap_frames"])),
        overlap_frames=int(sum(metric["overlap_frames"])),
        act_overlap_sub_frames=act_overlap_sub,
        act_overlap_end_frames=act_overlap_end,
        all600_overlap_sub_frames=all600_overlap_sub,
        all600_overlap_end_frames=all600_overlap_end,
        overlap_frames_per_ep=[int(x) for x in metric["overlap_frames"]],
        min_literal_gap_m=float(min(metric["min_literal_gap_m"])),
        min_literal_gap_per_ep=metric["min_literal_gap_m"],
        ferr_A_per_ep=ferr_A,
        ferr_B_att_per_ep=ferr_B_att,
        ferr_B_per_ep=ferr_B,
        ferr_C_per_ep=ferr_C,
        cdist_A_per_ep=cdist_A,
        cdist_C_per_ep=cdist_C,
        mean_ferr_A=float(np.mean(ferr_A)),
        mean_ferr_B_att=float(np.mean(ferr_B_att)),
        mean_ferr_B=float(np.mean(ferr_B)),
        mean_ferr_C=float(np.mean(ferr_C)),
        mean_cdist_A=float(np.mean(cdist_A)),
        mean_cdist_C=float(np.mean(cdist_C)),
        active_qp_mod_frames=int((qp_diff & active).sum()),
        all600_qp_mod_frames=int(qp_diff.sum()),
        bridge_active_world_roots=int(cb["active"].sum()),
        bridge_active_per_ep=cb["active"].sum(0).astype(int).tolist(),
        bridge_exhausted_per_ep=cb["exhausted"].sum(0).astype(int).tolist(),
        bridge_h20_count=int(sum(1 for b in bridge_per_ep if b and b["h20_triggered"])),
        bridge_per_ep=bridge_per_ep,
        bridge_wall_seconds=float(cb["elapsed_seconds"][:, 0].sum()),
        timing_breakdown=timing_info,
        engine=res["engine"],
        physical_work=res["physical_work"],
        GPU=res["GPU"],
        GPU_properties=res["GPU_properties"],
        elapsed_seconds=float(res["elapsed_seconds"]),
        non_bridge_elapsed_seconds=float(res["elapsed_seconds"] - float(cb["elapsed_seconds"][:, 0].sum())),
    )


def check_archive_equivalence(run_a: Path, run_b: Path):
    from research.native_24scene_mechanism_ablation_v1.common import load

    tp_a = load(next((run_a / "source_reproduced/runs/neither/native_run/strongest_arm").glob("task_preserving*.npz")))
    tp_b = load(next((run_b / "source_reproduced/runs/neither/native_run/strongest_arm").glob("task_preserving*.npz")))
    keys = ["positions", "action", "stage", "contact", "distance", "exact_error"]
    exact = {k: bool(np.array_equal(tp_a[k], tp_b[k])) for k in keys}
    max_abs_pos = float(np.max(np.abs(tp_a["positions"] - tp_b["positions"])))
    max_abs_act = float(np.max(np.abs(tp_a["action"] - tp_b["action"])))
    return dict(exact_arrays=exact, max_abs_pos_diff=max_abs_pos, max_abs_action_diff=max_abs_act)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--mode", choices=ARM_CHOICES)
    parser.add_argument("--gpu", type=int, default=0, choices=(0, 1))
    args = parser.parse_args()

    if args.worker:
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = "1"
        setter = type(os.environ).__setitem__

        def enforce(environ, key, value):
            return setter(environ, key, str(args.gpu) if key == "CUDA_VISIBLE_DEVICES" else value)

        with patch.object(type(os.environ), "__setitem__", enforce):
            os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
            run_single_arm(args.index, args.mode, args.gpu)
        return

    from research.native_24scene_mechanism_ablation_v1.common import verify

    from release_runtime import is_standalone_release, standalone_runtime_context, verify_release_manifest
    if is_standalone_release(ROOT):
        verify_release_manifest(ROOT)
    else:
        from release_runtime import is_standalone_release, verify_release_manifest
        if is_standalone_release(ROOT):
            verify_release_manifest(ROOT)
        else:
            verify()
    gpu = 0
    py = str(ROOT / ".venv/Scripts/python.exe")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT};{ROOT / 'src'};{ROOT / 'third_party/VMAS'}"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)

    if not args.eval_only:
        for mode in ARM_CHOICES:
            log_path = SCRATCH_HERE / f"run_b0_{mode}.log"
            if log_path.exists():
                raise FileExistsError(f"Refusing to overwrite existing log: {log_path}")
            print(f"[SERIAL GPU {gpu}] Starting {mode} ...", flush=True)
            t0 = perf_counter()
            with open(log_path, "w", encoding="utf-8") as f_log:
                rc = subprocess.call(
                    [py, str(__file__), "--worker", "--index", "0", "--mode", mode, "--gpu", str(gpu)],
                    stdout=f_log,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            dt = perf_counter() - t0
            print(f"[SERIAL GPU {gpu}] Finished {mode} with rc={rc} in {dt:.2f}s", flush=True)
            if rc != 0:
                print(log_path.read_text(encoding="utf-8")[-3000:], flush=True)
                raise RuntimeError(f"{mode} failed with code {rc}")

    from release_runtime import is_standalone_release, standalone_runtime_context, verify_release_manifest
    if is_standalone_release(ROOT):
        verify_release_manifest(ROOT)
    else:
        from release_runtime import is_standalone_release, verify_release_manifest
        if is_standalone_release(ROOT):
            verify_release_manifest(ROOT)
        else:
            verify()
    runs_dir = SCRATCH_HERE / "runs"
    summary = {
        mode: evaluate_run_detailed(runs_dir / f"b0_{mode}")
        for mode in ARM_CHOICES
    }

    # Check reproducibility against frozen baseline and previous V3 run
    frozen_pp = ROOT / "research/native_24scene_mechanism_ablation_v1/runs/b0_point_proj"
    prev_v3 = SCRATCH_PREV / "runs/b0_funnel_plus_slack"
    summary["reproducibility_checks"] = dict(
        point_proj_serial_vs_frozen_b0_point_proj=check_archive_equivalence(
            runs_dir / "b0_point_proj_serial_gpu0", frozen_pp
        ),
        v3_ungated_serial_gpu0_vs_prev_v3_gpu1=check_archive_equivalence(
            runs_dir / "b0_v3_ungated_serial_gpu0", prev_v3
        ),
        stage_A_equivalence_v3_b_exit_base_vs_v3_ungated=dict(
            identical_A_frames=(
                summary["v3_b_exit_base_serial_gpu0"]["A_frames"]
                == summary["v3_ungated_serial_gpu0"]["A_frames"]
            ),
            identical_ferr_A=(
                summary["v3_b_exit_base_serial_gpu0"]["ferr_A_per_ep"]
                == summary["v3_ungated_serial_gpu0"]["ferr_A_per_ep"]
            ),
        ),
    )

    # Paired comparisons
    for cand in ("v3_ungated_serial_gpu0", "v3_b_exit_base_serial_gpu0"):
        for ref_name in ("point_proj_serial_gpu0", "v3_ungated_serial_gpu0"):
            if cand == ref_name:
                continue
            diff_C = np.array(summary[cand]["C_frames"]) - np.array(summary[ref_name]["C_frames"])
            diff_B = np.array(summary[cand]["B_frames"]) - np.array(summary[ref_name]["B_frames"])
            diff_B_att = np.array(summary[cand]["B_att_frames"]) - np.array(summary[ref_name]["B_att_frames"])
            diff_A = np.array(summary[cand]["A_frames"]) - np.array(summary[ref_name]["A_frames"])
            summary[cand][f"paired_diff_vs_{ref_name}"] = dict(
                A_diff_per_ep=diff_A.tolist(),
                B_att_diff_per_ep=diff_B_att.tolist(),
                B_diff_per_ep=diff_B.tolist(),
                C_diff_per_ep=diff_C.tolist(),
                mean_A_diff=float(diff_A.mean()),
                mean_B_att_diff=float(diff_B_att.mean()),
                mean_B_diff=float(diff_B.mean()),
                mean_C_diff=float(diff_C.mean()),
                paired_median_C_diff=float(np.median(diff_C)),
                faster_count=int((diff_C < 0).sum()),
                same_count=int((diff_C == 0).sum()),
                slower_count=int((diff_C > 0).sum()),
                elapsed_seconds_diff=float(
                    summary[cand]["elapsed_seconds"] - summary[ref_name]["elapsed_seconds"]
                ),
                bridge_wall_seconds_diff=float(
                    summary[cand]["bridge_wall_seconds"] - summary[ref_name]["bridge_wall_seconds"]
                ),
            )

    out_json = SCRATCH_HERE / "b0_serial_control_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
