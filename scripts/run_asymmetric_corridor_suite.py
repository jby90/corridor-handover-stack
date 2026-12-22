"""
Precommitted Runner, Input-Lock Verifier, and Evaluator for:
`asymmetric_offset_corridor_v1` — 24-Scene Asymmetric Offset Narrow Corridor Generalization Suite (`a0-a3`).

Strictly read-only over all 58 locked workspace files in `<WORKSPACE_ROOT>` and all
previously sealed `scratch/` run directories. All controller parameters, Layer-1 cost
schedules (`make_raw_cost`), Layer-2 `Bridge + Tracker` handover rules, and Layer-3
`point_proj` safety filter settings remain 100% frozen.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import copy
from dataclasses import replace
import hashlib
import json
import math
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
from release_runtime import is_standalone_release, standalone_runtime_context, verify_release_manifest

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CHS_WORKSPACE_ROOT", str(Path(__file__).resolve().parents[1])))
SCRATCH_ROOT = HERE.parent
HOLDOUT_DIR = (SCRATCH_ROOT / "unseen_seed_holdout_v1") if (SCRATCH_ROOT / "unseen_seed_holdout_v1").exists() else HERE
B0_DIR = (SCRATCH_ROOT / "b0_stage_b_exit_weight_control_v1") if (SCRATCH_ROOT / "b0_stage_b_exit_weight_control_v1").exists() else HERE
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

import common_eval  # noqa: E402
from run_serial_control import make_raw_cost  # noqa: E402

OUT_DIR = Path(os.environ.get("CHS_ASYM_OUT_DIR", str(ROOT / "outputs/asymmetric_corridor")))
STANDALONE_LOCK_PATH = ROOT / "protocols/asymmetric_corridor_input_lock.json"
LOCK_PATH = STANDALONE_LOCK_PATH if STANDALONE_LOCK_PATH.exists() else (HERE / "input_lock.json")
MANIFEST_PATH = OUT_DIR / "driver_manifest.json"
SUMMARY_PATH = OUT_DIR / "asymmetric_corridor_summary.json"
PD_PROTO_REL = "protocols/pd_tuned_controller_protocol.json" if (ROOT / "protocols/pd_tuned_controller_protocol.json").exists() else "results/stronger_controls_test_v1/protocol.json"

ASYM_PARAMS = {
    "lateral_offset_abs_range_m": [0.30, 0.42],
    "longitudinal_offset_range_m": [-0.08, 0.08],
    "skew_angle_abs_range_deg": [6.0, 12.0],
}

ASYM_BATCHES = [
    {"batch": "a0", "scene_seed": 867531501, "fault_seed": 967531501, "offset_seed": 767531501},
    {"batch": "a1", "scene_seed": 867531502, "fault_seed": 967531502, "offset_seed": 767531502},
    {"batch": "a2", "scene_seed": 867531503, "fault_seed": 967531503, "offset_seed": 767531503},
    {"batch": "a3", "scene_seed": 867531504, "fault_seed": 967531504, "offset_seed": 767531504},
]

CORE_ARMS = (
    "point_proj_serial_gpu0",
    "v3_ungated_serial_gpu0",
    "v3_b_exit_base_serial_gpu0",
)

CLASSICAL_ARMS = (
    "pd_cbf_only",
    "pd_point_proj",
)

ALL_ARMS = CLASSICAL_ARMS + CORE_ARMS


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_schedule() -> list[dict]:
    """Phase 1: Counterbalanced core 3-layer arms; Phase 2: Classical PD references."""
    phase1_orders = [
        ["point_proj_serial_gpu0", "v3_ungated_serial_gpu0", "v3_b_exit_base_serial_gpu0"],
        ["v3_ungated_serial_gpu0", "v3_b_exit_base_serial_gpu0", "point_proj_serial_gpu0"],
        ["v3_b_exit_base_serial_gpu0", "point_proj_serial_gpu0", "v3_ungated_serial_gpu0"],
        ["point_proj_serial_gpu0", "v3_b_exit_base_serial_gpu0", "v3_ungated_serial_gpu0"],
    ]
    phase2_orders = [
        ["pd_cbf_only", "pd_point_proj"],
        ["pd_point_proj", "pd_cbf_only"],
        ["pd_cbf_only", "pd_point_proj"],
        ["pd_point_proj", "pd_cbf_only"],
    ]
    jobs: list[dict] = []
    idx = 0
    for phase_name, orders in (("phase1_core_counterbalanced", phase1_orders), ("phase2_classical_ref", phase2_orders)):
        for b_info, arm_list in zip(ASYM_BATCHES, orders):
            for arm in arm_list:
                jobs.append(
                    {
                        "index": idx,
                        "phase": phase_name,
                        "batch": b_info["batch"],
                        "scene_seed": b_info["scene_seed"],
                        "fault_seed": b_info["fault_seed"],
                        "offset_seed": b_info["offset_seed"],
                        "arm_mode": arm,
                        "gpu": 0,
                        "run_name": f"{b_info['batch']}_{arm}",
                    }
                )
                idx += 1
    assert len(jobs) == 20
    return jobs


def locked_aux_paths() -> dict[str, Path]:
    return {
        "protocol_md": HERE / "PROTOCOL.md",
        "run_asymmetric_suite_py": Path(__file__).resolve(),
        "b0_run_serial_control_py": B0_DIR / "run_serial_control.py",
        "holdout_common_eval_py": HOLDOUT_DIR / "common_eval.py",
        "pd_protocol_json": ROOT / PD_PROTO_REL,
    }


def create_input_lock() -> None:
    from research.native_24scene_mechanism_ablation_v1.common import verify, hashes

    verify_release_manifest(ROOT) if is_standalone_release(ROOT) else verify()
    ws_hashes = hashes()
    aux_hashes = {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in locked_aux_paths().items()}
    payload = {
        "experiment": "asymmetric_offset_corridor_v1",
        "physical_gpu": 0,
        "episodes_per_batch": 6,
        "horizon": 600,
        "asymmetric_geometry_parameters": ASYM_PARAMS,
        "batches": ASYM_BATCHES,
        "core_arms": list(CORE_ARMS),
        "classical_arms": list(CLASSICAL_ARMS),
        "schedule": build_schedule(),
        "aux_file_locks": aux_hashes,
        "workspace_58_locks": ws_hashes,
    }
    LOCK_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"LOCKED {LOCK_PATH} (20 jobs, 5 aux locks, {len(ws_hashes)} workspace locks)")


def verify_all_locks() -> dict:
    if is_standalone_release(ROOT):
        verify_release_manifest(ROOT)
        lock = json.loads(LOCK_PATH.read_text(encoding='utf-8'))
        assert build_schedule() == lock['schedule'], 'Precommitted schedule drifted!'
        return lock
    from research.native_24scene_mechanism_ablation_v1.common import verify, hashes

    verify_release_manifest(ROOT) if is_standalone_release(ROOT) else verify()
    assert LOCK_PATH.exists(), f"Missing {LOCK_PATH}"
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    ws_now = hashes()
    assert ws_now == lock["workspace_58_locks"], "Workspace 58-file SHA-256 mismatch!"
    for k, rec in lock["aux_file_locks"].items():
        actual = sha256_file(Path(rec["path"]))
        assert actual == rec["sha256"], f"Aux lock mismatch for {k}: {actual} != {rec['sha256']}"
    return lock


def make_asymmetric_reset_wrapper(orig_reset, offset_seed: int):
    """
    Wraps `AffineBottleneckScenario.reset_world_at` so Waypoints A/B/C and initial team
    center remain on the mission axis `(c_mis, d_mis)`, while the physical narrow corridor
    receives a deterministic permanent off-axis lateral offset, longitudinal shift, and
    static skew angle drawn from an isolated CPU generator seeded by `offset_seed`.
    """
    import torch

    call_counter = [0]

    def wrapped_reset(self, env_index=None):
        orig_reset(self, env_index)
        indices = self._indices(env_index)
        selector = slice(None) if env_index is None else env_index
        batch = len(indices)
        device = self.world.device
        dtype = self.base_corridor_center.dtype

        # Isolated generator so global PyTorch RNG state is 100% untouched
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(offset_seed) + 1009 * call_counter[0])
        call_counter[0] += 1

        c_mis = self.base_corridor_center[indices].detach().cpu().clone()
        d_mis = self.base_corridor_direction[indices].detach().cpu().clone()
        n_mis = torch.stack((-d_mis[:, 1], d_mis[:, 0]), dim=-1)

        lat_low, lat_high = ASYM_PARAMS["lateral_offset_abs_range_m"]
        lon_low, lon_high = ASYM_PARAMS["longitudinal_offset_range_m"]
        ang_low, ang_high = ASYM_PARAMS["skew_angle_abs_range_deg"]

        lat_signs = torch.where(torch.randint(0, 2, (batch,), generator=gen).bool(), 1.0, -1.0)
        lat_mag = torch.empty(batch).uniform_(lat_low, lat_high, generator=gen)
        b_perp = (lat_signs * lat_mag).to(dtype=dtype)

        b_par = torch.empty(batch).uniform_(lon_low, lon_high, generator=gen).to(dtype=dtype)

        ang_signs = torch.where(torch.randint(0, 2, (batch,), generator=gen).bool(), 1.0, -1.0)
        ang_mag = torch.empty(batch).uniform_(math.radians(ang_low), math.radians(ang_high), generator=gen)
        beta_0 = (ang_signs * ang_mag).to(dtype=dtype)

        c_off = (c_mis + b_par[:, None] * d_mis + b_perp[:, None] * n_mis).to(device=device)
        cb, sb = torch.cos(beta_0), torch.sin(beta_0)
        d_off = torch.stack(
            (cb * d_mis[:, 0] - sb * d_mis[:, 1], sb * d_mis[:, 0] + cb * d_mis[:, 1]),
            dim=-1,
        ).to(device=device)

        # Store metadata for auditability without affecting controller inputs
        self.asym_mission_center = c_mis.to(device=device)
        self.asym_mission_direction = d_mis.to(device=device)
        self.asym_b_perp = b_perp.to(device=device)
        self.asym_b_par = b_par.to(device=device)
        self.asym_beta_0_rad = beta_0.to(device=device)

        # Align initial slot orientation around unchanged mission-axis start_center
        all_pos_before = torch.stack([a.state.pos for a in self.world.agents], dim=1)
        pos_sel = all_pos_before[indices]
        start_center = pos_sel.mean(dim=1, keepdim=True)
        rel_pos = pos_sel - start_center
        cb_d, sb_d = cb.to(device=device)[:, None], sb.to(device=device)[:, None]
        rot_rel = torch.stack(
            (cb_d * rel_pos[..., 0] - sb_d * rel_pos[..., 1], sb_d * rel_pos[..., 0] + cb_d * rel_pos[..., 1]),
            dim=-1,
        )
        new_pos = start_center + rot_rel
        for i, agent in enumerate(self.world.agents):
            agent.set_pos(new_pos[:, i], batch_index=env_index)

        # Update base and current corridor poses at t=0 and re-apply initial wall placement
        self.base_corridor_center[selector] = c_off
        self.base_corridor_direction[selector] = d_off
        self.corridor_center[selector] = c_off
        self.corridor_direction[selector] = d_off
        self._apply_dynamic_width(self.dynamic_start_width)

        # Refresh public reference slots and reset diagnostics consistently at t=0
        self._refresh_reference(indices)
        all_positions = torch.stack([a.state.pos for a in self.world.agents], dim=1)
        positions = all_positions[indices]
        center = positions.mean(dim=1)
        command = self._current_task_command()[indices]
        exact = self.exact_error(all_positions, self._current_task_command())[indices]
        distance = torch.linalg.vector_norm(self.waypoint_positions[indices, self.stage[indices]] - center, dim=-1)
        demand = self._geometry_column_weight(center, self.corridor_center[indices], self.corridor_direction[indices])
        self.previous_task_potential[indices] = (1.0 - demand) * exact
        self.exact_task_error[indices] = exact
        self.physical_task_formation_error[indices] = exact
        self.previous_center_distance[indices] = distance
        self.center_distance[indices] = distance
        footprint = self._actual_formation_footprint(positions, self.corridor_direction[indices])
        required = self._required_formation_width(
            center, command, self.corridor_center[indices], self.corridor_direction[indices], self.corridor_width_batch[indices]
        )
        self.actual_formation_footprint[indices] = footprint
        self.actual_feasibility_violation[indices] = torch.relu(footprint - required)
        violation, fraction = self._physical_wall_violation(
            positions, self.corridor_center[indices], self.corridor_direction[indices], self.corridor_width_batch[indices]
        )
        self.physical_wall_violation[indices] = violation
        self.physical_wall_violation_fraction[indices] = fraction
        self.minimum_agent_distance[indices] = self._minimum_distance(positions)

    return wrapped_reset


def smoke_dummy_geometry() -> None:
    """Verify geometry invariants on dummy throwaway seed 12345 (never touches a0-a3 seeds)."""
    import torch
    import vmas
    from tcfm_mappo.affine_bottleneck import AffineBottleneckScenario
    from research.physical_clearance_audit_v1.geometry import gaps
    from research.canonical_contact_reference_v1.walls import snapshot as wall_snapshot

    sc = AffineBottleneckScenario(reference_mode="continuous", challenge_kind="affine")
    with patch.object(
        AffineBottleneckScenario,
        "reset_world_at",
        make_asymmetric_reset_wrapper(AffineBottleneckScenario.reset_world_at, offset_seed=54321),
    ):
        env = vmas.make_env(
            scenario=sc,
            num_envs=6,
            device="cpu",
            continuous_actions=True,
            seed=12345,
            geometry_split="id",
            formation_mode="cc_mdfp",
            safety_filter_mode="cbf",
        )
        env.reset()
        world = env.world

        pos0 = torch.stack([a.state.pos for a in world.agents], dim=1).numpy()
        w_centers0, w_angles0 = wall_snapshot(sc)
        g0 = gaps(pos0, w_centers0, w_angles0)
        assert g0.min() > 0.02, f"Initial overlap or tight gap on dummy seed: {g0.min()}"

        # Step 600 zero-action frames to check `tx_corr` separation across all 3 stages
        tx_stage0, tx_stage1, tx_stage2 = [], [], []
        zero_acts = [torch.zeros(6, 6) for _ in range(5)]
        for _ in range(600):
            env.step(zero_acts)
            c_corr = sc.corridor_center.numpy()
            d_corr = sc.corridor_direction.numpy()
            wp = sc.waypoint_positions.numpy()
            tx0 = ((wp[:, 0] - c_corr) * d_corr).sum(-1)
            tx1 = ((wp[:, 1] - c_corr) * d_corr).sum(-1)
            tx2 = ((wp[:, 2] - c_corr) * d_corr).sum(-1)
            tx_stage0.append(float(tx0.max()))
            tx_stage1.append((float(tx1.min()), float(tx1.max())))
            tx_stage2.append(float(tx2.min()))

    assert max(tx_stage0) < -0.5, max(tx_stage0)
    assert min(x[0] for x in tx_stage1) > 0.4 and max(x[1] for x in tx_stage1) < 1.55, (
        min(x[0] for x in tx_stage1),
        max(x[1] for x in tx_stage1),
    )
    assert min(tx_stage2) > 1.70, min(tx_stage2)
    print(
        "DUMMY_GEOMETRY_SMOKE_OK",
        dict(
            min_initial_gap_m=round(float(g0.min()), 4),
            tx_stageA_max=round(max(tx_stage0), 4),
            tx_stageB_range=[round(min(x[0] for x in tx_stage1), 4), round(max(x[1] for x in tx_stage1), 4)],
            tx_stageC_min=round(min(tx_stage2), 4),
        ),
    )


def passthrough_no_point_proj(
    positions, velocities, history, command, gains, delays, masses, drags, walls, radius, wall_padding, max_speeds, *, dt, substeps, config
):
    first = np.clip(np.asarray(command, dtype=float), -1.0, 1.0)
    diag = dict(
        triggered=False,
        accepted=True,
        reason="cbf_only_passthrough",
        solver=[],
        candidate_min_margin_m=0.0,
        max_command_change=0.0,
    )
    return first, diag


def run_worker_job(batch: str, scene_seed: int, fault_seed: int, offset_seed: int, arm_mode: str, gpu: int, run_name: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    import torch
    from vmas.simulator.core import World
    from tcfm_mappo.affine_bottleneck import AffineBottleneckScenario
    from scripts.evaluate_online_terminal import RECOVERY
    from scripts.run_task_preserving_benchmark import reference_pd_action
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
    from research.refinement_graph_reference_v1.graph_device import Engine
    from research.handoff_preview_reference_v1 import bridge as handoff_bridge
    from research.mission_external_reference_v1 import run_job as external

    verify_all_locks()
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1, f"Expected 1 visible GPU, got {torch.cuda.device_count()}"
    assert read(((ROOT / f"protocols/preflight_gpu{gpu}.json") if (ROOT / f"protocols/preflight_gpu{gpu}.json").exists() else (NATIVE_HERE / f"preflight_gpu{gpu}.json")))["passed"]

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
        scene_seed=int(scene_seed),
        fault_seed=int(fault_seed),
        episodes=6,
        horizon=600,
        DASR_enabled=False,
        prediction_horizon=12,
        physical_gpu=int(gpu),
    )
    job = dict(
        batch=batch,
        mode=arm_mode,
        gpu=int(gpu),
        scene_seed=int(scene_seed),
        fault_seed=int(fault_seed),
        offset_seed=int(offset_seed),
        name=run_name,
    )
    routed_jobs = copy.deepcopy(source_common.JOBS)
    routed_jobs["neither"] = specification

    is_classical = arm_mode in CLASSICAL_ARMS
    is_cbf_only = arm_mode == "pd_cbf_only"

    original_delegate = native.AuditedDelegate.__call__
    original_step, original_installed = World.step, external.installed
    orig_affine_reset = AffineBottleneckScenario.reset_world_at
    specs, traces = [], []
    asym_meta_holder = []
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
        asymmetric_geometry_parameters=ASYM_PARAMS,
        from_reset=True,
        original_theory=False,
        GPU=torch.cuda.get_device_name(0),
        logical_gpu=0,
    )

    def delegated(self_d, intended):
        assert len(public.CREATED) == 1
        owner = public.CREATED[0]
        assert self_d is owner.delegate
        t = owner.calls
        if t == 0 and hasattr(owner.scenario, "asym_b_perp"):
            sc = owner.scenario
            asym_meta_holder.append(
                dict(
                    mission_center=sc.asym_mission_center.detach().cpu().numpy().tolist(),
                    mission_direction=sc.asym_mission_direction.detach().cpu().numpy().tolist(),
                    b_perp_m=sc.asym_b_perp.detach().cpu().numpy().tolist(),
                    b_par_m=sc.asym_b_par.detach().cpu().numpy().tolist(),
                    beta_0_deg=(sc.asym_beta_0_rad.detach().cpu().numpy() * 180.0 / math.pi).tolist(),
                )
            )
        if owner.controller.optimizer is not None:
            u_before = owner.controller.optimizer.U.detach().clone()
            answer = original_delegate(self_d, intended)
            assert torch.equal(owner.controller.optimizer.U, u_before)
        else:
            answer = original_delegate(self_d, intended)
        if (t + 1) % 200 == 0:
            print(
                dict(job=run_name, frame=t + 1, mode=arm_mode, elapsed_seconds=round(perf_counter() - started, 2)),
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
            stack.enter_context(
                patch.object(
                    AffineBottleneckScenario,
                    "reset_world_at",
                    make_asymmetric_reset_wrapper(orig_affine_reset, offset_seed=int(offset_seed)),
                )
            )

            if is_cbf_only:
                stack.enter_context(patch.object(external, "project_with_restoration", passthrough_no_point_proj))
                orig_sig_init = native.AdmissionSignal.__init__

                def sig_disabled_init(self_s, *a, admission_enabled=False, **kw):
                    kw["enabled"] = False
                    orig_sig_init(self_s, *a, admission_enabled=False, **kw)

                stack.enter_context(patch.object(native.AdmissionSignal, "__init__", sig_disabled_init))

            if is_classical:
                orig_bridge_init = handoff_bridge.Bridge.__init__

                def bridge_disabled_init(self_b, environments, *, enabled=True, planner=handoff_bridge.query):
                    orig_bridge_init(self_b, environments, enabled=False, planner=planner)

                stack.enter_context(patch.object(handoff_bridge.Bridge, "__init__", bridge_disabled_init))

                shared_proto = read(ROOT / PD_PROTO_REL)
                gains_pd = shared_proto["frozen_selection"]["selected"]["gains"]
                recovery_cfg = replace(
                    RECOVERY,
                    position_gain=float(gains_pd[0]),
                    slot_gain=float(gains_pd[1]),
                    damping=float(gains_pd[2]),
                )

                class ClassicalPDPolicy:
                    def __init__(self_p, *_args):
                        self_p.calls = 0

                    def __call__(self_p, _policy, _observations, sc):
                        self_p.calls += 1
                        return reference_pd_action(sc, recovery_cfg)

                pilot_mod = external.parent.base.run_pilot.pilot
                orig_pilot_eval = pilot_mod.evaluate

                def pure_policy_evaluate(_mode, policy, task_config, rec_cfg, seed, episodes, horizon, out_dir):
                    return orig_pilot_eval("policy", policy, task_config, rec_cfg, seed, episodes, horizon, out_dir)

                stack.enter_context(patch.object(external.parent.base, "ActorOnlyPolicy", ClassicalPDPolicy))
                stack.enter_context(patch.object(pilot_mod, "evaluate", pure_policy_evaluate))

                class PassthroughPublicController:
                    def __init__(self_c, environments, *, signal, owner, validation, device="cuda:0"):
                        self_c.E = environments
                        self_c.signal = signal
                        self_c.owner = owner
                        self_c.validation = bool(validation)
                        self_c.device = torch.device(device)
                        self_c.model = RolloutModel(environments, 1, 1, 12, self_c.device)
                        self_c.optimizer = None
                        self_c.engine = Engine()
                        self_c.model_inputs_verified = 0
                        self_c.refinements = []
                        self_c.validation_rows = []
                        self_c.timing_rows = []

                    def command(self_c, context):
                        t0 = perf_counter()
                        updated = self_c.signal.transform(context)
                        with torch.no_grad():
                            self_c.model.prepare(updated)
                        for k in ("gains", "delays", "cache", "hold_probability", "sigma"):
                            actual = self_c.model.context[k].detach().cpu().numpy()
                            np.testing.assert_array_equal(actual, np.asarray(updated[k]).astype(actual.dtype))
                        self_c.model_inputs_verified += 1
                        e = self_c.E
                        self_c.refinements.append(
                            dict(
                                proposal_cost=np.zeros(e, np.float32),
                                initial_best_cost=np.zeros(e, np.float32),
                                selected_cost=np.zeros(e, np.float32),
                                initial_choice=np.zeros(e, np.int64),
                                accepted_steps=np.zeros(e, np.int64),
                                first_command_delta=np.zeros(e, np.float32),
                            )
                        )
                        self_c.validation_rows.append(
                            dict(
                                root=np.full(e, len(self_c.validation_rows)),
                                evaluated=np.zeros(e, bool),
                                choice=np.zeros(e, np.int64),
                                validation_means=np.zeros((e, 4), np.float64),
                                pre_validation_plan=np.zeros((e, 12, 5, 2), np.float32),
                                final_plan=np.zeros((e, 12, 5, 2), np.float32),
                            )
                        )
                        nom = np.asarray(context["nominal"], dtype=np.float32).copy()
                        ans = self_c.owner.bridge.modify(
                            nom,
                            self_c.signal.latest,
                            frame=self_c.owner.calls,
                            **self_c.owner.public_task(),
                        )
                        dt = perf_counter() - t0
                        self_c.timing_rows.append(
                            dict(controller_seconds=dt, original_planning_seconds=dt, post_planning_seconds=0.0)
                        )
                        return ans, 0.0

                stack.enter_context(patch.object(public, "Controller", PassthroughPublicController))
            else:
                # 100% frozen Layer-1 cost function imported directly from b0/run_serial_control.py
                custom_raw_cost = make_raw_cost(arm_mode)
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
        if not is_classical:
            assert eng["forward_only_calls"] == 7800 and eng["gradient_calls"] == 4800

        result.update(
            complete=True,
            actual_specification=specs[0],
            asymmetric_scene_draws=asym_meta_holder[0] if asym_meta_holder else None,
            engine=eng,
            upstream_rollouts_per_world_root=0 if is_classical else UPSTREAM_ROLLOUTS_PLAIN992,
            validation_rollouts_per_world_root=0,
            from_step_zero=True,
            private_parameter_reads=0,
        )
        verify_all_locks()
    except BaseException:
        result.update(failure=traceback.format_exc(), actual_specifications=specs)
        raise
    finally:
        result.update(
            elapsed_seconds=perf_counter() - started,
            physical_work=work,
            root_frames_recorded=len(traces),
        )
        write(output / "result.json", result)
        if traces:
            np.savez_compressed(output / "root_trace.npz", **{k: np.stack([r[k] for r in traces]) for k in traces[0]})
        print(
            dict(
                job=run_name,
                complete=result["complete"],
                elapsed_seconds=round(result["elapsed_seconds"], 2),
            ),
            flush=True,
        )


def run_driver() -> None:
    lock = verify_all_locks()
    schedule = lock["schedule"]
    manifest = {"experiment": "asymmetric_offset_corridor_v1", "runs": []}
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    done_names = {r["run_name"] for r in manifest["runs"] if r.get("returncode") == 0}

    for item in schedule:
        rname = item["run_name"]
        run_dir = OUT_DIR / "runs" / rname
        if rname in done_names and (run_dir / "result.json").exists():
            res_old = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
            if res_old.get("complete"):
                print(f"[SKIP COMPLETED] {item['index']:02d}/20 {rname}", flush=True)
                continue

        verify_all_locks()
        cmd = [
            str(VENV_PY),
            str(Path(__file__).resolve()),
            "--worker",
            "--batch",
            item["batch"],
            "--scene-seed",
            str(item["scene_seed"]),
            "--fault-seed",
            str(item["fault_seed"]),
            "--offset-seed",
            str(item["offset_seed"]),
            "--arm-mode",
            item["arm_mode"],
            "--gpu",
            str(item["gpu"]),
            "--run-name",
            rname,
        ]
        print(f"[START {item['index'] + 1:02d}/20] {rname} ({item['phase']}) ...", flush=True)
        sub_env = os.environ.copy()
        py_parts = [str(ROOT), str(ROOT / "src"), str(ROOT / "third_party" / "VMAS")]
        if sub_env.get("PYTHONPATH"):
            py_parts.append(sub_env["PYTHONPATH"])
        sub_env["PYTHONPATH"] = os.pathsep.join(py_parts)
        sub_env["CUDA_VISIBLE_DEVICES"] = str(item["gpu"])
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            sub_env[k] = "1"
        t0 = perf_counter()
        proc = subprocess.run(cmd, cwd=str(ROOT), env=sub_env, capture_output=True, text=True)
        wall = perf_counter() - t0
        (OUT_DIR / "logs").mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "logs" / f"{rname}.stdout.log").write_text(proc.stdout, encoding="utf-8")
        (OUT_DIR / "logs" / f"{rname}.stderr.log").write_text(proc.stderr, encoding="utf-8")
        rec = dict(item, returncode=proc.returncode, outer_wall_seconds=round(wall, 3))
        manifest["runs"].append(rec)
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if proc.returncode != 0:
            print(proc.stdout[-1500:], flush=True)
            print(proc.stderr[-1500:], file=sys.stderr, flush=True)
            raise RuntimeError(f"Subprocess failed for {rname} with code {proc.returncode}")
        verify_all_locks()
        print(f"[DONE  {item['index'] + 1:02d}/20] {rname} in {wall:.2f}s", flush=True)

    summarize_all()


def audit_single_run(run_root: Path, arm_mode: str) -> dict:
    from research.paired_margin_future_check_v1.metrics import task_metrics
    from research.physical_clearance_audit_v1.geometry import gaps
    from research.native_24scene_mechanism_ablation_v1.common import load, read

    res = read(run_root / "result.json")
    assert res["complete"] and res["private_parameter_reads"] == 0
    native_dir = run_root / "source_reproduced/runs/neither"
    strong_dir = native_dir / "native_run/strongest_arm"
    tp = load(next(strong_dir.glob("task_preserving*.npz")))
    walls = load(strong_dir / "actual_walls.npz")
    sub = load(strong_dir / "native_substeps.npz")
    exec_npz = load(strong_dir / "execution.npz")
    jp_list = read(strong_dir / "joint_projection.json")
    cb = load(native_dir / "capture_bridge_trace.npz")
    cap_events = read(native_dir / "capture_events.json")
    timing_info = read(native_dir / "timing.json") if (native_dir / "timing.json").exists() else []

    # True episode completion directly from `tp['complete']` (not capped `first_A_B_C == 600`)
    done_mask = tp["complete"].any(axis=1)
    metric, active = task_metrics(tp, sub)
    gs = gaps(sub["positions"], walls["centers"][:, :, None], walls["angles"][:, :, None])
    ge = gaps(tp["positions"][:, 1:], walls["centers"], walls["angles"])
    overlap = (gs < 0).any((2, 3)) | (ge < 0).any(2)

    contact_ep_frames = [int(x) for x in metric["force_contact_frames"]]
    all600_contact_ep_frames = [int(x) for x in metric["all_horizon_force_frames"]]
    overlap_ep_frames = [int(x) for x in (overlap & active).sum(1).tolist()]
    all600_overlap_ep_frames = [int(x) for x in overlap.sum(1).tolist()]
    min_gap_mm = [float(min(gs[e, active[e]].min(), ge[e, active[e]].min()) * 1000.0) for e in range(6)]
    init_contacts = [int(x) for x in tp["initial_contacts"].tolist()]

    abc = metric["first_A_B_C"]
    stage_A = [int(abc[e][0]) if tp["reached"][e, :][tp["stage_before"][e, :] == 0].any() else None for e in range(6)]
    stage_B = [int(abc[e][1]) if tp["reached"][e, :][tp["stage_before"][e, :] == 1].any() else None for e in range(6)]
    stage_C_uncapped = [int(abc[e][2]) if bool(done_mask[e]) else None for e in range(6)]
    capped_C = [int(abc[e][2]) for e in range(6)]
    safe_completed = [
        bool(done_mask[e]) and contact_ep_frames[e] == 0 and overlap_ep_frames[e] == 0 and init_contacts[e] == 0
        for e in range(6)
    ]

    # Entrance occupancy in actual offset corridor frame during active Stage-B (`stage_before == 1`)
    pos_step = tp["positions"][:, 1:]
    c_w0 = walls["centers"][:, :, 0]
    c_w1 = walls["centers"][:, :, 1]
    c_corr = 0.5 * (c_w0 + c_w1)
    th = walls["angles"][:, :, 0]
    ct, st = np.cos(th), np.sin(th)
    dp = pos_step - c_corr[:, :, None, :]
    x_eval = ct[:, :, None] * dp[..., 0] + st[:, :, None] * dp[..., 1]
    y_eval = -st[:, :, None] * dp[..., 0] + ct[:, :, None] * dp[..., 1]
    w_actual = np.linalg.norm(c_w0 - c_w1, axis=-1) - 3.0
    h_eval = 0.5 * w_actual - 0.078
    in_b_act = active & (tp["stage_before"] == 1)
    in_ent_box = (x_eval > -0.85) & (x_eval < -0.58) & (np.abs(y_eval) > (h_eval[:, :, None] + 0.05))
    ent_frames_ep = [int((in_b_act[e] & in_ent_box[e].any(-1)).sum()) for e in range(6)]

    # Layer-2 Bridge handover audit
    entry_events = {int(ev["episode"]): ev for ev in cap_events if ev.get("kind") == "entry"}
    exit_events = [ev for ev in cap_events if ev.get("kind") == "exit"]
    bridge_ep = []
    h12_accept = 0
    h12_reject_reasons: Counter = Counter()
    h20_trig = 0
    h20_accept = 0
    h20_both_failed = 0
    h12_q_sec = 0.0
    h20_q_sec = 0.0
    ferrs = []
    for e in range(6):
        ev = entry_events.get(e)
        if ev is None:
            bridge_ep.append(None)
            continue
        rframe = int(ev["root"])
        ferr = float(common_eval.compute_bridge_query_ferr(tp, e, rframe))
        ferrs.append(ferr)
        qs = ev.get("queries", [])
        q12 = next((q for q in qs if q["horizon"] == 12), None)
        q20 = next((q for q in qs if q["horizon"] == 20), None)
        if q12 is not None:
            h12_q_sec += float(q12.get("elapsed_with_terminal_prediction_seconds", 0.0))
            if q12.get("accepted"):
                h12_accept += 1
            else:
                h12_reject_reasons[str(q12.get("reason"))] += 1
        if q20 is not None:
            h20_trig += 1
            h20_q_sec += float(q20.get("elapsed_with_terminal_prediction_seconds", 0.0))
            if q20.get("accepted"):
                h20_accept += 1
            else:
                h20_both_failed += 1
        ex_list = [x for x in exit_events if int(x["episode"]) == e]
        bridge_ep.append(
            dict(
                attempted=True,
                entry_root_frame=rframe,
                query_ferr=ferr,
                accepted=bool(ev.get("accepted")),
                accepted_horizon=ev.get("horizon"),
                h12_reason=q12.get("reason") if q12 else None,
                h12_lower_bound=q12.get("nominal_lower_bound") if q12 else None,
                h12_seconds=float(q12.get("elapsed_with_terminal_prediction_seconds", 0.0)) if q12 else 0.0,
                h20_triggered=q20 is not None,
                h20_reason=q20.get("reason") if q20 else None,
                h20_seconds=float(q20.get("elapsed_with_terminal_prediction_seconds", 0.0)) if q20 else 0.0,
                exit_reasons=[x.get("reason") for x in ex_list],
            )
        )

    # Layer-3 complete solver accounting (hard OSQP + soft HiGHS LP & OSQP)
    hard_osqp_calls = 0
    hard_osqp_iters = 0
    soft_lp_calls = 0
    soft_osqp_calls = 0
    soft_osqp_iters = 0
    qp_sec = 0.0
    for rec in jp_list:
        qp_sec += float(rec.get("elapsed_seconds", 0.0))
        for s in rec.get("solver", []):
            hard_osqp_calls += 1
            hard_osqp_iters += int(s.get("iterations", 0))
        rest = rec.get("restoration")
        if rest and rest.get("attempted"):
            for it in rest.get("iterations", []):
                if it.get("LP_status") is not None:
                    soft_lp_calls += 1
                if it.get("QP_iterations") is not None:
                    soft_osqp_calls += 1
                    soft_osqp_iters += int(it.get("QP_iterations", 0))

    bridge_wall_sec = float(cb["elapsed_seconds"][:, 0].sum()) if "elapsed_seconds" in cb else 0.0
    ctrl_total_sec = sum(float(r.get("controller_seconds", 0.0)) for r in timing_info)
    upstream_sec = max(0.0, ctrl_total_sec - bridge_wall_sec)
    world_step_sec = float(res["physical_work"]["step_seconds"])
    elapsed_sec = float(res["elapsed_seconds"])
    glue_sec = elapsed_sec - (upstream_sec + bridge_wall_sec + qp_sec + world_step_sec)

    # Geometry & fault hashes for pairing check across arms
    geom_hash = hashlib.sha256(
        b"".join(
            [
                tp["positions"][:, 0].tobytes(),
                tp["waypoint_positions"].tobytes(),
                tp["task_commands"].tobytes(),
                walls["centers"].tobytes(),
                walls["angles"].tobytes(),
            ]
        )
    ).hexdigest()
    fault_hash = hashlib.sha256(
        b"".join(
            [
                exec_npz["gains"].tobytes(),
                exec_npz["delays"].tobytes(),
                exec_npz["held"].tobytes(),
                exec_npz["noise"].tobytes(),
            ]
        )
    ).hexdigest()

    return dict(
        arm_mode=arm_mode,
        geometry_sha256=geom_hash,
        fault_sha256=fault_hash,
        asymmetric_scene_draws=res.get("asymmetric_scene_draws"),
        completed_count=int(done_mask.sum()),
        safe_completed_count=int(sum(safe_completed)),
        completed_per_ep=[bool(x) for x in done_mask.tolist()],
        safe_completed_per_ep=safe_completed,
        stage_A_steps=stage_A,
        stage_B_steps=stage_B,
        stage_C_uncapped=stage_C_uncapped,
        capped_C_steps=capped_C,
        init_contacts_per_ep=init_contacts,
        contact_frames_per_ep=contact_ep_frames,
        all600_contact_frames_per_ep=all600_contact_ep_frames,
        overlap_frames_per_ep=overlap_ep_frames,
        all600_overlap_frames_per_ep=all600_overlap_ep_frames,
        min_literal_gap_mm_per_ep=min_gap_mm,
        ent_frames_per_ep=ent_frames_ep,
        bridge_attempted_count=sum(1 for x in bridge_ep if x is not None),
        bridge_h12_accepted_count=h12_accept,
        bridge_h12_reject_reasons=dict(h12_reject_reasons),
        bridge_h20_triggered_count=h20_trig,
        bridge_h20_accepted_count=h20_accept,
        bridge_both_failed_count=h20_both_failed,
        bridge_plan_exhausted_count=int(cb["exhausted"].sum()) if "exhausted" in cb else 0,
        bridge_query_ferrs=ferrs,
        bridge_per_ep=bridge_ep,
        hard_osqp_calls=hard_osqp_calls,
        hard_osqp_iters=hard_osqp_iters,
        soft_lp_calls=soft_lp_calls,
        soft_osqp_calls=soft_osqp_calls,
        soft_osqp_iters=soft_osqp_iters,
        total_osqp_calls=hard_osqp_calls + soft_osqp_calls,
        total_osqp_iters=hard_osqp_iters + soft_osqp_iters,
        upstream_planning_seconds=upstream_sec,
        bridge_wall_seconds=bridge_wall_sec,
        bridge_h12_query_seconds=h12_q_sec,
        bridge_h20_query_seconds=h20_q_sec,
        qp_wall_seconds=qp_sec,
        world_step_seconds=world_step_sec,
        residual_glue_seconds=glue_sec,
        elapsed_seconds=elapsed_sec,
    )


def paired_summary(cand_c: list[int], ref_c: list[int]) -> dict:
    diffs = [int(a - b) for a, b in zip(cand_c, ref_c)]
    fewer = sum(1 for d in diffs if d < 0)
    tie = sum(1 for d in diffs if d == 0)
    more = sum(1 for d in diffs if d > 0)
    min_idx = int(np.argmin(diffs))
    loo = [d for i, d in enumerate(diffs) if i != min_idx]
    return dict(
        diffs=diffs,
        net_steps=int(sum(diffs)),
        mean_diff=round(float(np.mean(diffs)), 4),
        median_diff=round(float(np.median(diffs)), 4),
        fewer_tie_more=[fewer, tie, more],
        largest_gain_scene_idx=min_idx,
        largest_gain_steps=int(diffs[min_idx]),
        loo_23_mean=round(float(np.mean(loo)), 4),
        loo_23_median=round(float(np.median(loo)), 4),
    )


def summarize_all() -> None:
    verify_all_locks()
    per_batch: dict[str, dict[str, dict]] = {}
    pairing_exact: dict[str, bool] = {}

    for b_info in ASYM_BATCHES:
        b = b_info["batch"]
        per_batch[b] = {}
        gh_set, fh_set = set(), set()
        for arm in ALL_ARMS:
            rdir = OUT_DIR / "runs" / f"{b}_{arm}"
            aud = audit_single_run(rdir, arm)
            per_batch[b][arm] = aud
            gh_set.add(aud["geometry_sha256"])
            fh_set.add(aud["fault_sha256"])
        assert len(gh_set) == 1, f"Geometry mismatch in {b}: {gh_set}"
        assert len(fh_set) == 1, f"Fault tape mismatch in {b}: {fh_set}"
        pairing_exact[b] = True

    agg: dict[str, dict] = {}
    for arm in ALL_ARMS:
        bs = [per_batch[b["batch"]][arm] for b in ASYM_BATCHES]
        c_capped = [x for d in bs for x in d["capped_C_steps"]]
        c_uncap = [x for d in bs for x in d["stage_C_uncapped"] if x is not None]
        a_done = [x for d in bs for x in d["stage_A_steps"] if x is not None]
        b_done = [x for d in bs for x in d["stage_B_steps"] if x is not None]
        con_ep = [x for d in bs for x in d["contact_frames_per_ep"]]
        ovl_ep = [x for d in bs for x in d["overlap_frames_per_ep"]]
        con600 = [x for d in bs for x in d["all600_contact_frames_per_ep"]]
        ovl600 = [x for d in bs for x in d["all600_overlap_frames_per_ep"]]
        gaps_mm = [x for d in bs for x in d["min_literal_gap_mm_per_ep"]]
        ferrs = [x for d in bs for x in d["bridge_query_ferrs"]]
        rej = Counter()
        for d in bs:
            rej.update(d["bridge_h12_reject_reasons"])

        agg[arm] = dict(
            completed_24=sum(d["completed_count"] for d in bs),
            safe_completed_24=sum(d["safe_completed_count"] for d in bs),
            stage_A_completed_24=len(a_done),
            stage_B_completed_24=len(b_done),
            mean_A_completed=round(float(np.mean(a_done)), 4) if a_done else None,
            mean_B_completed=round(float(np.mean(b_done)), 4) if b_done else None,
            mean_C_completed_only=round(float(np.mean(c_uncap)), 4) if c_uncap else None,
            mean_C_capped=round(float(np.mean(c_capped)), 4),
            median_C_capped=round(float(np.median(c_capped)), 4),
            capped_C_frames=c_capped,
            active_contact_episodes=sum(1 for x in con_ep if x > 0),
            active_contact_frames=sum(con_ep),
            all600_contact_episodes=sum(1 for x in con600 if x > 0),
            all600_contact_frames=sum(con600),
            active_overlap_episodes=sum(1 for x in ovl_ep if x > 0),
            active_overlap_frames=sum(ovl_ep),
            all600_overlap_episodes=sum(1 for x in ovl600 if x > 0),
            all600_overlap_frames=sum(ovl600),
            min_literal_gap_mm=round(float(min(gaps_mm)), 4),
            scenes_below_8mm=sum(1 for x in gaps_mm if x < 8.0),
            min_literal_gap_mm_per_scene=gaps_mm,
            entrance_occ_frames=sum(x for d in bs for x in d["ent_frames_per_ep"]),
            bridge_attempted_24=sum(d["bridge_attempted_24"] if "bridge_attempted_24" in d else d["bridge_attempted_count"] for d in bs),
            bridge_h12_accepted_24=sum(d["bridge_h12_accepted_count"] for d in bs),
            bridge_h12_reject_reasons=dict(rej),
            bridge_h20_triggered_24=sum(d["bridge_h20_triggered_count"] for d in bs),
            bridge_h20_accepted_24=sum(d["bridge_h20_accepted_count"] for d in bs),
            bridge_both_failed_24=sum(d["bridge_both_failed_count"] for d in bs),
            bridge_plan_exhausted_frames=sum(d["bridge_plan_exhausted_count"] for d in bs),
            bridge_query_ferr_mean=round(float(np.mean(ferrs)), 4) if ferrs else None,
            per_batch_h20=[d["bridge_h20_triggered_count"] for d in bs],
            hard_osqp_calls=sum(d["hard_osqp_calls"] for d in bs),
            hard_osqp_iters=sum(d["hard_osqp_iters"] for d in bs),
            soft_lp_calls=sum(d["soft_lp_calls"] for d in bs),
            soft_osqp_calls=sum(d["soft_osqp_calls"] for d in bs),
            soft_osqp_iters=sum(d["soft_osqp_iters"] for d in bs),
            total_osqp_calls=sum(d["total_osqp_calls"] for d in bs),
            total_osqp_iters=sum(d["total_osqp_iters"] for d in bs),
            upstream_planning_seconds=round(sum(d["upstream_planning_seconds"] for d in bs), 4),
            bridge_wall_seconds=round(sum(d["bridge_wall_seconds"] for d in bs), 4),
            bridge_h12_query_seconds=round(sum(d["bridge_h12_query_seconds"] for d in bs), 4),
            bridge_h20_query_seconds=round(sum(d["bridge_h20_query_seconds"] for d in bs), 4),
            qp_wall_seconds=round(sum(d["qp_wall_seconds"] for d in bs), 4),
            world_step_seconds=round(sum(d["world_step_seconds"] for d in bs), 4),
            residual_glue_seconds=round(sum(d["residual_glue_seconds"] for d in bs), 4),
            elapsed_seconds=round(sum(d["elapsed_seconds"] for d in bs), 4),
        )

    gate_c = agg["v3_b_exit_base_serial_gpu0"]["capped_C_frames"]
    paired = {
        f"gate_vs_{arm}": paired_summary(gate_c, agg[arm]["capped_C_frames"])
        for arm in ALL_ARMS
        if arm != "v3_b_exit_base_serial_gpu0"
    }
    paired["ung_vs_pp"] = paired_summary(
        agg["v3_ungated_serial_gpu0"]["capped_C_frames"],
        agg["point_proj_serial_gpu0"]["capped_C_frames"],
    )

    # Gap comparison Gate vs PP and Gate vs Ung
    g_gate = agg["v3_b_exit_base_serial_gpu0"]["min_literal_gap_mm_per_scene"]
    g_pp = agg["point_proj_serial_gpu0"]["min_literal_gap_mm_per_scene"]
    gap_vs_pp_001 = [
        sum(1 for a, b in zip(g_gate, g_pp) if a - b > 0.001),
        sum(1 for a, b in zip(g_gate, g_pp) if abs(a - b) <= 0.001),
        sum(1 for a, b in zip(g_gate, g_pp) if a - b < -0.001),
    ]

    summary = dict(
        experiment="asymmetric_offset_corridor_v1",
        asymmetric_geometry_parameters=ASYM_PARAMS,
        paired_geometry_and_fault_tapes_exact_across_all_5_arms=pairing_exact,
        aggregate_24_asymmetric_scenes=agg,
        paired_comparisons=paired,
        gap_wider_tie_narrower_gate_vs_pp_001mm=gap_vs_pp_001,
        per_batch=per_batch,
    )
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    verify_all_locks()
    print("ASYMMETRIC_OFFSET_SUMMARY_WRITTEN_AND_58_LOCKS_OK")
    for arm in ALL_ARMS:
        a = agg[arm]
        print(
            f"{arm:28s} | comp={a['completed_24']}/24 safe={a['safe_completed_24']}/24 "
            f"| mean/med C={a['mean_C_capped']:.2f}/{a['median_C_capped']:.1f} "
            f"| H12_acc={a['bridge_h12_accepted_24']}/{a['bridge_attempted_24']} H20={a['bridge_h20_triggered_24']} ({a['per_batch_h20']}) "
            f"| con={a['active_contact_episodes']}/{a['active_contact_frames']} ovl={a['active_overlap_episodes']}/{a['active_overlap_frames']} "
            f"| minGap={a['min_literal_gap_mm']:.3f}mm | elapsed={a['elapsed_seconds']:.2f}s"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-dummy", action="store_true")
    parser.add_argument("--lock", action="store_true")
    parser.add_argument("--driver", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--batch")
    parser.add_argument("--scene-seed", type=int)
    parser.add_argument("--fault-seed", type=int)
    parser.add_argument("--offset-seed", type=int)
    parser.add_argument("--arm-mode")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--run-name")
    args = parser.parse_args()

    if args.smoke_dummy:
        smoke_dummy_geometry()
    elif args.lock:
        create_input_lock()
    elif args.worker:
        run_worker_job(
            args.batch,
            args.scene_seed,
            args.fault_seed,
            args.offset_seed,
            args.arm_mode,
            args.gpu,
            args.run_name,
        )
    elif args.driver:
        run_driver()
    elif args.summarize:
        summarize_all()
    else:
        raise SystemExit("Specify --smoke-dummy, --lock, --driver, --summarize, or --worker")


if __name__ == "__main__":
    main()
