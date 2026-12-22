"""
Precommitted Runner, Input-Lock Verifier, and Unified 14-Arm Evaluator for:
`sota_traditional_ablation_suite_v1` on the 24-scene Unseen-Seed Holdout Suite (`u0-u3`).

Strictly read-only over all 58 locked workspace files in `<WORKSPACE_ROOT>` and all
previously sealed `scratch/` run directories.
"""

from __future__ import annotations

import os

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import copy
import csv
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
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

import common_eval  # noqa: E402

SEALED_ARMS = (
    "point_proj_serial_gpu0",
    "v3_ungated_serial_gpu0",
    "v3_b_exit_base_serial_gpu0",
)

CBF_EXT_ARMS = (
    "pd_cbf_only",
    "erc_cbf_only",
    "passage_gnn_cbf_only",
)

PP_EXT_ARMS = (
    "pd_point_proj",
    "erc_point_proj",
    "passage_gnn_point_proj",
)

ARCH_ABL_ARMS = (
    "mppi_sampling_no_bridge",
    "v3_exit_no_bridge",
)

COST_ABL_ARMS = (
    "abl_funnel_only",
    "abl_drive_exit_no_funnel",
    "abl_funnel_exit_no_drive",
)

NEW_ARMS = CBF_EXT_ARMS + PP_EXT_ARMS + ARCH_ABL_ARMS + COST_ABL_ARMS
ALL_14_ARMS = CBF_EXT_ARMS + PP_EXT_ARMS + ARCH_ABL_ARMS + (
    "point_proj_serial_gpu0",
    "abl_funnel_only",
    "abl_drive_exit_no_funnel",
    "abl_funnel_exit_no_drive",
    "v3_ungated_serial_gpu0",
    "v3_b_exit_base_serial_gpu0",
)

UNSEEN_BATCHES = [
    {"batch": "u0", "scene_seed": 847531201, "fault_seed": 947531201},
    {"batch": "u1", "scene_seed": 847531202, "fault_seed": 947531202},
    {"batch": "u2", "scene_seed": 847531203, "fault_seed": 947531203},
    {"batch": "u3", "scene_seed": 847531204, "fault_seed": 947531204},
]

OUT_DIR = Path(os.environ.get("CHS_SOTA14_OUT_DIR", str(ROOT / "outputs/sota_14arms")))
HOLDOUT_OUT_DIR = Path(os.environ.get("CHS_HOLDOUT_OUT_DIR", str(ROOT / "outputs/unseen_seed_holdout")))
STANDALONE_LOCK_PATH = ROOT / "protocols/sota_14arms_input_lock.json"
LOCK_PATH = STANDALONE_LOCK_PATH if STANDALONE_LOCK_PATH.exists() else (HERE / "input_lock.json")
MANIFEST_PATH = OUT_DIR / "driver_manifest.json"
SUMMARY_PATH = OUT_DIR / "suite_14arm_summary.json"
PASSAGE_PT_REL = "checkpoints/passage_gnn/8e2d2_4899.pt" if (ROOT / "checkpoints/passage_gnn/8e2d2_4899.pt").exists() else "third_party/ROS2_Passage/src/passage_gnn_simple/models/8e2d2_4899.pt"
PD_PROTO_REL = "protocols/pd_tuned_controller_protocol.json" if (ROOT / "protocols/pd_tuned_controller_protocol.json").exists() else "results/stronger_controls_test_v1/protocol.json"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_schedule() -> list[dict]:
    """Counterbalanced 44-job schedule ordered from fastest non-MPC arms to full-MPC ablations."""
    groups = [
        list(CBF_EXT_ARMS),
        list(PP_EXT_ARMS),
        list(ARCH_ABL_ARMS),
        list(COST_ABL_ARMS),
    ]
    jobs = []
    idx = 0
    for grp in groups:
        k = len(grp)
        for b_i, b in enumerate(UNSEEN_BATCHES):
            rotated = grp[b_i % k :] + grp[: b_i % k]
            # Avoid boundary repeat between consecutive batches when k == 2
            if jobs and rotated[0] == jobs[-1]["arm_mode"]:
                rotated = rotated[::-1]
            for arm in rotated:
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
    assert len(jobs) == 44
    for i in range(1, len(jobs)):
        assert jobs[i]["arm_mode"] != jobs[i - 1]["arm_mode"], f"Consecutive repeat at {i}"
    return jobs


def locked_aux_paths() -> dict[str, Path]:
    return {
        "protocol_md": HERE / "PROTOCOL.md",
        "run_suite_py": Path(__file__).resolve(),
        "holdout_common_eval_py": HOLDOUT_DIR / "common_eval.py",
        "holdout_lock_json": HOLDOUT_DIR / "input_lock.json",
        "passage_gnn_pt": ROOT / PASSAGE_PT_REL,
        "pd_protocol_json": ROOT / PD_PROTO_REL,
        "erc_adapter_py": ROOT / "src/tcfm_mappo/erc_adapter.py",
        "passage_adapter_py": ROOT / "src/tcfm_mappo/passage_gnn_adapter.py",
    }


def write_input_lock() -> dict:
    from research.native_24scene_mechanism_ablation_v1.common import hashes, verify

    if LOCK_PATH.exists():
        raise FileExistsError(f"Refusing to overwrite existing lock: {LOCK_PATH}")
    verify_release_manifest(ROOT) if is_standalone_release(ROOT) else verify()
    ws_hashes = hashes()
    aux_hashes = {k: sha256_file(p) for k, p in locked_aux_paths().items()}
    payload = {
        "experiment": "sota_traditional_ablation_suite_v1",
        "physical_gpu": 0,
        "episodes_per_batch": 6,
        "horizon": 600,
        "unseen_batches": UNSEEN_BATCHES,
        "new_arms": list(NEW_ARMS),
        "sealed_reference_arms": list(SEALED_ARMS),
        "schedule": build_schedule(),
        "aux_sha256": aux_hashes,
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

    assert LOCK_PATH.exists(), f"Missing lock file: {LOCK_PATH}"
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    verify_release_manifest(ROOT) if is_standalone_release(ROOT) else verify()
    assert hashes() == lock["workspace_hashes"], "Workspace 58 locked file hashes drifted!"
    cur_aux = {k: sha256_file(p) for k, p in locked_aux_paths().items()}
    assert cur_aux == lock["aux_sha256"], f"Aux/protocol hashes drifted: {cur_aux}"
    assert build_schedule() == lock["schedule"], "Schedule drifted!"
    return lock


def make_ablation_raw_cost(arm_mode: str):
    import torch
    from research.mppi_execution_reference_v1.model import RolloutModel

    if arm_mode in ("point_proj_serial_gpu0", "mppi_sampling_no_bridge"):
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
        lat_funnel = (1.0 - w_in) * err_lat.square() + w_in * (y_corr.square() + 6.0 * funnel_res.square())
        shape_funnel = (err_long.square() + lat_funnel).mean(-1)
        shape_iso = (err_long.square() + err_lat.square()).mean(-1)

        is_faulty = (self.g.squeeze(-1) < 0.9).float()
        faulty_drive = (w_in * is_faulty * torch.relu(0.85 - x_corr).square()).mean(-1)
        w_b_exit = in_stage_B.squeeze(-1) * torch.sigmoid((x_corr.mean(dim=-1) - 0.50) / 0.08)

        if arm_mode == "abl_funnel_only":
            cost = 4.0 * goal + 8.0 * shape_funnel + 0.05 * change + 50000.0 * (pair_penalty + wall_penalty)
            if t == self.H - 1:
                cost = cost + 20.0 * goal + 10.0 * shape_funnel
            return cost
        elif arm_mode == "abl_drive_exit_no_funnel":
            w_goal = 5.0 - 1.0 * w_b_exit
            w_shape = 7.2 + 0.8 * w_b_exit
            cost = (
                w_goal * goal
                + w_shape * shape_iso
                + 1.5 * faulty_drive
                + 0.05 * change
                + 50000.0 * (pair_penalty + wall_penalty)
            )
            if t == self.H - 1:
                cost = cost + (24.0 - 4.0 * w_b_exit) * goal + (9.0 + 1.0 * w_b_exit) * shape_iso
            return cost
        elif arm_mode == "abl_funnel_exit_no_drive":
            w_goal = 5.0 - 1.0 * w_b_exit
            w_shape = 7.2 + 0.8 * w_b_exit
            cost = (
                w_goal * goal
                + w_shape * shape_funnel
                + 0.05 * change
                + 50000.0 * (pair_penalty + wall_penalty)
            )
            if t == self.H - 1:
                cost = cost + (24.0 - 4.0 * w_b_exit) * goal + (9.0 + 1.0 * w_b_exit) * shape_funnel
            return cost
        elif arm_mode in ("v3_b_exit_base_serial_gpu0", "v3_exit_no_bridge"):
            w_goal = 5.0 - 1.0 * w_b_exit
            w_shape = 7.2 + 0.8 * w_b_exit
            cost = (
                w_goal * goal
                + w_shape * shape_funnel
                + 1.5 * faulty_drive
                + 0.05 * change
                + 50000.0 * (pair_penalty + wall_penalty)
            )
            if t == self.H - 1:
                cost = cost + (24.0 - 4.0 * w_b_exit) * goal + (9.0 + 1.0 * w_b_exit) * shape_funnel
            return cost
        else:
            raise ValueError(f"Unsupported cost arm_mode: {arm_mode}")

    return raw_cost


def passthrough_no_point_proj(
    positions,
    velocities,
    history,
    command,
    gains,
    delays,
    masses,
    drags,
    walls,
    radius,
    wall_padding,
    max_speeds,
    *,
    dt,
    substeps,
    config,
):
    cmd = np.clip(np.asarray(command, dtype=float), -1.0, 1.0)
    return cmd, dict(
        triggered=False,
        accepted=True,
        reason="cbf_only_passthrough",
        solver=[],
        restoration=None,
        max_command_change=0.0,
    )


def run_suite_worker(
    run_name: str,
    index: int,
    scene_seed: int,
    fault_seed: int,
    arm_mode: str,
    gpu: int,
) -> None:
    import torch
    from research.native_24scene_mechanism_ablation_v1.common import (
        HERE as NATIVE_HERE,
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
    from research.handoff_preview_reference_v1 import bridge as handoff_bridge
    from research.gradient_mpc_reference_v1 import controller as grad_ctrl
    from research.mppi_execution_reference_v1.model import RolloutModel
    from research.refinement_graph_reference_v1.graph_device import Engine
    from research.mission_external_reference_v1 import run_job as external
    from scripts.evaluate_online_terminal import RECOVERY
    from scripts.run_task_preserving_benchmark import reference_pd_action
    from tcfm_mappo.erc_adapter import ERCTaskAdapterConfig, erc_task_action
    from tcfm_mappo.legacy_pyg_ops import register_legacy_pyg_ops
    from tcfm_mappo.passage_gnn_adapter import (
        PassageGNNAdapterConfig,
        passage_gnn_transfer_action,
    )
    from vmas.simulator.core import World

    assert arm_mode in NEW_ARMS, f"Unexpected arm_mode: {arm_mode}"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    verify_release_manifest(ROOT) if is_standalone_release(ROOT) else verify()
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    assert read(((ROOT / f"protocols/preflight_gpu{gpu}.json") if (ROOT / f"protocols/preflight_gpu{gpu}.json").exists() else (NATIVE_HERE / f"preflight_gpu{gpu}.json")))["passed"]

    job = dict(
        index=int(index),
        mode=arm_mode,
        gpu=int(gpu),
        scene_seed=int(scene_seed),
        fault_seed=int(fault_seed),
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
    work = dict(
        attempt_calls=0,
        completed_calls=0,
        attempted_world_frames=0,
        completed_world_frames=0,
        step_seconds=0.0,
    )
    started = perf_counter()
    is_ext_or_classical = arm_mode in (CBF_EXT_ARMS + PP_EXT_ARMS)
    is_cbf_only = arm_mode in CBF_EXT_ARMS
    disable_bridge = is_ext_or_classical or (arm_mode in ("mppi_sampling_no_bridge", "v3_exit_no_bridge"))
    is_sampling_only_mppi = arm_mode == "mppi_sampling_no_bridge"

    expected_rollouts = 0 if is_ext_or_classical else (3968 if is_sampling_only_mppi else 4052)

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
        has_opt = hasattr(owner.controller, "optimizer") and owner.controller.optimizer is not None
        u_before = owner.controller.optimizer.U.detach().clone() if has_opt else None
        answer = original_delegate(self, intended)
        if has_opt:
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

            if disable_bridge:
                orig_bridge_init = handoff_bridge.Bridge.__init__

                def bridge_disabled_init(self_b, environments, *, enabled=True, planner=handoff_bridge.query):
                    orig_bridge_init(self_b, environments, enabled=False, planner=planner)

                stack.enter_context(patch.object(handoff_bridge.Bridge, "__init__", bridge_disabled_init))

            if is_cbf_only:
                stack.enter_context(
                    patch.object(external, "project_with_restoration", passthrough_no_point_proj)
                )
                orig_sig_init = native.AdmissionSignal.__init__

                def sig_disabled_init(self_s, *a, admission_enabled=False, **kw):
                    kw["enabled"] = False
                    orig_sig_init(self_s, *a, admission_enabled=False, **kw)

                stack.enter_context(patch.object(native.AdmissionSignal, "__init__", sig_disabled_init))

            if is_ext_or_classical:
                # Prepare frozen PD / ERC / Passage-GNN controller configurations
                shared_proto = read(ROOT / PD_PROTO_REL)
                gains_pd = shared_proto["frozen_selection"]["selected"]["gains"]
                recovery_cfg = replace(
                    RECOVERY,
                    position_gain=float(gains_pd[0]),
                    slot_gain=float(gains_pd[1]),
                    damping=float(gains_pd[2]),
                )
                erc_cfg = ERCTaskAdapterConfig()
                passage_cfg = PassageGNNAdapterConfig(inference_mode="ros_mean", goal_extension=0.12)
                passage_model = None
                if "passage_gnn" in arm_mode:
                    register_legacy_pyg_ops()
                    passage_bytes = (ROOT / PASSAGE_PT_REL).read_bytes()
                    passage_model = torch.jit.load(io.BytesIO(passage_bytes), map_location="cpu").eval()

                class ExternalControllerPolicy:
                    def __init__(self_p, *_args):
                        self_p.calls = 0

                    def __call__(self_p, _policy, _observations, sc):
                        self_p.calls += 1
                        if arm_mode.startswith("pd_"):
                            return reference_pd_action(sc, recovery_cfg)
                        elif arm_mode.startswith("erc_"):
                            act, _ = erc_task_action(sc, erc_cfg)
                            act = act.clone()
                            act[..., :2] = sc._to_corridor_frame(act[..., :2]).clamp(-1.0, 1.0)
                            return act
                        elif arm_mode.startswith("passage_gnn_"):
                            p_act, _ = passage_gnn_transfer_action(sc, passage_model, passage_cfg)
                            pd_act = reference_pd_action(sc, recovery_cfg)
                            return torch.where((sc.stage == 1)[:, None, None], p_act, pd_act)
                        raise ValueError(f"Unknown external arm: {arm_mode}")

                # Bypass CMR splicing in pilot.evaluate so pure external/classical controller runs
                pilot_mod = external.parent.base.run_pilot.pilot
                orig_pilot_eval = pilot_mod.evaluate

                def pure_policy_evaluate(_mode, policy, task_config, rec_cfg, seed, episodes, horizon, out_dir):
                    return orig_pilot_eval("policy", policy, task_config, rec_cfg, seed, episodes, horizon, out_dir)

                stack.enter_context(patch.object(external.parent.base, "ActorOnlyPolicy", ExternalControllerPolicy))
                stack.enter_context(patch.object(pilot_mod, "evaluate", pure_policy_evaluate))

                # Lightweight pass-through Layer-1 controller that still updates causal PublicSignal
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
                custom_raw_cost = make_ablation_raw_cost(arm_mode)
                stack.enter_context(patch.object(RolloutModel, "raw_cost", custom_raw_cost))

                if is_sampling_only_mppi:
                    orig_grad_init = grad_ctrl.Controller.__init__
                    orig_grad_cmd = grad_ctrl.Controller.command

                    def sampling_only_init(self_g, *a, prior=0.0, steps=8, lr=0.05, **kw):
                        orig_grad_init(self_g, *a, prior=prior, steps=0, lr=lr, **kw)

                    def sampling_only_cmd(self_g, context):
                        ans = orig_grad_cmd(self_g, context)
                        e = self_g.E
                        self_g.refinements.append(
                            dict(
                                proposal_cost=np.zeros(e, np.float32),
                                initial_best_cost=np.zeros(e, np.float32),
                                selected_cost=np.zeros(e, np.float32),
                                initial_choice=np.zeros(e, np.int64),
                                accepted_steps=np.zeros(e, np.int64),
                                first_command_delta=np.zeros(e, np.float32),
                            )
                        )
                        return ans

                    stack.enter_context(patch.object(grad_ctrl.Controller, "__init__", sampling_only_init))
                    stack.enter_context(patch.object(grad_ctrl.Controller, "command", sampling_only_cmd))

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
        if expected_rollouts == 4052:
            assert eng["forward_only_calls"] == 7800 and eng["gradient_calls"] == 4800
        else:
            assert eng["forward_only_calls"] == 0 and eng["gradient_calls"] == 0

        result.update(
            complete=True,
            actual_specification=specs[0],
            engine=eng,
            upstream_rollouts_per_world_root=expected_rollouts,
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


def evaluate_run_with_full_solver_and_occ(run_root: Path) -> dict:
    """Run common_eval.evaluate_single_run plus full hard/soft LP/OSQP and entrance occupancy counts."""
    from research.native_24scene_mechanism_ablation_v1.common import load, read
    from research.paired_margin_future_check_v1.metrics import task_metrics

    ev = common_eval.evaluate_single_run(run_root)
    native_dir = run_root / "source_reproduced/runs/neither"
    strong_dir = native_dir / "native_run/strongest_arm"
    tp = load(next(strong_dir.glob("task_preserving*.npz")))
    sub = load(strong_dir / "native_substeps.npz")
    jp = read(strong_dir / "joint_projection.json")
    res = read(run_root / "result.json")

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
    ent_frames_ep = reg_mask.any(-1).sum(1).astype(int).tolist()
    ent_rframes_ep = reg_mask.sum((1, 2)).astype(int).tolist()

    hard_calls = 0
    hard_iters = 0
    soft_lp_calls = 0
    soft_qp_calls = 0
    soft_qp_iters = 0
    per_ep_solver = [
        {
            "hard_osqp_calls_600": 0,
            "hard_osqp_iters_600": 0,
            "soft_lp_calls_600": 0,
            "soft_osqp_calls_600": 0,
            "soft_osqp_iters_600": 0,
        }
        for _ in range(6)
    ]
    for idx_jp, item in enumerate(jp):
        ep = int(item["episode"])
        hc = len(item.get("solver", []))
        hi = sum(int(s.get("iterations", 0)) for s in item.get("solver", []) if s.get("iterations") is not None)
        hard_calls += hc
        hard_iters += hi
        per_ep_solver[ep]["hard_osqp_calls_600"] += hc
        per_ep_solver[ep]["hard_osqp_iters_600"] += hi
        rest = item.get("restoration")
        if isinstance(rest, dict):
            for it in rest.get("iterations", []):
                if it.get("LP_status") is not None:
                    soft_lp_calls += 1
                    per_ep_solver[ep]["soft_lp_calls_600"] += 1
                if it.get("QP_iterations") is not None or it.get("QP_status") is not None:
                    qi = int(it.get("QP_iterations", 0) or 0)
                    soft_qp_calls += 1
                    soft_qp_iters += qi
                    per_ep_solver[ep]["soft_osqp_calls_600"] += 1
                    per_ep_solver[ep]["soft_osqp_iters_600"] += qi

    ev["entrance_occ_frames_per_ep"] = ent_frames_ep
    ev["entrance_occ_rframes_per_ep"] = ent_rframes_ep
    ev["entrance_occ_frames_total"] = int(sum(ent_frames_ep))
    ev["entrance_occ_rframes_total"] = int(sum(ent_rframes_ep))
    ev["hard_osqp_calls_600"] = hard_calls
    ev["hard_osqp_iters_600"] = hard_iters
    ev["soft_lp_calls_600"] = soft_lp_calls
    ev["soft_osqp_calls_600"] = soft_qp_calls
    ev["soft_osqp_iters_600"] = soft_qp_iters
    ev["total_osqp_calls_600"] = hard_calls + soft_qp_calls
    ev["total_osqp_iters_600"] = hard_iters + soft_qp_iters
    ev["per_ep_solver"] = per_ep_solver
    ev["upstream_rollouts_per_world_root"] = int(res.get("upstream_rollouts_per_world_root", 4052))
    return ev


def run_driver(only_jobs: list[str] | None = None) -> None:
    lock = verify_input_lock()
    logs_dir = OUT_DIR / "logs"
    tel_dir = OUT_DIR / "telemetry"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    tel_dir.mkdir(parents=True, exist_ok=True)

    schedule = lock["schedule"]
    manifest = (
        json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if MANIFEST_PATH.exists()
        else {
            "experiment": "sota_traditional_ablation_suite_v1",
            "total_jobs": len(schedule),
            "completed_jobs": 0,
            "runs": {},
        }
    )

    t0_all = perf_counter()
    for job in schedule:
        rname = job["run_name"]
        if only_jobs is not None and rname not in only_jobs:
            continue
        verify_input_lock()
        run_dir = OUT_DIR / "runs" / rname
        res_file = run_dir / "result.json"
        if res_file.is_file() and json.loads(res_file.read_text(encoding="utf-8")).get("complete") is True:
            print(f"[suite {job['index'] + 1}/{len(schedule)}] Skipping already completed {rname}", flush=True)
            continue
        if run_dir.exists():
            raise FileExistsError(f"Partial/incomplete directory exists: {run_dir}")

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
            f"[suite {job['index'] + 1}/{len(schedule)}] Launching {rname} "
            f"(scene={job['scene_seed']}, fault={job['fault_seed']})...",
            flush=True,
        )
        tel_summary = common_eval.run_subprocess_with_telemetry(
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
        manifest["completed_jobs"] = sum(
            1 for v in manifest["runs"].values() if v.get("returncode") == 0
        )
        manifest["driver_elapsed_seconds"] = perf_counter() - t0_all
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"[suite {job['index'] + 1}/{len(schedule)}] Finished {rname}: "
            f"rc={tel_summary['returncode']}, wall={tel_summary['subprocess_wall_seconds']:.2f}s",
            flush=True,
        )
        if tel_summary["returncode"] != 0:
            tail = (logs_dir / f"{rname}.log").read_text(encoding="utf-8")[-3000:]
            raise RuntimeError(f"Job {rname} failed with rc={tel_summary['returncode']}:\n{tail}")

    verify_input_lock()


def resolve_run_root(batch: str, arm: str) -> Path:
    if arm in SEALED_ARMS:
        cand = HOLDOUT_OUT_DIR / "runs" / f"{batch}_{arm}"
        return cand if is_complete_raw_run_archive(cand) else (HOLDOUT_DIR / "runs" / f"{batch}_{arm}")
    return OUT_DIR / "runs" / f"{batch}_{arm}"


def _load_sealed_arm_from_shipped_csv(arm: str) -> dict:
    short_arm = arm.replace("_serial_gpu0", "")
    b14_rows = [
        r
        for r in csv.DictReader((ROOT / "data/unseen_24scenes_14arms_full_benchmark.csv").open("r", encoding="utf-8"))
        if r["arm"] == arm
    ]
    uns_rows = [
        r
        for r in csv.DictReader((ROOT / "data/unseen_24scenes_episode_summary.csv").open("r", encoding="utf-8"))
        if r["arm"] == short_arm
    ]
    tim_rows = [
        r
        for r in csv.DictReader((ROOT / "data/stage_timing_and_b3_audit_summary.csv").open("r", encoding="utf-8"))
        if r["dataset_group"] == "unseen_24" and r["arm"] == short_arm
    ]
    assert len(b14_rows) == 24 and len(uns_rows) == 24 and len(tim_rows) == 4
    cap_C_all = [int(r["C_step_capped"]) for r in b14_rows]
    C_all = [int(r["C_step"]) if int(r["completed_ABC"]) else None for r in uns_rows]
    A_all = [int(r["A_step"]) if r["A_step"] != "" else None for r in uns_rows]
    B_att_all = [int(r["B_att_step"]) for r in uns_rows]
    B_all = [int(r["B_step"]) if r["B_step"] != "" else None for r in uns_rows]
    act_con_all = [int(r["active_contact_frames"]) for r in uns_rows]
    all600_con_all = [int(r["all600_contact_frames"]) for r in uns_rows]
    act_ov_all = [int(r["active_overlap_frames"]) for r in uns_rows]
    all600_ov_all = [int(r["all600_overlap_frames"]) for r in uns_rows]
    gaps_mm_all = [float(r["min_literal_gap_mm"]) for r in uns_rows]
    ent_all = [int(r["entrance_occ_frames_stage1"]) for r in uns_rows]
    ent_r_all = [int(r["entrance_occ_robot_frames_stage1"]) for r in uns_rows]
    q_ferrs = [float(r["bridge_query_ferr"]) for r in uns_rows if r["bridge_query_ferr"] != ""]
    completed = sum(int(r["completed_ABC"]) for r in b14_rows)
    safe_completed = sum(int(r["safe_completed_ABC"]) for r in b14_rows)
    return {
        "arm": arm,
        "source": "shipped_csv_fallback",
        "total_scenes": 24,
        "completed": int(completed),
        "safe_completed": int(safe_completed),
        "incomplete": int(24 - completed),
        "upstream_rollouts_per_world_root": int(tim_rows[0]["upstream_nominal_rollouts_per_root"]),
        "mean_A_completed": float(np.mean([x for x in A_all if x is not None])),
        "mean_B_completed": float(np.mean([x for x in B_all if x is not None])),
        "mean_C_completed_only": float(np.mean([x for x in C_all if x is not None])),
        "mean_C_capped": float(np.mean(cap_C_all)),
        "median_C_capped": float(np.median(cap_C_all)),
        "capped_C_frames": cap_C_all,
        "C_frames": C_all,
        "A_frames": A_all,
        "B_att_frames": B_att_all,
        "B_frames": B_all,
        "contact_scenes": int(sum(x > 0 for x in act_con_all)),
        "contact_frames": int(sum(act_con_all)),
        "contact_frames_per_scene": act_con_all,
        "all600_contact_scenes": int(sum(x > 0 for x in all600_con_all)),
        "all600_contact_frames": int(sum(all600_con_all)),
        "all600_contact_frames_per_scene": all600_con_all,
        "overlap_scenes": int(sum(x > 0 for x in act_ov_all)),
        "overlap_frames": int(sum(act_ov_all)),
        "overlap_frames_per_scene": act_ov_all,
        "all600_overlap_scenes": int(sum(x > 0 for x in all600_ov_all)),
        "all600_overlap_frames": int(sum(all600_ov_all)),
        "all600_overlap_frames_per_scene": all600_ov_all,
        "min_literal_gap_mm": float(min(gaps_mm_all)),
        "min_literal_gap_mm_per_scene": gaps_mm_all,
        "scenes_below_8mm": int(sum(g < 8.0 for g in gaps_mm_all)),
        "entrance_occ_frames_total": int(sum(ent_all)),
        "entrance_occ_rframes_total": int(sum(ent_r_all)),
        "entrance_occ_frames_per_scene": ent_all,
        "mean_query_time_bridge_ferr": float(np.mean(q_ferrs)) if q_ferrs else None,
        "bridge_h12_event_count": int(sum(1 for r in uns_rows if r["bridge_h12_status"] != "")),
        "bridge_h20_count": int(sum(int(r["bridge_h20_triggered"]) for r in uns_rows)),
        "bridge_h12_reject_reasons": dict(
            Counter(
                r["bridge_h12_status"]
                for r in uns_rows
                if r["bridge_h12_status"] not in ("", "accepted", "accepted_nominal_only")
            )
        ),
        "bridge_h12_query_seconds": float(sum(float(r["bridge_h12_query_s"]) for r in tim_rows)),
        "bridge_h20_query_seconds": float(sum(float(r["bridge_h20_query_s"]) for r in tim_rows)),
        "bridge_wall_seconds": float(sum(float(r["bridge_total_s"]) for r in tim_rows)),
        "hard_osqp_calls_600": int(sum(int(r["hard_osqp_calls_600"]) for r in tim_rows)),
        "hard_osqp_iters_600": int(sum(int(r["hard_osqp_iters_600"]) for r in tim_rows)),
        "soft_lp_calls_600": int(sum(int(r["soft_lp_calls_600"]) for r in tim_rows)),
        "soft_osqp_calls_600": int(sum(int(r["soft_osqp_calls_600"]) for r in tim_rows)),
        "soft_osqp_iters_600": int(sum(int(r["soft_osqp_iters_600"]) for r in tim_rows)),
        "total_osqp_calls_600": int(sum(int(r["total_osqp_calls_600"]) for r in tim_rows)),
        "total_osqp_iters_600": int(sum(int(r["total_osqp_iters_600"]) for r in tim_rows)),
        "qp_wall_seconds": float(sum(float(r["point_proj_total_s"]) for r in tim_rows)),
        "upstream_planning_stage_seconds": float(sum(float(r["upstream_planning_s"]) for r in tim_rows)),
        "world_step_seconds": None,
        "residual_glue_seconds": None,
        "elapsed_seconds": float(sum(float(r["internal_elapsed_s"]) for r in tim_rows)),
        "subprocess_wall_seconds": float(sum(float(r["subprocess_wall_clock_s"]) for r in tim_rows)),
    }


def evaluate_all_14_arms() -> dict:
    verify_input_lock()
    hm_path = (HOLDOUT_OUT_DIR / "driver_manifest.json") if (HOLDOUT_OUT_DIR / "driver_manifest.json").exists() else (HOLDOUT_DIR / "driver_manifest.json")
    hold_manifest = json.loads(hm_path.read_text(encoding="utf-8")) if hm_path.exists() else {"runs": {}}
    new_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {"runs": {}}
    has_sealed_npz = all(
        is_complete_raw_run_archive(resolve_run_root(b["batch"], arm))
        for b in UNSEEN_BATCHES
        for arm in SEALED_ARMS
    )
    eval_arms = list(ALL_14_ARMS) if has_sealed_npz else [a for a in ALL_14_ARMS if a not in SEALED_ARMS]

    per_batch: dict[str, dict] = {}
    paired_checks: dict[str, bool] = {}

    for b in UNSEEN_BATCHES:
        bkey = b["batch"]
        roots = [resolve_run_root(bkey, arm) for arm in eval_arms]
        paired_checks[bkey] = common_eval.verify_paired_inputs_across_runs(roots)
        per_batch[bkey] = {}
        for arm in eval_arms:
            rname = f"{bkey}_{arm}"
            ev = evaluate_run_with_full_solver_and_occ(resolve_run_root(bkey, arm))
            m_src = hold_manifest if arm in SEALED_ARMS else new_manifest
            if rname in m_src.get("runs", {}):
                ev["subprocess_wall_seconds"] = m_src["runs"][rname]["subprocess_wall_seconds"]
            per_batch[bkey][arm] = ev

    agg_24: dict[str, dict] = {}
    all_labels = [f"{b['batch']}_ep{ep}" for b in UNSEEN_BATCHES for ep in range(6)]

    for arm in ALL_14_ARMS:
        if (not has_sealed_npz) and (arm in SEALED_ARMS):
            agg_24[arm] = _load_sealed_arm_from_shipped_csv(arm)
            continue
        b_list = [per_batch[b["batch"]][arm] for b in UNSEEN_BATCHES]
        m_src = hold_manifest if arm in SEALED_ARMS else new_manifest
        sw_list = [
            m_src["runs"][f"{b['batch']}_{arm}"]["subprocess_wall_seconds"]
            for b in UNSEEN_BATCHES
            if f"{b['batch']}_{arm}" in m_src.get("runs", {})
        ]
        completed = int(sum(d["completed"] for d in b_list))
        A_all = [x for d in b_list for x in d["A_frames"]]
        B_att_all = [x for d in b_list for x in d["B_att_frames"]]
        B_all = [x for d in b_list for x in d["B_frames"]]
        C_all = [x for d in b_list for x in d["C_frames"]]
        cap_C_all = [x for d in b_list for x in d["capped_C_frames"]]
        act_con_all = [x for d in b_list for x in d["contact_frames_per_ep"]]
        all600_con_all = [x for d in b_list for x in d["all600_contact_frames_per_ep"]]
        act_ov_all = [x for d in b_list for x in d["overlap_frames_per_ep"]]
        all600_ov_all = [x for d in b_list for x in d["all600_overlap_frames_per_ep"]]
        gaps_mm_all = [x for d in b_list for x in d["min_literal_gap_mm_per_ep"]]
        q_ferrs = [x for d in b_list for x in d["query_time_bridge_ferr_per_ep"] if x is not None]
        ent_all = [x for d in b_list for x in d["entrance_occ_frames_per_ep"]]
        ent_r_all = [x for d in b_list for x in d["entrance_occ_rframes_per_ep"]]

        safe_success_scenes = int(
            sum(
                1
                for i in range(24)
                if (C_all[i] is not None) and (act_con_all[i] == 0) and (act_ov_all[i] == 0)
            )
        )
        rej_counter: Counter = Counter()
        for d in b_list:
            rej_counter.update(d["bridge_h12_reject_reasons"])

        valid_A = [x for x in A_all if x is not None]
        valid_B = [x for x in B_all if x is not None]
        valid_C = [x for x in C_all if x is not None]

        agg_24[arm] = {
            "arm": arm,
            "total_scenes": 24,
            "completed": completed,
            "safe_completed": safe_success_scenes,
            "incomplete": 24 - completed,
            "upstream_rollouts_per_world_root": b_list[0]["upstream_rollouts_per_world_root"],
            "mean_A_completed": float(np.mean(valid_A)) if valid_A else None,
            "mean_B_completed": float(np.mean(valid_B)) if valid_B else None,
            "mean_C_completed_only": float(np.mean(valid_C)) if valid_C else None,
            "mean_C_capped": float(np.mean(cap_C_all)),
            "median_C_capped": float(np.median(cap_C_all)),
            "capped_C_frames": cap_C_all,
            "C_frames": C_all,
            "A_frames": A_all,
            "B_att_frames": B_att_all,
            "B_frames": B_all,
            "contact_scenes": int(sum(x > 0 for x in act_con_all)),
            "contact_frames": int(sum(act_con_all)),
            "contact_frames_per_scene": act_con_all,
            "all600_contact_scenes": int(sum(x > 0 for x in all600_con_all)),
            "all600_contact_frames": int(sum(all600_con_all)),
            "all600_contact_frames_per_scene": all600_con_all,
            "overlap_scenes": int(sum(x > 0 for x in act_ov_all)),
            "overlap_frames": int(sum(act_ov_all)),
            "overlap_frames_per_scene": act_ov_all,
            "all600_overlap_scenes": int(sum(x > 0 for x in all600_ov_all)),
            "all600_overlap_frames": int(sum(all600_ov_all)),
            "all600_overlap_frames_per_scene": all600_ov_all,
            "min_literal_gap_mm": float(min(gaps_mm_all)),
            "min_literal_gap_mm_per_scene": gaps_mm_all,
            "scenes_below_8mm": int(sum(g < 8.0 for g in gaps_mm_all)),
            "entrance_occ_frames_total": int(sum(ent_all)),
            "entrance_occ_rframes_total": int(sum(ent_r_all)),
            "entrance_occ_frames_per_scene": ent_all,
            "mean_query_time_bridge_ferr": float(np.mean(q_ferrs)) if q_ferrs else None,
            "bridge_h12_event_count": int(sum(d["bridge_h12_event_count"] for d in b_list)),
            "bridge_h20_count": int(sum(d["bridge_h20_count"] for d in b_list)),
            "bridge_h12_reject_reasons": dict(rej_counter),
            "bridge_h12_query_seconds": float(sum(d["bridge_h12_query_seconds"] for d in b_list)),
            "bridge_h20_query_seconds": float(sum(d["bridge_h20_query_seconds"] for d in b_list)),
            "bridge_wall_seconds": float(sum(d["bridge_wall_seconds"] for d in b_list)),
            "hard_osqp_calls_600": int(sum(d["hard_osqp_calls_600"] for d in b_list)),
            "hard_osqp_iters_600": int(sum(d["hard_osqp_iters_600"] for d in b_list)),
            "soft_lp_calls_600": int(sum(d["soft_lp_calls_600"] for d in b_list)),
            "soft_osqp_calls_600": int(sum(d["soft_osqp_calls_600"] for d in b_list)),
            "soft_osqp_iters_600": int(sum(d["soft_osqp_iters_600"] for d in b_list)),
            "total_osqp_calls_600": int(sum(d["total_osqp_calls_600"] for d in b_list)),
            "total_osqp_iters_600": int(sum(d["total_osqp_iters_600"] for d in b_list)),
            "qp_wall_seconds": float(sum(d["qp_wall_seconds"] for d in b_list)),
            "upstream_planning_stage_seconds": float(sum(d["upstream_planning_stage_seconds"] for d in b_list)),
            "world_step_seconds": float(sum(d["world_step_seconds"] for d in b_list)),
            "residual_glue_seconds": float(sum(d["residual_glue_seconds"] for d in b_list)),
            "elapsed_seconds": float(sum(d["elapsed_seconds"] for d in b_list)),
            "subprocess_wall_seconds": float(sum(sw_list)) if len(sw_list) == 4 else None,
        }

    # Paired comparisons of full proposed method (`v3_b_exit_base_serial_gpu0`) vs every other arm,
    # and every ablation arm vs `point_proj_serial_gpu0`
    gate_key = "v3_b_exit_base_serial_gpu0"
    pp_key = "point_proj_serial_gpu0"
    paired_gate_vs_other = {}
    paired_arm_vs_pp = {}

    for arm in ALL_14_ARMS:
        if arm != gate_key:
            paired_gate_vs_other[f"gate_vs_{arm}"] = common_eval.compare_paired_lists(
                cand_C=agg_24[gate_key]["capped_C_frames"],
                ref_C=agg_24[arm]["capped_C_frames"],
                cand_contacts=agg_24[gate_key]["contact_frames_per_scene"],
                ref_contacts=agg_24[arm]["contact_frames_per_scene"],
                cand_overlaps=agg_24[gate_key]["overlap_frames_per_scene"],
                ref_overlaps=agg_24[arm]["overlap_frames_per_scene"],
                cand_gaps_mm=agg_24[gate_key]["min_literal_gap_mm_per_scene"],
                ref_gaps_mm=agg_24[arm]["min_literal_gap_mm_per_scene"],
                scene_labels=all_labels,
                cand_h20=agg_24[gate_key]["bridge_h20_count"],
                ref_h20=agg_24[arm]["bridge_h20_count"],
                cand_h12_sec=agg_24[gate_key]["bridge_h12_query_seconds"],
                ref_h12_sec=agg_24[arm]["bridge_h12_query_seconds"],
                cand_h20_sec=agg_24[gate_key]["bridge_h20_query_seconds"],
                ref_h20_sec=agg_24[arm]["bridge_h20_query_seconds"],
                cand_bridge_sec=agg_24[gate_key]["bridge_wall_seconds"],
                ref_bridge_sec=agg_24[arm]["bridge_wall_seconds"],
                cand_up_sec=agg_24[gate_key]["upstream_planning_stage_seconds"],
                ref_up_sec=agg_24[arm]["upstream_planning_stage_seconds"],
                cand_qp_sec=agg_24[gate_key]["qp_wall_seconds"],
                ref_qp_sec=agg_24[arm]["qp_wall_seconds"],
                cand_el_sec=agg_24[gate_key]["elapsed_seconds"],
                ref_el_sec=agg_24[arm]["elapsed_seconds"],
            )
        if arm != pp_key:
            paired_arm_vs_pp[f"{arm}_vs_point_proj"] = common_eval.compare_paired_lists(
                cand_C=agg_24[arm]["capped_C_frames"],
                ref_C=agg_24[pp_key]["capped_C_frames"],
                cand_contacts=agg_24[arm]["contact_frames_per_scene"],
                ref_contacts=agg_24[pp_key]["contact_frames_per_scene"],
                cand_overlaps=agg_24[arm]["overlap_frames_per_scene"],
                ref_overlaps=agg_24[pp_key]["overlap_frames_per_scene"],
                cand_gaps_mm=agg_24[arm]["min_literal_gap_mm_per_scene"],
                ref_gaps_mm=agg_24[pp_key]["min_literal_gap_mm_per_scene"],
                scene_labels=all_labels,
                cand_h20=agg_24[arm]["bridge_h20_count"],
                ref_h20=agg_24[pp_key]["bridge_h20_count"],
                cand_h12_sec=agg_24[arm]["bridge_h12_query_seconds"],
                ref_h12_sec=agg_24[pp_key]["bridge_h12_query_seconds"],
                cand_h20_sec=agg_24[arm]["bridge_h20_query_seconds"],
                ref_h20_sec=agg_24[pp_key]["bridge_h20_query_seconds"],
                cand_bridge_sec=agg_24[arm]["bridge_wall_seconds"],
                ref_bridge_sec=agg_24[pp_key]["bridge_wall_seconds"],
                cand_up_sec=agg_24[arm]["upstream_planning_stage_seconds"],
                ref_up_sec=agg_24[pp_key]["upstream_planning_stage_seconds"],
                cand_qp_sec=agg_24[arm]["qp_wall_seconds"],
                ref_qp_sec=agg_24[pp_key]["qp_wall_seconds"],
                cand_el_sec=agg_24[arm]["elapsed_seconds"],
                ref_el_sec=agg_24[pp_key]["elapsed_seconds"],
            )

    summary = {
        "experiment": "sota_traditional_ablation_suite_v1",
        "locked_workspace_verified": True,
        "input_lock_verified": True,
        "sealed_reference_arms_source": "raw_npz" if has_sealed_npz else "shipped_csv_fallback",
        "raw_npz_paired_arms_verified": list(eval_arms),
        "paired_scene_walls_and_fault_tapes_exact_across_all_14_arms": paired_checks if has_sealed_npz else None,
        "paired_scene_walls_and_fault_tapes_exact_across_evaluated_raw_arms": paired_checks,
        "arms_order": list(ALL_14_ARMS),
        "aggregate_24_unseen_scenes": agg_24,
        "paired_v3_b_exit_base_vs_others": paired_gate_vs_other,
        "paired_arms_vs_point_proj": paired_arm_vs_pp,
        "per_batch": per_batch,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote 14-arm summary -> {SUMMARY_PATH}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--only-jobs", nargs="*")
    parser.add_argument("--worker", nargs=6, metavar=("RUN_NAME", "INDEX", "SCENE_SEED", "FAULT_SEED", "ARM_MODE", "GPU"))
    args = parser.parse_args()

    if args.lock_only:
        payload = write_input_lock()
        print(
            f"Locked sota_traditional_ablation_suite_v1 ({payload['workspace_locked_file_count']} workspace files, "
            f"{len(payload['schedule'])} scheduled jobs) -> {LOCK_PATH}",
            flush=True,
        )
        return

    if args.worker:
        rname, idx_s, s_seed_s, f_seed_s, arm_mode, gpu_s = args.worker
        verify_input_lock()
        run_suite_worker(
            run_name=rname,
            index=int(idx_s),
            scene_seed=int(s_seed_s),
            fault_seed=int(f_seed_s),
            arm_mode=arm_mode,
            gpu=int(gpu_s),
        )
        return

    if args.eval_only:
        evaluate_all_14_arms()
        return

    run_driver(only_jobs=args.only_jobs)
    if args.only_jobs is None:
        evaluate_all_14_arms()


if __name__ == "__main__":
    main()
