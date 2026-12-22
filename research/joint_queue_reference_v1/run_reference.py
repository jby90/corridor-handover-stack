"""Reuse standard queue projection in the full frozen controller on known contexts."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from dataclasses import replace, asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "density_causal_pilot_v1"))
import run_pilot
from tcfm_mappo import joint_queue_execution as execution
from tcfm_mappo.joint_queue_projection import JointQueueConfig
from tcfm_mappo.joint_queue_fastpath import fast_project_joint_queue_command

BASE_SCENARIO = run_pilot.DelayTubeSafetyScenario


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RecordingAdapter(execution.CausalJointQueueAdapter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.command_rows = []

    def __call__(self, intended):
        before = intended.detach().cpu().numpy().copy() if self.record else None
        result = super().__call__(intended)
        if self.record:
            self.command_rows.append(dict(before=before, after=intended.detach().cpu().numpy().copy()))
        return result


class QueueScenario(BASE_SCENARIO):
    def make_world(self, *args, **kwargs):
        world = super().make_world(*args, **kwargs)
        self.joint_adapter = RecordingAdapter(self, JointQueueConfig())
        self.heterogeneous_channel.apply = self.joint_adapter
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        if env_index is None and hasattr(self, "joint_adapter"):
            self.joint_adapter.trace = []
            self.joint_adapter.command_rows = []
            self.joint_adapter.record = True

    def configure_ablation_fork(self, mode):
        super().configure_ablation_fork(mode)
        self.joint_adapter.trace = []
        self.joint_adapter.command_rows = []
        self.joint_adapter.record = False


def check_pairing(left, right):
    with np.load(next(left.glob("task_preserving*.npz"))) as a, np.load(next(right.glob("task_preserving*.npz"))) as b:
        for key in run_pilot.PAIRING_KEYS:
            assert np.array_equal(a[key], b[key]), key
    with np.load(left / "execution.npz") as a, np.load(right / "execution.npz") as b:
        for key in ("gains", "delays", "held", "noise"):
            assert np.array_equal(a[key], b[key]), key


def main():
    protocol = run_pilot.read(HERE / "protocol.json")
    assert protocol["config"] == asdict(JointQueueConfig())
    primary = run_pilot.read(ROOT / "results/c3mr_contact_mitigation_final_protocol_v1/protocol.json")
    run_pilot.verify_protocol(primary)
    old_lock = run_pilot.read(ROOT / "results/joint_queue_full_regression_v1/runtime_lock.json")
    assert all(digest(ROOT / key) == value for key, value in old_lock["source_sha256"].items())
    old = run_pilot.read(ROOT / protocol["baseline_records"])
    shared = run_pilot.read(ROOT / "results/stronger_controls_test_v1/protocol.json")
    gains = shared["frozen_selection"]["selected"]["gains"]
    recovery = replace(run_pilot.RECOVERY, position_gain=float(gains[0]), slot_gain=float(gains[1]), damping=float(gains[2]))
    out = HERE / "runs"
    out.mkdir(exist_ok=False)
    files = [Path(__file__), HERE / "protocol.json", ROOT / protocol["baseline_records"]]
    files += [ROOT / key for key in old_lock["source_sha256"]]
    files += [ROOT / "research/density_causal_pilot_v1/run_pilot.py"]
    run_pilot.write(out / "source_lock.json", {str(p.relative_to(ROOT)): digest(p) for p in files})
    original_class, original_projection = run_pilot.DelayTubeSafetyScenario, execution.project_joint_queue_command
    original_maker = run_pilot.pilot.vmas.make_env
    captured = []

    def maker(*args, **kwargs):
        env = original_maker(*args, **kwargs)
        if isinstance(env.scenario, QueueScenario):
            captured.append(env)
        return env

    run_pilot.DelayTubeSafetyScenario = QueueScenario
    execution.project_joint_queue_command = fast_project_joint_queue_command
    run_pilot.pilot.vmas.make_env = maker
    records = []
    torch.set_num_threads(1)
    try:
        for index, case in enumerate(protocol["cases"]):
            baseline = next(r for r in old["records"] if r["method"] == "frozen_dasr"
                and r["split"] == case.get("original_split", case["split"])
                and r["case_index"] == case["case_index"])
            assert all(case[key] == baseline["case"][key] for key in ("actor", "scene_seed", "fault_seed"))
            folder = out / f"case{index}_{case['actor']}"
            spec = dict(actor=case["actor"], scene_seed=case["scene_seed"], fault_seed=case["fault_seed"],
                episodes=protocol["episodes_per_case"], horizon=protocol["horizon"], gate={"horizon": 8},
                planner={"maximum_rounds": 6, "soft_wall_seconds": 20.})
            captured.clear()
            summary = run_pilot.run("frozen_dasr", spec, primary, recovery, folder)
            assert len(captured) == 1
            scenario = captured[0].scenario
            adapter = scenario.joint_adapter
            assert adapter.record and len(adapter.command_rows) == protocol["horizon"]
            assert len(adapter.trace) == protocol["horizon"] * protocol["episodes_per_case"]
            arrays = {key: np.stack([r[key] for r in adapter.command_rows], axis=1) for key in ("before", "after")}
            with np.load(folder / "execution.npz") as data:
                assert np.array_equal(data["intended"], arrays["after"])
            np.savez_compressed(folder / "joint_command_trace.npz", **arrays)
            run_pilot.write(folder / "joint_projection.json", adapter.trace)
            check_pairing(ROOT / baseline["folder"], folder)
            records.append(dict(case=case, folder=str(folder.relative_to(ROOT)),
                baseline_folder=baseline["folder"], baseline_summary=baseline["summary"], summary=summary,
                pairing_verified=True, physical_projection_calls=len(adapter.trace),
                all_extra_command_edits_recorded=True, nested_forecasts_use_same_reference=True))
            run_pilot.write(out / "partial.json", dict(complete=False, records=records))
            print(dict(case=index, completed=summary["completed"], contacts=summary["contact_frames"],
                mean_steps=summary["mean_steps"]), flush=True)
        run_pilot.write(out / "results.json", dict(complete=True, records=records,
            full_episodes=32, unique_contexts=32, fresh_confirmatory_tasks=False,
            new_theory=False, objective_achieved=False))
    finally:
        run_pilot.DelayTubeSafetyScenario = original_class
        execution.project_joint_queue_command = original_projection
        run_pilot.pilot.vmas.make_env = original_maker


if __name__ == "__main__":
    main()
