"""Independent endpoint/substep counts, command edits and paired task metrics."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(HERE.parent / "joint_queue_reference_v1")]
from evaluate_reference import metrics, read, digest
from run_reference import check_pairing


def main():
    destination = HERE / "evaluation.json"
    if destination.exists():
        raise FileExistsError(destination)
    raw = read(HERE / "runs/results.json")
    assert raw["complete"] and len(raw["records"]) == 9
    for k, v in read(HERE / "runs/source_lock.json").items():
        assert digest(ROOT / k) == v, k
    assert read(HERE / "runs/runtime_config.json")["command_trust"] == 2.
    torch.set_num_threads(1)
    records = []
    for source in raw["records"]:
        folder = ROOT / source["folder"]
        check_pairing(ROOT / source["paired_historical_folder"], folder)
        endpoint, active = metrics(folder)
        for k, v in endpoint.items():
            assert source["summary"][k] == v, k
        with np.load(next(folder.glob("task_preserving*.npz"))) as data, np.load(folder / "execution.npz") as channel:
            done = data["complete"].any(1)
            initial = data["initial_contacts"].copy()
            archived_endpoint = data["contact"].copy()
            assert np.array_equal(data["applied_force"], channel["delivered"])
            effort = ((data["applied_force"] ** 2).sum((2, 3)) * active).sum(1) * .1
            shape = (data["exact_error"] * active).sum(1) / active.sum(1)
            travel = (np.linalg.norm(np.diff(data["positions"], axis=1), axis=-1).sum(-1) * active).sum(1)
        with np.load(folder / "native_substeps.npz") as native:
            assert np.array_equal(native["active"], active)
            assert np.array_equal(native["endpoint"], archived_endpoint)
            union = ((native["contact"] > 0).any(-1) | (native["endpoint"] > 0)) & active
            magnitude = native["force_magnitude"]
            landmark_count = (magnitude.shape[-1] - 10) // 5
            assert 10 + 5 * landmark_count == magnitude.shape[-1] and landmark_count >= 4
            wall_indices = [10 + i * landmark_count + j for i in range(5) for j in range(4)]
            marker_indices = [10 + i * landmark_count + j for i in range(5) for j in range(4, landmark_count)]
            if marker_indices:
                assert not magnitude[:, :, :, marker_indices].any()
            pair = (magnitude[:, :, :, :10] > 1e-6).any((2, 3)) & active
            wall = (magnitude[:, :, :, wall_indices] > 1e-6).any((2, 3)) & active
            head = (native["contact"][:, :, 0] > 0) & active
            assert not (union & ~active).any()
        substep = dict(substep_union_frames=int(union.sum()), substep_union_contact_episodes=int(union.any(1).sum()),
            substep_union_safe_success=int((done & ~union.any(1) & (initial == 0)).sum()))
        for k, v in substep.items():
            assert source["substeps"][k] == v, k
        with np.load(folder / "joint_command_trace.npz") as commands, np.load(folder / "execution.npz") as channel:
            assert np.array_equal(commands["after"], channel["intended"])
            assert np.abs(commands["after"]).max() <= 1.
            delta = commands["after"] - commands["before"]
            edit = ((delta ** 2).sum((2, 3)) * active).sum(1) * .1
        trace = read(folder / "joint_projection.json")
        assert len(trace) == 600 * 48 and [t["episode"] for t in trace] == list(range(48)) * 600
        selected = [t for i, t in enumerate(trace) if active[t["episode"], i // 48]]
        if not source["method"].startswith("endpoint"):
            assert all(t["checked_time_samples"] == 32 for t in selected)
        assert all(t["candidate_min_margin_m"] >= .002 - 2e-5 for t in selected if t["accepted"])
        safe = done & ~union.any(1) & (initial == 0)
        records.append(dict(actor=source["actor"], method=source["method"], endpoint=endpoint, **substep,
            pair_force_frames=int(pair.sum()), wall_force_frames=int(wall.sum()), native_head_overlap_frames=int(head.sum()),
            per_episode_union_frames=union.sum(1).tolist(), per_episode_union_safe=safe.tolist(),
            delivered_force_squared_integral_mean=float(effort.mean()),
            mean_active_exact_shape_error=float(shape.mean()), summed_robot_path_length_mean=float(travel.mean()),
            postcbf_filter_squared_edit_integral_mean=float(edit.mean()),
            filter_edit_metric_excludes_DASR_CMR_and_compensation=True,
            reason_counts=dict(Counter(t["reason"] for t in selected)),
            active_already_overlapping_head_reports=sum(t.get("current_head_already_overlapping", False) for t in selected),
            root_policy_calls=source["root_policy_calls"],
            force_recording_landmarks=landmark_count, noncolliding_marker_forces_all_zero=True,
            seconds_including_load_and_native_audit=source["seconds_including_load_and_native_audit"]))
    methods = []
    for name in ("endpoint_full_noDASR", "substep_jump_full_noDASR", "substep_jump_full_DASR"):
        rows = [r for r in records if r["method"] == name]
        assert len(rows) == 3
        methods.append(dict(method=name, actor_scene_rows=144, unique_shared_scenes=48,
            completed=sum(r["endpoint"]["completed"] for r in rows),
            endpoint_frames=sum(r["endpoint"]["contact_frames"] for r in rows),
            **{k: sum(r[k] for r in rows) for k in ("substep_union_frames", "substep_union_contact_episodes",
                "substep_union_safe_success", "pair_force_frames", "wall_force_frames", "native_head_overlap_frames")},
            mean_steps=float(np.mean([r["endpoint"]["mean_steps"] for r in rows])),
            **{k: float(np.mean([r[k] for r in rows])) for k in ("delivered_force_squared_integral_mean",
                "mean_active_exact_shape_error", "summed_robot_path_length_mean", "postcbf_filter_squared_edit_integral_mean")}))
    result = dict(complete=True, new_full_rollouts=432, unique_reused_scene_clusters=48, actor_conditions=3,
        records=records, aggregates=methods, full_physical_box_preserved=True, safe_backup_implemented=False,
        point_gain_delay_only=True, native_substep_metric_not_continuous_time=True,
        no_extra_force_telemetry=True, fresh_confirmatory=False, no_new_significance_test=True,
        theoretical_originality=False, objective_achieved=False)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(methods), flush=True)


if __name__ == "__main__":
    main()
