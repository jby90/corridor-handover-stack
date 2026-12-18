"""Read-only event audit; privileged channel logs never enter a controller."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "research/continuation_preflight_v1")]
from native_contact_monitor import NativeContactMonitor


def main():
    output = HERE / "contact_diagnosis.json"
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    raw = json.loads((HERE / "runs/results.json").read_text())
    result = []
    for record in raw["records"]:
        folder = ROOT / record["folder"]
        trace = json.loads((folder / "joint_projection.json").read_text())
        with np.load(folder / "native_substeps.npz") as data:
            union = ((data["contact"] > 0).any(-1) | (data["endpoint"] > 0)) & data["active"]
            indices = np.argwhere(union)
            positions = data["positions"][indices[:, 0], indices[:, 1], 0]
            head = data["contact"][indices[:, 0], indices[:, 1], 0] > 0
            endpoint = data["endpoint"][indices[:, 0], indices[:, 1]] > 0
            magnitudes = data["force_magnitude"][indices[:, 0], indices[:, 1]]
            landmark_count = (magnitudes.shape[-1] - 10) // 5
        if len(indices) == 0:
            result.append(dict(actor=record["actor"], method=record["method"], events=[]))
            continue
        assert (indices[:, 1] > 0).all(), "No fabricated previous state for time zero"
        with np.load(next(folder.glob("task_preserving*.npz"))) as task:
            e, t = indices.T
            previous_overlap = NativeContactMonitor(len(indices), device="cuda").count(
                positions, task["corridor_center_trace"][e, t - 1],
                task["corridor_direction_trace"][e, t - 1], task["corridor_width"][e, t - 1]
            ).cpu().numpy() > 0
        events = []
        with np.load(folder / "execution.npz") as channel:
            for k, (episode, step) in enumerate(indices):
                e, t = int(episode), int(step)
                rows = []
                # The contact head precedes this frame's command. Keep preceding
                # decisions separate; temporal association is not causation.
                for s in range(max(0, t - 3), t + 1):
                    d = trace[s * 48 + e]
                    g = np.asarray(d["estimated_gains"])
                    delay = np.asarray(d["estimated_delays_steps"], dtype=int)
                    predicted = np.zeros((5, 2))
                    for robot in range(5):
                        source = s - delay[robot]
                        if source >= 0:
                            predicted[robot] = g[robot] * channel["intended"][e, source, robot]
                    predicted = np.clip(predicted, -1., 1.)
                    true_g, true_d = channel["gains"][e, s], channel["delays"][e, s]
                    rows.append(dict(step=s, reason=d["reason"], accepted=d["accepted"],
                        predicted_min_margin_m=d["candidate_min_margin_m"] if d["accepted"] else d["baseline_min_margin_m"],
                        max_gain_error=float(np.abs(true_g - g).max()),
                        delay_mismatch_robots=np.flatnonzero(true_d != delay).tolist(),
                        held_robots=np.flatnonzero(channel["held"][e, s]).tolist(),
                        max_abs_noise=float(np.abs(channel["noise"][e, s]).max()),
                        delivered_vs_point_prediction_max_abs=float(np.abs(channel["delivered"][e, s] - predicted).max())))
                force_indices = np.flatnonzero((magnitudes[k] > 1e-6).any(0)).tolist()
                events.append(dict(episode=e, step=t, head_overlap=bool(head[k]), endpoint_overlap=bool(endpoint[k]),
                    same_positions_overlap_under_previous_wall_pose=bool(previous_overlap[k]),
                    head_overlap_toggled_by_wall_update=bool(head[k] and not previous_overlap[k]),
                    force_pair_indices=force_indices, force_landmark_stride=landmark_count,
                    preceding_decisions_and_current=rows))
        result.append(dict(actor=record["actor"], method=record["method"], events=events))
    summary = [dict(actor=r["actor"], method=r["method"], frames=len(r["events"]),
        head_frames=sum(x["head_overlap"] for x in r["events"]),
        wall_update_toggles=sum(x["head_overlap_toggled_by_wall_update"] for x in r["events"]),
        preceding_failure_frames=sum(x["preceding_decisions_and_current"][-2]["reason"] == "local_qp_not_solved"
                                     for x in r["events"])) for r in result]
    output.write_text(json.dumps(dict(complete=True, read_only=True, new_efficacy_rollouts=0,
        interpretation="Event associations only: no counterfactual causal attribution, inevitability or theory claim.",
        summary=summary, records=result), indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
