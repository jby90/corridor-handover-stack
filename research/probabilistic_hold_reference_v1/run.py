"""Matched fixed-plane H4 development gate; never a full-task efficacy claim."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np

from research.probabilistic_hold_reference_v1.mixture import compile_rows
from research.probabilistic_hold_reference_v1.conic import solve
from research.robust_profile_reference_v1.optimization import Config, solve_local
from research.robust_profile_reference_v1.calibration import CalibratedForecast
from research.robust_profile_reference_v1.verification import verify_profile
from research.causal_wall_schedule_reference_v1.model import FrozenWallEnvelope

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with np.load(path) as data:
        return {k: v.copy() for k, v in data.items()}


def interval_reference(data, horizon=4):
    model = CalibratedForecast(data["lower"], data["upper"], data["force_lower"], data["force_upper"],
        list(zip(data["history_lower"], data["history_upper"])), int(data["frame"]), healthy=data["healthy"])
    walls = [dict(centers=c, angles=a, width=float(w), length=float(l)) for c, a, w, l in
        zip(data["wall_centers"], data["wall_angles"], data["wall_widths"], data["wall_lengths"])]
    family = FrozenWallEnvelope(data["wall_center_error"], data["wall_angle_error"], data["wall_shape_error"])
    nominal_profile = np.repeat(data["nominal"][None], horizon, axis=0)
    config = Config(horizon=horizon, sqp_iterations=1)
    # Same nominal profile generates the fixed support planes in both methods.
    candidate, diagnostic = solve_local(data["positions"], data["velocities"], model, data["nominal"], nominal_profile,
        walls, family, data["masses"], data["drags"], padding=1 / 150, config=config)
    valid = False
    if candidate is not None:
        candidate = np.clip(candidate, -1, 1).astype(np.float32).astype(float)
        checked = verify_profile(data["positions"], data["velocities"], model, candidate, walls, family,
            data["masses"], data["drags"], padding=1 / 150, clearance=.002, tolerance=2e-5)
        valid = checked["valid"]
        diagnostic.update(verified=valid, nonlinear_minimum_margin=checked["minimum_margin"])
    return candidate, dict(diagnostic, verified=bool(valid), fixed_plane_reference=nominal_profile.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = HERE / ("smoke" if args.smoke else "runs")
    out.mkdir(exist_ok=False)
    manifest = read(HERE / "snapshot_manifest.json")
    for key, expected in manifest["sha256"].items():
        assert digest(ROOT / key) == expected, key
    wall_prediction = HERE.parent / "causal_wall_schedule_reference_v1/runs/predictions.npz"
    assert digest(wall_prediction) == manifest["source_wall_prediction_sha256"]
    files = list(HERE.glob("*.py")) + list(HERE.glob("*.md"))
    write(out / "source_lock.json", {str(p.relative_to(ROOT)): digest(p) for p in files})
    write(out / "config.json", dict(horizon=4, conditional_plan_risk=.01, clearance=.002, unit=.01,
        sigma_upper=.04, hold_probability_upper=.15, same_fixed_planes=True, smoke=args.smoke,
        interval_config=asdict(Config(horizon=4, sqp_iterations=1)), original_goal_achieved=False))
    records, begin = [], time.perf_counter()
    try:
        for index in range(1 if args.smoke else 16):
            data = load(HERE / f"snapshots/snapshot_{index:02d}.npz")
            rows, meta = compile_rows(data, horizon=4)
            command, diagnostic = solve(rows, meta, data["nominal"])
            interval, comparison = interval_reference(data)
            record = dict(snapshot=index, source=manifest["inherited_snapshot_metadata"][index],
                probability=diagnostic, interval=comparison, probabilistic_accepted=command is not None,
                probabilistic_changes_current=command is not None and float(np.max(np.abs(command[0] - data["nominal"]))) > 1e-5,
                actual_closed_loop_effect_measured=False)
            np.savez_compressed(out / f"profiles_{index:02d}.npz", probability=command if command is not None else np.empty(0),
                interval=interval if interval is not None else np.empty(0))
            records.append(record)
            write(out / "partial.json", dict(complete=False, records=records))
            print(json.dumps(dict(snapshot=index, probability_status=diagnostic["status"], probability_accepted=command is not None,
                first_change=diagnostic.get("first_command_change"), probability_upper=diagnostic.get("postcheck", {}).get("probability_upper"),
                interval_verified=comparison["verified"], interval_slack=comparison.get("local_minimum_shared_slack"),
                seconds=diagnostic["seconds"])), flush=True)
        result = dict(complete=True, snapshots=len(records), records=records,
            probabilistic_accepted=sum(r["probabilistic_accepted"] for r in records),
            probabilistic_current_changes=sum(r["probabilistic_changes_current"] for r in records),
            interval_verified=sum(r["interval"]["verified"] for r in records), seconds=time.perf_counter() - begin,
            new_efficacy_rollouts=0, new_confirmatory_scenes=0, smoke_only=args.smoke,
            theory_originality_established=False, objective_achieved=False)
        write(out / "results.json", result)
    except Exception:
        import traceback
        write(out / "failure.json", dict(complete=False, traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
