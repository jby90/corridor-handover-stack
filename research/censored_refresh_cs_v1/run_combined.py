"""Combine the two independently tested changes without changing risk budget."""

import copy
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "risk_memory_v1"), str(HERE.parent / "hold_memory_support_v1")]
from risk_projection import project_risk
from run_adaptive_probe import gain_breakpoints
import numpy as np


def state_with_cs(state, observed):
    updated = copy.deepcopy(state)
    for robot, obs in zip(updated["robots"], observed["robots"]):
        if obs["healthy_only_after_budget"]:
            robot.update(gains=[1.], delays=[0], noise=0., max_holds=0)
        else:
            lo, hi = min(m["lower"] for m in obs["modes"]), max(m["upper"] for m in obs["modes"])
            delays = {m["delay"] for m in obs["modes"]}
            if obs["healthy_possible"]:
                lo, hi = min(lo, 1.), max(hi, 1.)
                delays.add(0)
            robot.update(gains=gain_breakpoints(lo, hi, np.asarray(robot["history"]), robot["noise"]), delays=sorted(delays))
    return updated


def main():
    out = HERE / "combined"
    out.mkdir(exist_ok=False)
    inputs = [HERE / "snapshots/cases.json", HERE.parent / "risk_memory_v1/states.json"]
    sources = list(HERE.glob("*.py"))+list((HERE.parent / "risk_memory_v1").glob("*.py"))+inputs
    (out / "runtime_lock.json").write_text(json.dumps({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, indent=2), encoding="utf-8")
    observations = json.loads(inputs[0].read_text(encoding="utf-8"))
    data = json.loads(inputs[1].read_text(encoding="utf-8"))
    calibration = dict(data["calibration"])
    calibration["noise_union_bound"] += .002  # Reserve CS coverage risk in addition to the old noise event.
    rows = []
    for state, observed in zip(data["rows"], observations):
        assert all(state[k] == observed[k] for k in ("actor", "episode", "lead", "step"))
        updated = state_with_cs(state, observed["observer"])
        row = {k: state[k] for k in ("actor", "episode", "lead", "step")}
        row["result"] = project_risk(updated, calibration)
        rows.append(row)
        print(f"{row['actor']} ep{row['episode']} lead{row['lead']}: {row['result']['accepted']} {row['result']['status']}", flush=True)
        (out / "cases_partial.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    summary = dict(cases=len(rows), accepted=sum(r["result"]["accepted"] for r in rows), complete=True)
    for name, value in (("cases.json", rows), ("summary.json", summary)):
        (out / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
