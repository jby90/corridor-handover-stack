"""Matched cold-start original versus density certificates on the entire archive."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent/"density_anytime_v1"), str(HERE.parent/"density_speed_v1"),
    str(HERE.parent/"cooperative_feedback_v1"), str(ROOT/"src")]
from accelerate import installed, kernel
from gradient import MixedRow
from model import make_rows
sys.path.insert(0, str(HERE.parent/"censored_refresh_cs_v1"))
from run_combined import state_with_cs
from certificate import valid
import risk_projection


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def original_certificate(rows, labels, command, radii):
    start = time.perf_counter()
    assert len(rows) == len(labels)
    records = []
    for i, (row, label) in enumerate(zip(rows, labels)):
        record = dict(row=i, **label, deterministic=bool(row.deterministic))
        if row.deterministic:
            record["margin"] = float(row.base+np.sum(row.direct*command))
        else:
            oracle = MixedRow(row, False)
            fit = minimize_scalar(lambda z: oracle.log_bound(command, np.exp(z)),
                bounds=(-2., 14.), method="bounded")
            if not np.isfinite(fit.fun):
                raise FloatingPointError("Nonfinite original bound")
            record.update(method="original", theta=float(np.exp(fit.x)),
                upper_probability=float(np.exp(min(float(fit.fun), 0.))))
        records.append(record)
    risk = sum(r["upper_probability"] for r in records if not r["deterministic"])
    violation = float(np.max(np.abs(command)+np.asarray(radii)-1))
    return dict(accepted=valid(records, .008/600, violation), certificate=records,
        risk_upper=risk, initial_original_upper=risk, budget=.008/600,
        minimum_hard_margin=min((r["margin"] for r in records if r["deterministic"]), default=0.),
        max_input_violation=violation, density_refined_rows=[], certificate_seconds=time.perf_counter()-start)


def planner(original):
    path = HERE.parent/"density_anytime_v1/planner_anytime.py"
    spec = importlib.util.spec_from_file_location("panel_original" if original else "panel_density", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if original:
        module.MixedRow = lambda row, use_density: MixedRow(row, False)
        module.certify = original_certificate
    return module


def main():
    out = HERE/"panel"
    out.mkdir(exist_ok=False)
    protocol = read(HERE/"protocol.json")
    states_path = HERE.parent/"risk_memory_v1/states.json"
    observations_path = HERE.parent/"censored_refresh_cs_v1/snapshots/cases.json"
    states = read(states_path)["rows"]
    observations = read(observations_path)
    assert len(states) == len(observations) == 21
    paths = [states_path, observations_path, HERE/"protocol.json", HERE/"run_panel.py",
        HERE.parent/"density_anytime_v1/planner_anytime.py", HERE.parent/"density_anytime_v1/certificate.py",
        HERE.parent/"density_gradient_v1/gradient.py", HERE.parent/"density_hold_risk_v1/oracle.py",
        HERE.parent/"cooperative_feedback_v1/model.py", HERE.parent/"cooperative_feedback_v1/renewal.py",
        HERE.parent/"cooperative_feedback_v1/solve.py", HERE.parent/"cooperative_temperature_v1/run_challenge.py",
        HERE.parent/"censored_refresh_cs_v1/run_combined.py", HERE.parent/"density_speed_v1/accelerate.py",
        HERE.parent/"density_speed_v1/kernels.py", HERE.parent/"density_speed_v1/dependency_manifest.json"]
    write(out/"source_lock.json", {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    plans = {"original_anytime": planner(True), "density_anytime": planner(False)}
    def forbidden(*args, **kwargs):
        raise AssertionError("No enumeration in either panel arm")
    risk_projection.paths = forbidden
    with installed():
        warm = state_with_cs(states[0], observations[0]["observer"])
        rows, _ = make_rows(warm, "self_feedback", backend="dp")
        i, law = next(r for r in rows if r.sources).sources[0]
        kernel(law, np.asarray(warm["reference"])[:, i], 100., np.array([5000., -1e5]),
            min(law.robot.gains), law.robot.delays[0], .15, True)
        records = []
        for index, (state, obs) in enumerate(zip(states, observations)):
            keys = {k: state[k] for k in ("actor", "episode", "lead", "step")}
            assert all(obs[k] == v for k, v in keys.items())
            updated = state_with_cs(state, obs["observer"])
            record = dict(index=index, **keys, arms={})
            order = protocol["arms"] if index % 2 == 0 else list(reversed(protocol["arms"]))
            for arm in order:
                print(f"Panel {index+1}/21 {keys} {arm}", flush=True)
                result = plans[arm].plan(updated, rounds=protocol["max_rounds"],
                    per_case_seconds=protocol["soft_wall_seconds"])
                result["certificate_family"] = "original_only" if arm == "original_anytime" else "rowwise_best_original_density"
                record["arms"][arm] = result
                write(out/"partial.json", records+[record])
                print(f"Outcome {arm}: accepted={result['accepted']} risk={result.get('risk_upper')} "
                    f"rounds={len(result['history'])} seconds={result['seconds']:.3f}", flush=True)
            records.append(record)
    summary = dict(complete=True, cases=len(records), underlying_tasks=7, actors=2,
        accepted={a: sum(r["arms"][a]["accepted"] for r in records) for a in protocol["arms"]},
        density_only=[r["index"] for r in records if r["arms"]["density_anytime"]["accepted"] and not r["arms"]["original_anytime"]["accepted"]],
        original_only=[r["index"] for r in records if r["arms"]["original_anytime"]["accepted"] and not r["arms"]["density_anytime"]["accepted"]],
        scope=protocol["scope"], limits=protocol["limits"])
    write(out/"cases.json", records)
    write(out/"summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
