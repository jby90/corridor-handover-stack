"""Fixed simple-pulse falsifiers on the same five outcome-selected states."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import torch

from research.probabilistic_hold_reference_v1.run import read, write, load, digest
from research.continuous_temperature_reference_v1.native_counterfactual import native_case

HERE = Path(__file__).resolve().parent


def simple_command(data, method):
    command = data["nominal"].copy()
    if method in ("zero_faulty", "half_faulty"):
        command[~data["healthy"][0]] *= 0. if method == "zero_faulty" else .5
    else:
        gain = float(method.removeprefix("pair_repulsion_"))
        correction = np.zeros_like(command)
        for i in range(len(command)):
            for j in range(i + 1, len(command)):
                delta = data["positions"][i] - data["positions"][j]
                distance = float(np.linalg.norm(delta))
                if distance < 1e-12:
                    raise ValueError("Undefined pair axis")
                change = gain * max(.24 - distance, 0.) * delta / distance
                correction[i] += change; correction[j] -= change
        command = np.clip(command + correction, -1., 1.)
    return command.astype(np.float32)


def main():
    out = HERE / "native_mechanism_baselines"
    out.mkdir(exist_ok=False)
    cases = [r for r in read(HERE / "earlier_runs/results.json")["records"] if r["nontrivial_current_change"]]
    assert len(cases) == 5
    methods = ["zero_faulty", "half_faulty", "pair_repulsion_2", "pair_repulsion_4", "pair_repulsion_8"]
    files = list(HERE.glob("*.py")) + list(HERE.glob("*.md"))
    write(out / "source_lock.json", {str(p.relative_to(ROOT)): digest(p) for p in files})
    write(out / "config.json", dict(methods=methods, pair_threshold=.24, frames=25, states=[r["snapshot"] for r in cases],
        fixed_query_times_from_optimized_interventions=True, duplicate_third_arm_not_counted=True))
    records = []
    torch.set_num_threads(1)
    for method in methods:
        (out / method).mkdir()
        for record in cases:
            data = load(ROOT / record["source"]["path"])
            command = simple_command(data, method)
            destination = out / method / f"snapshot_{record['snapshot']:02d}"
            try:
                result = native_case(record, destination, first_command_override=command, intervention_label=method)
                assert np.array_equal(load(destination / "native.npz")["positions"][1], load(destination / "native.npz")["positions"][2])
                row = dict(method=method, snapshot=record["snapshot"], validation_passed=True,
                    contact_frames=result["arms"][1]["native_union_contact_frames"],
                    factual_contact_frames=result["arms"][0]["native_union_contact_frames"],
                    maximum_centroid_displacement_m=result["arms"][1]["maximum_centroid_displacement_from_factual_m"],
                    folder=str(destination.relative_to(ROOT)))
            except AssertionError:
                destination.mkdir(exist_ok=True)
                write(destination / "validation_failure.json", dict(validation_passed=False, traceback=traceback.format_exc()))
                row = dict(method=method, snapshot=record["snapshot"], validation_passed=False)
            records.append(row)
            write(out / "partial.json", dict(complete=False, records=records))
            print(row, flush=True)
    aggregates = {method: dict(validated=sum(r["validation_passed"] for r in records if r["method"] == method),
        contact_free=sum(r["validation_passed"] and r["contact_frames"] == 0 for r in records if r["method"] == method),
        contact_frames=sum(r.get("contact_frames", 0) for r in records if r["method"] == method)) for method in methods}
    write(out / "results.json", dict(complete=True, attempts=len(records), records=records, aggregates=aggregates,
        selected_interventions=5, independent_new_tasks=0, actual_actor_closed_loop_efficacy=False,
        theory_originality_established=False, objective_achieved=False))
    print(aggregates, flush=True)


if __name__ == "__main__":
    main()
