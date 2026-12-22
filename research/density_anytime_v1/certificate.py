"""Complete union certificate with optional, monotonically tighter row bounds."""
import time
import numpy as np
from scipy.optimize import minimize_scalar
from gradient import MixedRow, base


def valid(records, budget, violation):
    random = [r["upper_probability"] for r in records if not r["deterministic"]]
    hard = [r["margin"] for r in records if r["deterministic"]]
    return bool(np.isfinite(violation) and violation <= 1e-10
        and all(np.isfinite(v) and v >= -1e-10 for v in hard)
        and all(np.isfinite(v) and 0 <= v <= 1 for v in random)
        and sum(random) <= budget)


def certify(rows, labels, command, radii, budget=.008/600):
    start = time.perf_counter()
    if len(rows) != len(labels):
        raise ValueError("Every constraint must have a label")
    command = np.asarray(command)
    violation = float(np.max(np.abs(command) + np.asarray(radii) - 1))
    records = []

    def bound(oracle):
        fit = minimize_scalar(lambda z: oracle.log_bound(command, np.exp(z)),
            bounds=(-2., 14.), method="bounded")
        if not np.isfinite(fit.fun):
            raise FloatingPointError("Nonfinite bound cannot certify a candidate")
        return float(np.exp(min(float(fit.fun), 0.))), float(np.exp(fit.x))

    for index, (row, label) in enumerate(zip(rows, labels)):
        record = dict(row=index, **label, deterministic=bool(row.deterministic))
        if row.deterministic:
            record["margin"] = float(row.base + np.sum(row.direct * command))
        else:
            upper, theta = bound(MixedRow(row, False))
            record.update(method="original", theta=theta, upper_probability=upper)
        records.append(record)
    initial = sum(r["upper_probability"] for r in records if not r["deterministic"])
    refined = []
    order = sorted((i for i, r in enumerate(records) if not r["deterministic"]),
        key=lambda i: records[i]["upper_probability"], reverse=True)
    # Unrefined rows retain their valid original bounds, never a zero placeholder.
    if all(r["margin"] >= -1e-10 for r in records if r["deterministic"]) and violation <= 1e-10:
        for index in order:
            if valid(records, budget, violation):
                break
            upper, theta = bound(base.DensityRow(rows[index], backend="dp"))
            record = records[index]
            if upper < record["upper_probability"]:
                record.update(method="density", theta=theta, upper_probability=upper)
            refined.append(index)
    risk = sum(r["upper_probability"] for r in records if not r["deterministic"])
    return dict(accepted=valid(records, budget, violation), certificate=records,
        risk_upper=risk, initial_original_upper=initial, budget=budget,
        minimum_hard_margin=min((r["margin"] for r in records if r["deterministic"]), default=0.),
        max_input_violation=violation, density_refined_rows=refined,
        certificate_seconds=time.perf_counter()-start)
