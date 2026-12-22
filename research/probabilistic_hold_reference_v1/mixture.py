"""Standard correlated Gaussian/hold row bounds with constant gain vertices."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import logsumexp, ndtr

from research.substep_jump_reference_v1.projection import lifted_free_motion, lifted_walls
from research.robust_profile_reference_v1.verification import geometry_margin
from tcfm_mappo.joint_queue_projection import box_support


@dataclass
class Row:
    offset: np.ndarray  # Gain vertices x hold components.
    slope: np.ndarray   # Gain vertices x hold components x commands.
    variance: np.ndarray
    log_weight: np.ndarray
    label: dict


def pattern_model(length, hold_upper=.15, healthy=False):
    if not 0 <= hold_upper <= 1:
        raise ValueError("Invalid hold probability bound")
    patterns = np.zeros((1, length), int) if healthy else np.array(list(product((0, 1), repeat=length)), int)
    latest = np.full_like(patterns, -1)
    log_weight = np.zeros(len(patterns))
    for j, pattern in enumerate(patterns):
        last = -1
        for t, held in enumerate(pattern):
            if not held:
                last = t
            latest[j, t] = last
        if not healthy:
            count = int(pattern.sum())
            p = min(hold_upper, count / length)
            if count and p == 0:
                log_weight[j] = -np.inf
            else:
                log_weight[j] = (count * np.log(p) if count else 0.)
                log_weight[j] += (length - count) * np.log1p(-p) if count < length else 0.
    keep = np.isfinite(log_weight)
    return patterns[keep], latest[keep], log_weight[keep]


def source_coefficients(weights, latest, robot, direction, data, delay, dimensions):
    count, length = latest.shape
    n = len(data["positions"])
    previous = np.sum(weights[None] * (latest < 0), -1)
    refresh = np.stack([np.sum(weights[None] * (latest == t), -1) for t in range(length)], -1)
    slope = np.zeros((count, dimensions))
    offset = np.zeros(count)
    history = data["history_lower"]
    if not np.array_equal(history, data["history_upper"]):
        raise ValueError("Past transmitted command must be known")
    for fresh in range(length):
        source = fresh - delay
        if source >= 0:
            slope[:, (source * n + robot) * 2:(source * n + robot) * 2 + 2] += refresh[:, fresh, None] * direction
        else:
            index = len(history) + source
            command = history[index, 0, robot] if index >= 0 else np.zeros(2)
            offset += refresh[:, fresh] * (direction @ command)
    lower, upper = data["force_lower"][0, robot], data["force_upper"][0, robot]
    initial = previous * (direction @ ((lower + upper) / 2) - np.abs(direction) @ ((upper - lower) / 2))
    variance = (refresh ** 2).sum(-1) * (direction @ direction)
    return offset, slope, initial, variance


def joint_gain_vertices(data):
    valid = data["lower"] <= data["upper"]
    delay_modes = valid.any(-1)[0]
    if not (delay_modes.sum(-1) == 1).all():
        raise ValueError("Reference currently requires single retained delay per robot")
    if int(data["healthy"].sum()) != len(data["positions"]) - 2:
        raise ValueError("Reference requires causally identified nominal roles")
    low = np.nanmin(np.where(valid, data["lower"], np.nan), (-1, -2))[0]
    high = np.nanmax(np.where(valid, data["upper"], np.nan), (-1, -2))[0]
    options = [np.unique([lo, hi]) for lo, hi in zip(low, high)]
    gains = np.array(list(product(*options)))
    return gains, delay_modes.argmax(-1), low, high


def compile_rows(data, *, horizon=4, dt=.1, substeps=3, radius=.07, padding=1 / 150,
                 clearance=.002, sigma=.04, hold_upper=.15):
    n, dimensions = len(data["positions"]), horizon * len(data["positions"]) * 2
    if min(horizon, dt, substeps) <= 0 or sigma < 0:
        raise ValueError("Invalid probabilistic model settings")
    gains, delays, gain_low, gain_high = joint_gain_vertices(data)
    # Deterministic actual-force/speed bound excludes coordinate projection here.
    pbound = np.abs(data["positions"]) + horizon * dt * .8
    if pbound.max() >= 3. - 1e-5:
        raise ValueError("Coordinate-projection exclusion not established")
    if np.max((1 - data["drags"]) * .8 + dt * np.sqrt(2) / data["masses"]) >= .8:
        raise ValueError("Free-flight no-speed-projection contract not established")
    base, jac, _, _ = lifted_free_motion(data["positions"], data["velocities"], [], np.ones(n), np.zeros(n, int),
        data["masses"], data["drags"], dt=dt, substeps=substeps, horizon=horizon)
    reference = np.repeat(data["nominal"][None], horizon, axis=0).reshape(-1)
    history = [c[0] for c in data["history_lower"]]
    center, center_jac, _, _ = lifted_free_motion(data["positions"], data["velocities"], history, gains.mean(0), delays,
        data["masses"], data["drags"], dt=dt, substeps=substeps, horizon=horizon)
    points = center + np.einsum("snad,d->sna", center_jac, reference)
    walls = [dict(centers=c, angles=a, width=float(w), length=float(l)) for c, a, w, l in
             zip(data["wall_centers"], data["wall_angles"], data["wall_widths"], data["wall_lengths"])]
    current = [dict(w, centers=w["centers"][:1], angles=w["angles"][:1]) for w in walls]
    head = geometry_margin(data["positions"][None], data["positions"][None], current, radius, padding, np.zeros((1, 4)))
    if head.min() <= 1e-5:
        raise ValueError("Current native head is not clear")
    expanded = lifted_walls(walls, horizon, substeps)
    wall_offsets = np.array([k + (s == substeps) for k in range(horizon) for s in range(substeps + 1)])
    rows = []

    def add(sample, participants, value, label):
        length = sample // (substeps + 1) + 1
        parts = []
        physical_excursion = 0.
        weighted = []
        for robot, normal in participants:
            weights = np.array([jac[sample, robot, 0, (t * n + robot) * 2] for t in range(length)])
            if (weights < -1e-12).any():
                raise ValueError("Positive physical force kernel required")
            physical_excursion += float(weights.sum() * np.abs(normal).sum())
            weighted.append((robot, normal, weights))
        hard_margin = float(value - physical_excursion)
        if hard_margin >= 0:
            rows.append(Row(np.full((len(gains), 1), hard_margin), np.zeros((len(gains), 1, dimensions)),
                np.zeros(1), np.zeros(1), dict(sample=sample, all_bounded_forces_margin=hard_margin, **label)))
            return
        for robot, normal, weights in weighted:
            healthy = bool(data["healthy"][0, robot])
            _, latest, logw = pattern_model(length, hold_upper, healthy)
            off, slope, initial, var = source_coefficients(weights, latest, robot, normal, data, int(delays[robot]), dimensions)
            if healthy:
                var[:] = 0.
            else:
                var *= sigma ** 2
            parts.append((robot, off, slope, initial, var, logw))
        combinations = list(product(*[range(len(p[-1])) for p in parts]))
        offsets = np.full((len(gains), len(combinations)), value)
        slopes = np.zeros((len(gains), len(combinations), dimensions))
        variances, log_weights = np.zeros(len(combinations)), np.zeros(len(combinations))
        for component, indices in enumerate(combinations):
            for part, index in zip(parts, indices):
                robot, off, slope, initial, var, logw = part
                offsets[:, component] += gains[:, robot] * off[index] + initial[index]
                slopes[:, component] += gains[:, robot, None] * slope[index]
                variances[component] += var[index]
                log_weights[component] += logw[index]
        rows.append(Row(offsets, slopes, variances, log_weights,
            dict(sample=sample, all_bounded_forces_margin=hard_margin, **label)))

    for sample in range(len(base)):
        for i in range(n):
            for j in range(i + 1, n):
                # The endpoint/jump-head pair event is identical, count it once.
                if sample % (substeps + 1) == substeps:
                    continue
                delta = points[sample, i] - points[sample, j]
                if np.linalg.norm(delta) < 1e-10:
                    delta = data["positions"][i] - data["positions"][j]
                normal = delta / np.linalg.norm(delta)
                value = normal @ (base[sample, i] - base[sample, j]) - 2 * radius - clearance
                add(sample, [(i, normal), (j, -normal)], value,
                    dict(kind="pair", first=i, second=j, normal=normal.tolist(), threshold=2 * radius + clearance))
            for w, wall in enumerate(expanded):
                if wall["width"] > 0:
                    normal, point, _ = box_support(points[sample, i], wall["centers"][sample], wall["angles"][sample], wall["length"], wall["width"])
                else:
                    tangent = np.array([np.cos(wall["angles"][sample]), np.sin(wall["angles"][sample])])
                    point = wall["centers"][sample] + np.clip((points[sample, i] - wall["centers"][sample]) @ tangent,
                        -wall["length"] / 2, wall["length"] / 2) * tangent
                    delta = points[sample, i] - point
                    normal = delta / max(np.linalg.norm(delta), 1e-12)
                error = data["wall_shape_error"][wall_offsets[sample]] if w < 2 else 0.
                value = normal @ (base[sample, i] - point) - radius - padding - clearance - error
                add(sample, [(i, normal)], value,
                    dict(kind="wall", first=i, second=w, normal=normal.tolist(), point=point.tolist(),
                         threshold=radius + padding + clearance + error))
    faulty = ~data["healthy"][0]
    clipping = min(1., float(np.sum(4 * horizon * ndtr(-(1 - gain_high[faulty]) / sigma)))) if sigma else 0.
    return rows, dict(gain_vertices=gains, delays=delays, clipping_probability_upper=clipping,
        fixed_plane_rows=len(rows), horizon=horizon, dimensions=dimensions,
        current_head_required_clear=True, no_recursive_safety_claim=True)


def numerical_check(rows, profile, reciprocal_temperature, *, unit=.01):
    command = np.asarray(profile, dtype=np.float32).astype(float).reshape(-1)
    deterministic_margin, terms = [], []
    for row in rows:
        if row.label["all_bounded_forces_margin"] >= 0:
            deterministic_margin.append(row.label["all_bounded_forces_margin"])
            continue
        mean = row.offset + np.einsum("gkd,d->gk", row.slope, command)
        if len(row.variance) == 1 and not row.variance.any():
            deterministic_margin.append(float(mean.min()))
        else:
            tau = reciprocal_temperature
            terms.append(row.log_weight[None] - mean / (unit * tau) + row.variance[None] / (2 * unit ** 2 * tau ** 2))
    joined = np.concatenate(terms, 1) if terms else np.full((1, 1), -np.inf)
    bound = logsumexp(joined, axis=1)
    return dict(log_mgf_union_by_gain=bound.tolist(), maximum_log_mgf_union=float(bound.max()),
        probability_upper=min(1., float(np.exp(min(bound.max(), 0.)))),
        minimum_deterministic_margin=min(deterministic_margin, default=np.inf))
