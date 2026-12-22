"""Finite-horizon hold-memory support, not a recursive safety certificate."""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass
class Support:
    value: float
    sources: np.ndarray
    delivered: np.ndarray


def _inputs(centers, radii, initial, initial_radius, weights, max_holds, initial_age):
    centers, radii, initial, initial_radius, weights = [np.asarray(x, dtype=float) for x in
        (centers, radii, initial, initial_radius, weights)]
    if centers.ndim != 2 or not len(centers) or weights.shape != centers.shape or radii.shape != centers.shape:
        raise ValueError("Expected nonempty [horizon, dimension] arrays")
    if initial.shape != centers.shape[1:] or initial_radius.shape != initial.shape:
        raise ValueError("Invalid initial delivery box")
    if any(not np.isfinite(x).all() for x in (centers, radii, initial, initial_radius, weights)):
        raise ValueError("Nonfinite inputs")
    if (radii < 0).any() or (initial_radius < 0).any():
        raise ValueError("Negative box radius")
    if not isinstance(max_holds, (int, np.integer)) or not isinstance(initial_age, (int, np.integer)):
        raise ValueError("Hold counts must be integers")
    if not 0 <= initial_age <= max_holds:
        raise ValueError("Initial age exceeds assumed maximum consecutive holds")
    return centers, radii, initial, initial_radius, weights


def memory_support(centers, radii, initial, initial_radius, weights, max_holds, initial_age=0):
    """Exact min sum_t weights[t] @ delivered[t] for independent refresh boxes.

    A refresh draws one value from its time-indexed box; subsequent holds reuse
    that SAME draw. At most max_holds consecutive holds are allowed. initial_age
    records holds already consumed before this horizon. The DP partitions time
    into an initial hold prefix and refresh-then-hold segments.
    """
    c, r, p, pr, w = _inputs(centers, radii, initial, initial_radius, weights, max_holds, initial_age)
    h = len(c)
    prefix = np.concatenate((np.zeros((1, w.shape[1])), np.cumsum(w, axis=0)))
    value, end = np.full(h+1, np.inf), np.zeros(h, dtype=int)
    value[h] = 0
    for start in range(h-1, -1, -1):
        for stop in range(start+1, min(h, start+max_holds+1)+1):
            q = prefix[stop]-prefix[start]
            candidate = float(q@c[start]-np.abs(q)@r[start]+value[stop])
            if candidate < value[start]:
                value[start], end[start] = candidate, stop
    best, first = np.inf, 0
    for stop in range(min(h, max_holds-initial_age)+1):
        q = prefix[stop]
        candidate = float(q@p-np.abs(q)@pr+value[stop])
        if candidate < best:
            best, first = candidate, stop
    sources = np.full(h, -1, dtype=int)
    delivered = np.empty_like(c)
    delivered[:first] = p-np.sign(prefix[first])*pr
    start = first
    while start < h:
        stop = end[start]
        q = prefix[stop]-prefix[start]
        sources[start:stop] = start
        delivered[start:stop] = c[start]-np.sign(q)*r[start]
        start = stop
    return Support(best, sources, delivered)


def rectangular_support(centers, radii, initial, initial_radius, weights, max_holds, initial_age=0):
    """Independent-time relaxation with the SAME per-time reachable sources."""
    c, r, p, pr, w = _inputs(centers, radii, initial, initial_radius, weights, max_holds, initial_age)
    sources, delivered = [], []
    for t, q in enumerate(w):
        choices = list(range(max(0, t-max_holds), t+1))
        if t+1 <= max_holds-initial_age:
            choices.append(-1)
        candidates = [(float(q@(p if s < 0 else c[s])-np.abs(q)@(pr if s < 0 else r[s])), s) for s in choices]
        _, source = min(candidates)
        sources.append(source)
        center, radius = (p, pr) if source < 0 else (c[source], r[source])
        delivered.append(center-np.sign(q)*radius)
    delivered = np.asarray(delivered)
    return Support(float(np.sum(w*delivered)), np.asarray(sources), delivered)


def admissible_sources(horizon, max_holds, initial_age=0):
    """Exponential reference enumerator; never used by the DP."""
    for holds in product((False, True), repeat=horizon):
        age, source, sources = initial_age, -1, []
        for t, hold in enumerate(holds):
            age = age+1 if hold else 0
            if age > max_holds:
                break
            if not hold:
                source = t
            sources.append(source)
        else:
            yield np.asarray(sources)


def exhaustive_support(centers, radii, initial, initial_radius, weights, max_holds, initial_age=0):
    c, r, p, pr, w = _inputs(centers, radii, initial, initial_radius, weights, max_holds, initial_age)
    best = None
    for sources in admissible_sources(len(c), max_holds, initial_age):
        delivered = np.empty_like(c)
        for source in set(sources):
            mask = sources == source
            q = w[mask].sum(axis=0)
            center, radius = (p, pr) if source < 0 else (c[source], r[source])
            delivered[mask] = center-np.sign(q)*radius
        value = float(np.sum(w*delivered))
        if best is None or value < best.value:
            best = Support(value, sources.copy(), delivered.copy())
    return best
