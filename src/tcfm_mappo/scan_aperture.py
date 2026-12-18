"""Free-ray cross-section bound under a single connected static aperture prior."""

import numpy as np


def aperture_from_rays(origins, angles, ranges, entry_x, probe_offset=.002, endpoint_guard=.0001):
    """Inputs are route-local. No claim outside a single connected cross-section."""
    origins, angles, ranges = (np.asarray(x, dtype=float) for x in (origins, angles, ranges))
    if origins.shape != angles.shape + (2,) or ranges.shape != angles.shape:
        raise ValueError("Each ray needs a 2D origin, angle and range")
    if not np.isfinite(entry_x) or not all(np.isfinite(x).all() for x in (origins, angles, ranges)):
        raise ValueError("Nonfinite ray data")
    dx = np.cos(angles)
    usable = np.abs(dx) > 1e-8
    distance = np.full_like(ranges, np.inf)
    np.divide(entry_x + probe_offset - origins[..., 0], dx, out=distance, where=usable)
    usable &= (distance >= 0) & (distance < ranges - endpoint_guard)
    cross_y = origins[..., 1][usable] + distance[usable] * np.sin(angles[usable])
    if len(cross_y) < 2:
        return {"lower_y": None, "upper_y": None, "width_lower_bound": None, "crossing_rays": len(cross_y)}
    low, high = float(cross_y.min()), float(cross_y.max())
    return {"lower_y": low, "upper_y": high, "width_lower_bound": high - low, "crossing_rays": len(cross_y)}
