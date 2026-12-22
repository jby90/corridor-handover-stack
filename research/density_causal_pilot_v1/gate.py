"""Geometry-only warning from current measured motion, never a safety certificate."""
import numpy as np


def warning(positions, velocities, previous_force, masses, drags, walls, radius,
        wall_padding, dt, substeps, horizon=8, clearance=.01):
    p, v, f = (np.asarray(a, dtype=float).copy() for a in (positions, velocities, previous_force))
    masses, drags = np.asarray(masses), np.asarray(drags)
    if p.shape != v.shape or p.shape != f.shape or p.ndim != 2 or p.shape[1] != 2:
        raise ValueError("Require matching robot-by-2 measurements")
    if not all(np.isfinite(a).all() for a in (p, v, f, masses, drags)) or np.any(masses <= 0):
        raise ValueError("Invalid current measurements")
    forecast = []
    for _ in range(horizon):
        v *= 1-drags[:, None]
        for _ in range(substeps):
            v += f/masses[:, None]*dt/substeps
            p += v*dt/substeps
        forecast.append(p.copy())
    forecast = np.asarray(forecast)
    pair = float("inf")
    for i in range(len(p)):
        for j in range(i+1, len(p)):
            pair = min(pair, float(np.linalg.norm(forecast[:, i]-forecast[:, j], axis=1).min()-2*radius))
    wall_distance = float("inf")
    for wall in walls:
        centers, angles = np.asarray(wall["centers"]), np.asarray(wall["angles"])
        if len(centers) != horizon or len(angles) != horizon:
            raise ValueError("Wall model forecast must match warning horizon")
        # Signed Euclidean box distance also handles line walls when width is0.
        c, s = np.cos(angles), np.sin(angles)
        delta = forecast-centers[:, None]
        local = np.stack((delta[:, :, 0]*c[:, None]+delta[:, :, 1]*s[:, None],
            -delta[:, :, 0]*s[:, None]+delta[:, :, 1]*c[:, None]), axis=-1)
        q = np.abs(local)-np.array([wall["length"], wall["width"]])/2
        signed = np.linalg.norm(np.maximum(q, 0), axis=-1)+np.minimum(np.max(q, axis=-1), 0)
        wall_distance = min(wall_distance, float(signed.min()-radius-wall_padding))
    minimum = min(pair, wall_distance)
    return dict(trigger=bool(minimum <= clearance), minimum_clearance=minimum,
        pair_clearance=pair if np.isfinite(pair) else None,
        wall_clearance=wall_distance if np.isfinite(wall_distance) else None,
        dominant="pair" if pair <= wall_distance else "wall")
