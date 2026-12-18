"""Literal signed shape gaps; no simulator contact padding in returned values."""
import numpy as np


def sphere_box_gap(position, center, angle, length=1.2, width=3., radius=.07):
    delta = np.asarray(position, dtype=float) - np.asarray(center, dtype=float)
    cosine, sine = np.cos(angle), np.sin(angle)
    local = np.stack((delta[..., 0] * cosine + delta[..., 1] * sine,
                      -delta[..., 0] * sine + delta[..., 1] * cosine), -1)
    q = np.abs(local) - np.array([length / 2, width / 2])
    return np.linalg.norm(np.maximum(q, 0.), axis=-1) + np.minimum(np.max(q, axis=-1), 0.) - radius


def sphere_line_gap(position, center, angle, length=6., radius=.07):
    delta = np.asarray(position, dtype=float) - np.asarray(center, dtype=float)
    cosine, sine = np.cos(angle), np.sin(angle)
    along = delta[..., 0] * cosine + delta[..., 1] * sine
    normal = -delta[..., 0] * sine + delta[..., 1] * cosine
    return np.hypot(np.maximum(np.abs(along) - length / 2, 0.), normal) - radius


def gaps(positions, centers, angles):
    positions = np.asarray(positions, dtype=float)
    values = [np.linalg.norm(positions[..., i, :] - positions[..., j, :], axis=-1) - .14
              for i in range(5) for j in range(i + 1, 5)]
    for i in range(5):
        for wall in range(4):
            function = sphere_box_gap if wall < 2 else sphere_line_gap
            values.append(function(positions[..., i, :], centers[..., wall, :], angles[..., wall]))
    return np.stack(values, -1)
