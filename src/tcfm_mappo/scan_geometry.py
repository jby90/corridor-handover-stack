"""Route-aligned line clustering baseline, not a general SLAM or safety method."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ScanGeometryConfig:
    radius: float = .07
    max_range: float = .8
    voxel: float = .004
    line_tolerance: float = .0002
    minimum_span: float = .08
    minimum_points: int = 3


def lines(points, axis, cfg):
    if len(points) < cfg.minimum_points:
        return []
    order = np.argsort(points[:, axis])
    values = points[order]
    groups = np.split(values, np.flatnonzero(np.diff(values[:, axis]) > cfg.line_tolerance) + 1)
    return [(float(np.median(g[:, axis])), float(np.ptp(g[:, 1 - axis])), len(g))
            for g in groups if len(g) >= cfg.minimum_points and
            np.ptp(g[:, axis]) <= 2 * cfg.line_tolerance and
            np.ptp(g[:, 1 - axis]) >= cfg.minimum_span]


class RouteAlignedScanMap:
    def __init__(self, origin, direction, config=ScanGeometryConfig()):
        self.origin = np.asarray(origin, dtype=float).copy()
        direction = np.asarray(direction, dtype=float)
        if self.origin.shape != (2,) or direction.shape != (2,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-8:
            raise ValueError("Require finite 2D origin and nonzero direction")
        if not np.isfinite(self.origin).all():
            raise ValueError("Nonfinite origin")
        direction = direction / np.linalg.norm(direction)
        self.basis = np.stack([direction, [-direction[1], direction[0]]], axis=1)
        self.config = config
        self.cloud = {}

    def observe(self, positions, angles, ranges):
        positions, angles, ranges = (np.asarray(x, dtype=float) for x in (positions, angles, ranges))
        if positions.ndim != 2 or positions.shape[1] != 2 or angles.shape != ranges.shape or ranges.shape[0] != len(positions):
            raise ValueError("Mismatched scan dimensions")
        if not all(np.isfinite(x).all() for x in (positions, angles, ranges)):
            raise ValueError("Nonfinite scan")
        cfg = self.config
        if (ranges < 0).any() or (ranges > cfg.max_range + 1e-5).any():
            raise ValueError("Scan outside configured range")
        endpoints = positions[:, None] + ranges[..., None] * np.stack([np.cos(angles), np.sin(angles)], -1)
        distances = np.linalg.norm(endpoints[:, :, None] - positions[None, None], axis=-1)
        on_robot = np.abs(distances - cfg.radius) <= .0002
        on_robot &= ~np.eye(len(positions), dtype=bool)[:, None]
        valid = (ranges < cfg.max_range - 1e-5) & ~on_robot.any(-1)
        local = (endpoints[valid] - self.origin) @ self.basis
        for point, key in zip(local, np.rint(local / cfg.voxel).astype(np.int64)):
            self.cloud.setdefault(tuple(key), point)
        points = np.array(list(self.cloud.values())).reshape(-1, 2)
        parallel = lines(points, 1, cfg)
        transverse = lines(points, 0, cfg)
        upper = sorted(y for y, _, _ in parallel if y > cfg.voxel)
        lower = sorted((y for y, _, _ in parallel if y < -cfg.voxel), reverse=True)
        entry = sorted(x for x, _, _ in transverse if x > cfg.voxel)
        return {"width": upper[0] - lower[0] if upper and lower else None,
                "upper_y": upper[0] if upper else None, "lower_y": lower[0] if lower else None,
                "entry_x": entry[0] if entry else None, "points": len(points)}
