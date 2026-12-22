"""Standard finite-family interval identification from past wall observations."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Config:
    start_low: int = 40
    start_high: int = 55
    close_frames: int = 45
    hold_frames: int = 100
    reopen_frames: int = 60
    minimum_width_low: float = .19
    minimum_width_high: float = .23
    max_translation: float = .18
    max_rotation: float = math.radians(10.)
    observation_error: float = 1e-5
    wall_construction_error: float = 1e-5
    wall_width: float = 3.
    wall_length: float = 1.2
    dt: float = .1


def phase(frame, starts, config):
    def smooth(x):
        x = np.clip(x, 0., 1.)
        return x * x * (3. - 2. * x)
    close = smooth((np.asarray(frame) - starts) / config.close_frames)
    reopen = smooth((np.asarray(frame) - starts - config.close_frames - config.hold_frames) / config.reopen_frames)
    return close * (1. - reopen)


class HistoryWallSet:
    def __init__(self, config=Config()):
        if not 1 <= config.start_low <= config.start_high or min(config.close_frames, config.hold_frames, config.reopen_frames) < 1:
            raise ValueError("Invalid public time family")
        self.config, self.frame = config, -1
        self.starts = np.arange(config.start_low, config.start_high + 1)
        self.base = self.lower = self.upper = self.valid = None

    def update(self, center, direction, width):
        center, direction, width = map(np.asarray, (center, direction, width))
        if center.ndim != 2 or center.shape[1] != 2 or direction.shape != center.shape or width.shape != center.shape[:1]:
            raise ValueError("Invalid measured geometry dimensions")
        angle = np.arctan2(direction[:, 1], direction[:, 0])
        if self.frame >= 0:
            angle = self.base[:, 3] + np.arctan2(np.sin(angle - self.base[:, 3]), np.cos(angle - self.base[:, 3]))
        measured = np.c_[center, width, angle]
        if not np.isfinite(measured).all() or np.any(width <= 0):
            raise ValueError("Nonfinite/invalid observed geometry")
        self.frame += 1
        c = self.config
        if self.frame == 0:
            self.base = measured.copy()
            self.lower = np.broadcast_to([-c.max_translation, -c.max_translation, 0., -c.max_rotation],
                (len(center), len(self.starts), 4)).copy()
            self.upper = np.broadcast_to([c.max_translation, c.max_translation, 0., c.max_rotation], self.lower.shape).copy()
            self.lower[:, :, 2] = c.minimum_width_low - width[:, None] - c.observation_error
            self.upper[:, :, 2] = c.minimum_width_high - width[:, None] + c.observation_error
            self.valid = np.ones(self.lower.shape[:2], dtype=bool)
        if len(center) != len(self.base):
            raise ValueError("Changed batch dimensions")
        value = phase(self.frame, self.starts, c)
        zero, positive = value == 0., value > 0.
        delta = measured - self.base
        eps = 2 * c.observation_error
        self.valid[:, zero] &= (np.abs(delta) <= eps).all(-1)[:, None]
        if positive.any():
            lo = (delta[:, None] - eps) / value[positive][None, :, None]
            hi = (delta[:, None] + eps) / value[positive][None, :, None]
            self.lower[:, positive] = np.maximum(self.lower[:, positive], lo)
            self.upper[:, positive] = np.minimum(self.upper[:, positive], hi)
        self.valid &= (self.lower <= self.upper).all(-1)
        if not self.valid.any(-1).all():
            raise RuntimeError("Public wall history/error contract contradicted")

    def predict(self, ahead):
        if self.base is None:
            raise RuntimeError("No measured history")
        ahead = np.asarray(ahead)
        if ahead.ndim != 1 or (ahead < 0).any() or not np.equal(ahead, np.round(ahead)).all():
            raise ValueError("Use nonnegative integer forecast offsets")
        c = self.config
        fractions = phase(self.frame + ahead[:, None], self.starts[None], c)
        # Batches x offsets x candidate starts x measured scalar components.
        mid = self.base[:, None, None] + fractions[None, :, :, None] * ((self.lower + self.upper) / 2)[:, None]
        half = 2 * c.observation_error + fractions[None, :, :, None] * ((self.upper - self.lower) / 2)[:, None]
        angle, width = mid[..., 3], mid[..., 2]
        normal = np.stack((-np.sin(angle), np.cos(angle)), -1)
        distance = (width + c.wall_width) / 2
        moving = np.stack((mid[..., :2] + distance[..., None] * normal,
                           mid[..., :2] - distance[..., None] * normal), -2)
        radius = math.hypot(c.wall_width / 2, c.wall_length / 2)
        angle_radius = np.minimum(half[..., 3], np.pi)
        center_radius = np.linalg.norm(half[..., :2], axis=-1) + half[..., 2] / 2
        center_radius += 2 * np.abs(distance) * np.sin(angle_radius / 2)
        center_radius += math.sqrt(2) * c.wall_construction_error
        chosen = self.valid.argmax(-1)
        batch = np.arange(len(chosen))
        nominal = moving[batch, :, chosen]
        nominal_angle = angle[batch, :, chosen]
        displacement = np.linalg.norm(moving - nominal[:, :, None], axis=-1).max(-1)
        center_error = np.where(self.valid[:, None], displacement + center_radius, -np.inf).max(-1)
        angular = np.abs(np.arctan2(np.sin(angle - nominal_angle[:, :, None]), np.cos(angle - nominal_angle[:, :, None])))
        angle_error = np.where(self.valid[:, None], angular + half[..., 3], -np.inf).max(-1)
        shape_error = center_error + 2 * radius * np.sin(np.minimum(angle_error, np.pi) / 2)
        centers = np.zeros((len(batch), len(ahead), 4, 2))
        centers[:, :, :2] = nominal
        centers[:, :, 2, 1], centers[:, :, 3, 1] = 3., -3.
        angles = np.zeros(centers.shape[:-1]); angles[:, :, :2] = nominal_angle[:, :, None]
        if not all(np.isfinite(a).all() for a in (centers, angles, center_error, angle_error, shape_error)):
            raise RuntimeError("Nonfinite wall union prediction")
        return dict(centers=centers, angles=angles, center_error=center_error, angle_error=angle_error,
                    shape_error=shape_error, candidates=self.valid.sum(-1).copy())


class FrozenWallEnvelope:
    def __init__(self, center, angle, shape, dt=.1):
        self.center, self.angle, self.shape, self.dt = map(np.asarray, (center, angle, shape, dt))

    def envelope(self, elapsed):
        index = np.asarray(elapsed) / self.dt
        if not np.allclose(index, np.round(index), atol=1e-10, rtol=0):
            raise ValueError("Uncached wall offset")
        index = np.round(index).astype(int)
        if index.min() < 0 or index.max() >= len(self.shape):
            raise ValueError("Wall horizon exceeded")
        return dict(center=self.center[index], angle=self.angle[index], shape=self.shape[index])
