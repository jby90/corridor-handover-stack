"""Conditional finite-profile checks; no recursive or formal numerical certificate."""
from dataclasses import dataclass

import numpy as np

from tcfm_mappo.joint_queue_projection import box_support
from research.substep_jump_reference_v1.projection import lifted_walls


def geometry_margin(lower, upper, walls, radius, padding, wall_error):
    """Exact AABB pair distance and valid supporting planes for each obstacle."""
    samples, robots = lower.shape[:2]
    margins = []
    for s in range(samples):
        for i in range(robots):
            for j in range(i + 1, robots):
                difference = np.maximum(np.maximum(lower[s, i] - upper[s, j], lower[s, j] - upper[s, i]), 0)
                margins.append(np.linalg.norm(difference) - 2 * radius)
        for i in range(robots):
            center, half = (lower[s, i] + upper[s, i]) / 2, (upper[s, i] - lower[s, i]) / 2
            for w, wall in enumerate(walls):
                if wall["width"] > 0:
                    normal, support, _ = box_support(center, wall["centers"][s], wall["angles"][s], wall["length"], wall["width"])
                else:
                    tangent = np.array([np.cos(wall["angles"][s]), np.sin(wall["angles"][s])])
                    point = wall["centers"][s]
                    support = point + np.clip((center - point) @ tangent, -wall["length"] / 2, wall["length"] / 2) * tangent
                    delta = center - support
                    normal = delta / max(np.linalg.norm(delta), 1e-12)
                margins.append(normal @ (center - support) - np.abs(normal) @ half - radius - padding - wall_error[s, w])
    return np.asarray(margins).reshape(samples, -1)


def verify_profile(positions, velocities, forecast, profile, walls, family, masses, drags,
                   *, radius=.07, padding=0., dt=.1, substeps=3, clearance=.002, tolerance=2e-5):
    profile = np.asarray(profile, dtype=np.float32).astype(float)
    horizon, robots, _ = profile.shape
    state = forecast.clone()
    if len(state.lower) != 1 or np.abs(profile).max() > 1 or not np.isfinite(profile).all():
        raise ValueError("Verifier requires one mission and bounded float32 commands")
    lo, hi = np.asarray(positions, dtype=float).copy(), np.asarray(positions, dtype=float).copy()
    vlo, vhi = np.asarray(velocities, dtype=float).copy(), np.asarray(velocities, dtype=float).copy()
    lower, upper, velocity_lo, velocity_hi = [], [], [], []
    for command in profile:
        flo, fhi = state.advance(command[None])
        vlo *= 1 - np.asarray(drags)[:, None]
        vhi *= 1 - np.asarray(drags)[:, None]
        for _ in range(substeps):
            vlo += flo[0] / np.asarray(masses)[:, None] * dt / substeps
            vhi += fhi[0] / np.asarray(masses)[:, None] * dt / substeps
            lo = np.clip(lo + vlo * dt / substeps, -3., 3.)
            hi = np.clip(hi + vhi * dt / substeps, -3., 3.)
            lower.append(lo.copy()); upper.append(hi.copy())
            velocity_lo.append(vlo.copy()); velocity_hi.append(vhi.copy())
        lower.append(lo.copy()); upper.append(hi.copy())
        velocity_lo.append(vlo.copy()); velocity_hi.append(vhi.copy())
    lower, upper, velocity_lo, velocity_hi = map(np.stack, (lower, upper, velocity_lo, velocity_hi))
    expanded = lifted_walls(walls, horizon, substeps)
    indices = np.array([k + (s == substeps) for k in range(horizon) for s in range(substeps + 1)])
    error = family.envelope(indices * dt)["shape"][:, None] * np.array([[1., 1., 0., 0.]])
    margins = geometry_margin(lower, upper, expanded, radius, padding, error)
    current_walls = [dict(w, centers=np.asarray(w["centers"])[:1], angles=np.asarray(w["angles"])[:1]) for w in walls]
    current = geometry_margin(np.asarray(positions)[None], np.asarray(positions)[None], current_walls, radius, padding, np.zeros((1, 4)))
    valid = bool(current.min() > 1e-5 and margins.min() >= clearance - tolerance)
    envelope = family.envelope(np.arange(horizon + 1) * dt)
    return dict(valid=valid, minimum_margin=float(margins.min()), current_head_minimum_margin=float(current.min()),
        profile=profile, lower=lower, upper=upper, velocity_lower=velocity_lo, velocity_upper=velocity_hi,
        wall_centers=np.stack([w["centers"][:horizon + 1] for w in walls], axis=1),
        wall_angles=np.stack([w["angles"][:horizon + 1] for w in walls], axis=1),
        wall_center_error=envelope["center"], wall_angle_error=envelope["angle"],
        native_samples=substeps + 1, scope="finite profile only; conditional models, no recursive/numerical guarantee")


@dataclass
class ProfileBank:
    started: int
    cursor: int
    certificate: dict

    def remaining(self, frame, positions, velocities, walls=None, tolerance=1e-5):
        cert = self.certificate
        if not cert["valid"] or frame != self.started + self.cursor or self.cursor >= len(cert["profile"]):
            return None
        if self.cursor:
            sample = self.cursor * cert["native_samples"] - 1
            for actual, lo, hi in ((positions, cert["lower"][sample], cert["upper"][sample]),
                    (velocities, cert["velocity_lower"][sample], cert["velocity_upper"][sample])):
                if not ((actual >= lo - tolerance) & (actual <= hi + tolerance)).all():
                    return None
        if walls is not None:
            for w, wall in enumerate(walls):
                displacement = np.linalg.norm(wall["centers"][0] - cert["wall_centers"][self.cursor, w])
                delta = wall["angles"][0] - cert["wall_angles"][self.cursor, w]
                angular = abs(np.arctan2(np.sin(delta), np.cos(delta)))
                center_bound = cert["wall_center_error"][self.cursor] if w < 2 else 0.
                angle_bound = cert["wall_angle_error"][self.cursor] if w < 2 else 0.
                if displacement > center_bound + tolerance or angular > angle_bound + tolerance:
                    return None
        return cert["profile"][self.cursor:].copy()

    def consume(self, frame, command):
        if frame != self.started + self.cursor or not np.array_equal(np.asarray(command, dtype=np.float32), self.certificate["profile"][self.cursor].astype(np.float32)):
            raise ValueError("Verified bank command prefix changed")
        self.cursor += 1
