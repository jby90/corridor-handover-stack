"""Conservative motion-only parameter sets and one-step force outer bounds."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SetConfig:
    gain_min: float = .2
    gain_max: float = 1.
    sigma_upper: float = .04
    mission_noise_delta: float = .01


class ExecutionSets:
    def __init__(self, episodes, robots, config=SetConfig()):
        if min(episodes, robots) <= 0 or not 0 < config.mission_noise_delta < 1:
            raise ValueError("Invalid dimensions or noise budget")
        if not 0 < config.gain_min <= config.gain_max <= 1 or config.sigma_upper < 0:
            raise ValueError("Invalid gain/noise prior")
        self.config, self.robots = config, robots
        shape = (episodes, robots, 4)
        self.lower = np.full(shape, config.gain_min)
        self.upper = np.full(shape, config.gain_max)
        self.previous_lower = np.zeros((episodes, robots, 2))
        self.previous_upper = np.zeros_like(self.previous_lower)
        self.history = []
        self.hold_compatible_rows = 0

    def noise_bound(self, step):
        if step < 0:
            raise ValueError("Negative time")
        allocation = 6 * self.config.mission_noise_delta / (np.pi ** 2 * (step + 1) ** 2)
        return self.config.sigma_upper * np.sqrt(2 * np.log(4 * self.robots / allocation))

    def _delayed(self, command):
        values = self.history + [np.asarray(command, dtype=float)]
        return np.stack([values[-1 - d] if len(values) > d else np.zeros_like(command) for d in range(4)], axis=2)

    def predict_force(self, command):
        """Prediction before this physical frame; future hold is always possible."""
        self._check_command(command)
        x = self._delayed(command)
        valid = self.lower <= self.upper
        if not valid.any(-1).all():
            raise RuntimeError("All parameter modes excluded; no silent reset")
        first = np.where(valid, self.lower, 0.)[..., None] * x
        second = np.where(valid, self.upper, 0.)[..., None] * x
        bound = self.noise_bound(len(self.history))
        lo, hi = np.minimum(first, second) - bound, np.maximum(first, second) + bound
        lo = np.min(np.where(valid[..., None], lo, np.inf), axis=2)
        hi = np.max(np.where(valid[..., None], hi, -np.inf), axis=2)
        return np.minimum(np.clip(lo, -1., 1.), self.previous_lower), np.maximum(np.clip(hi, -1., 1.), self.previous_upper)

    def _check_command(self, command):
        command = np.asarray(command)
        if command.shape != self.previous_lower.shape or not np.isfinite(command).all() or np.abs(command).max() > 1:
            raise ValueError("Invalid sent command")

    def update(self, command, force_lower, force_upper):
        """Consume the completed frame's motion box, available next frame."""
        self._check_command(command)
        lo, hi = np.asarray(force_lower, dtype=float), np.asarray(force_upper, dtype=float)
        if lo.shape != self.previous_lower.shape or hi.shape != lo.shape or not np.isfinite(lo).all() or not np.isfinite(hi).all():
            raise ValueError("Invalid motion box")
        if np.any(lo > hi) or lo.min() < -1 or hi.max() > 1:
            raise ValueError("Inconsistent or unbounded motion box")
        hold = ((lo <= self.previous_upper) & (hi >= self.previous_lower)).all(-1)
        self.hold_compatible_rows += int(hold.sum())
        x = self._delayed(command)
        bound = self.noise_bound(len(self.history))
        # Inverse image of clipping: an observed boundary permits an unbounded
        # pre-clipped value on that side. This keeps censored data valid.
        pre_lo = np.where(lo <= -1, -np.inf, lo - bound)[:, :, None, :]
        pre_hi = np.where(hi >= 1, np.inf, hi + bound)[:, :, None, :]
        nonzero = x != 0
        denominator = np.where(nonzero, x, 1.)
        a, b = pre_lo / denominator, pre_hi / denominator
        lower, upper = np.minimum(a, b), np.maximum(a, b)
        zero_ok = (pre_lo <= 0) & (pre_hi >= 0)
        lower = np.where(nonzero, lower, np.where(zero_ok, -np.inf, np.inf))
        upper = np.where(nonzero, upper, np.where(zero_ok, np.inf, -np.inf))
        candidate_lo = np.maximum(self.lower, lower.max(-1))
        candidate_hi = np.minimum(self.upper, upper.min(-1))
        # Parameter-force correlations are deliberately forgotten: a compatible
        # hold keeps the whole previous parameter interval, not just a point.
        self.lower = np.where(hold[..., None], self.lower, candidate_lo)
        self.upper = np.where(hold[..., None], self.upper, candidate_hi)
        self.previous_lower, self.previous_upper = lo.copy(), hi.copy()
        self.history.append(np.asarray(command, dtype=float).copy())
        return self.snapshot()

    def snapshot(self):
        return dict(lower=self.lower.copy(), upper=self.upper.copy(), valid=self.lower <= self.upper,
                    available_frame=len(self.history))
