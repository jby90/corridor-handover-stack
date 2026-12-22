"""Conservative delay/hold-age/gain/cache outer filter with causal role inference."""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np


@dataclass(frozen=True)
class Config:
    gain_min: float = .2
    gain_max: float = 1.
    noise_bound: float = .18980672078776173
    actuator_pad: float = 1e-6
    max_holds: int = 6
    failed_count: int = 2


def actuator_roundoff_bound(noise_bound):
    u, tiny = Fraction(1, 2**24), Fraction(1, 2**150)
    product_error = u+tiny
    addition_error = u*(1+product_error+Fraction(float(noise_bound)))+tiny
    return product_error+addition_error


class AgeState:
    def __init__(self, episodes, robots, config=Config()):
        if not 0 <= config.failed_count <= robots or not 0 < config.gain_min <= config.gain_max <= 1:
            raise ValueError('Invalid public role/gain contract')
        if config.max_holds < 0 or config.noise_bound < 0 or config.actuator_pad < float(actuator_roundoff_bound(config.noise_bound)):
            raise ValueError('Invalid hold/noise or insufficient declared rounding allowance')
        self.config, self.episodes, self.robots = config, episodes, robots
        shape = (episodes, robots, 4, config.max_holds+1)
        self.lower, self.upper = np.full(shape, np.inf), np.full(shape, -np.inf)
        self.lower[..., 0], self.upper[..., 0] = config.gain_min, config.gain_max
        self.cache_lower, self.cache_upper = np.full((*shape, 2), np.inf), np.full((*shape, 2), -np.inf)
        self.cache_lower[..., 0, :], self.cache_upper[..., 0, :] = 0., 0.
        self.healthy_possible = np.ones((episodes, robots), dtype=bool)
        self.history, self.frame = [], 0

    def queue(self):
        zero = np.zeros((self.episodes, self.robots, 2))
        values = [zero]*max(0, 3-len(self.history))+self.history[-3:]
        return np.stack(values, axis=2)

    def update(self, command, observation_lower, observation_upper):
        command, lo, hi = [np.asarray(x, dtype=float) for x in (command, observation_lower, observation_upper)]
        shape = (self.episodes, self.robots, 2)
        if any(x.shape != shape or not np.isfinite(x).all() for x in (command, lo, hi)):
            raise ValueError('Finite matching sent-command and force observation arrays required')
        if np.any(lo > hi) or np.abs(command).max() > 1 or lo.min() < -1 or hi.max() > 1:
            raise ValueError('Invalid clipped-force observation or command')
        values = self.history+[command]
        delayed = np.stack([values[-1-d] if len(values) > d else np.zeros_like(command) for d in range(4)], axis=2)
        valid = self.lower <= self.upper
        prior_lo = np.min(np.where(valid, self.lower, np.inf), axis=-1)
        prior_hi = np.max(np.where(valid, self.upper, -np.inf), axis=-1)
        amplitude = self.config.noise_bound+self.config.actuator_pad
        pre_lo = np.where(lo <= -1, -np.inf, np.nextafter(lo-amplitude, -np.inf))[:, :, None]
        pre_hi = np.where(hi >= 1, np.inf, np.nextafter(hi+amplitude, np.inf))[:, :, None]
        nonzero = delayed != 0
        divisor = np.where(nonzero, delayed, 1.)
        a, b = pre_lo/divisor, pre_hi/divisor
        zero_ok = (pre_lo <= 0) & (pre_hi >= 0)
        lower = np.where(nonzero, np.nextafter(np.minimum(a, b), -np.inf), np.where(zero_ok, -np.inf, np.inf))
        upper = np.where(nonzero, np.nextafter(np.maximum(a, b), np.inf), np.where(zero_ok, np.inf, -np.inf))
        fresh_lo = np.maximum(prior_lo, lower.max(-1))
        fresh_hi = np.minimum(prior_hi, upper.min(-1))
        fresh_valid = fresh_lo <= fresh_hi
        left = np.where(fresh_valid, fresh_lo, 0.)[..., None]*delayed
        right = np.where(fresh_valid, fresh_hi, 0.)[..., None]*delayed
        cache_lo = np.maximum(lo[:, :, None], np.clip(np.nextafter(np.minimum(left, right)-amplitude, -np.inf), -1, 1))
        cache_hi = np.minimum(hi[:, :, None], np.clip(np.nextafter(np.maximum(left, right)+amplitude, np.inf), -1, 1))
        fresh_valid &= (cache_lo <= cache_hi).all(-1)
        new_lo, new_hi = np.full_like(self.lower, np.inf), np.full_like(self.upper, -np.inf)
        new_cache_lo, new_cache_hi = np.full_like(self.cache_lower, np.inf), np.full_like(self.cache_upper, -np.inf)
        new_lo[..., 0], new_hi[..., 0] = np.where(fresh_valid, fresh_lo, np.inf), np.where(fresh_valid, fresh_hi, -np.inf)
        new_cache_lo[..., 0, :] = np.where(fresh_valid[..., None], cache_lo, np.inf)
        new_cache_hi[..., 0, :] = np.where(fresh_valid[..., None], cache_hi, -np.inf)
        if self.config.max_holds:
            held_lo = np.maximum(self.cache_lower[..., :-1, :], lo[:, :, None, None])
            held_hi = np.minimum(self.cache_upper[..., :-1, :], hi[:, :, None, None])
            held_valid = valid[..., :-1] & (held_lo <= held_hi).all(-1)
            new_lo[..., 1:] = np.where(held_valid, self.lower[..., :-1], np.inf)
            new_hi[..., 1:] = np.where(held_valid, self.upper[..., :-1], -np.inf)
            new_cache_lo[..., 1:, :] = np.where(held_valid[..., None], held_lo, np.inf)
            new_cache_hi[..., 1:, :] = np.where(held_valid[..., None], held_hi, -np.inf)
        self.healthy_possible &= ((lo <= command) & (hi >= command)).all(-1)
        required = (~self.healthy_possible).sum(-1)
        if (required > self.config.failed_count).any():
            raise RuntimeError('Causal healthy-hypothesis conflict; no truth-based reset')
        known_healthy = (required == self.config.failed_count)[:, None] & self.healthy_possible
        for ep, robot in np.argwhere(known_healthy):
            new_lo[ep, robot], new_hi[ep, robot] = np.inf, -np.inf
            new_cache_lo[ep, robot], new_cache_hi[ep, robot] = np.inf, -np.inf
            new_lo[ep, robot, 0, 0] = new_hi[ep, robot, 0, 0] = 1.
            new_cache_lo[ep, robot, 0, 0] = new_cache_hi[ep, robot, 0, 0] = command[ep, robot]
        if not (new_lo <= new_hi).any((-1, -2)).all():
            raise RuntimeError('All delay/age modes excluded; no silent reset')
        self.lower, self.upper = new_lo, new_hi
        self.cache_lower, self.cache_upper = new_cache_lo, new_cache_hi
        self.history.append(command.copy())
        self.history = self.history[-3:]
        self.frame += 1
        return self.snapshot(known_healthy)

    def snapshot(self, known_healthy):
        return dict(gain_lower=self.lower.copy(), gain_upper=self.upper.copy(),
            cache_lower=self.cache_lower.copy(), cache_upper=self.cache_upper.copy(),
            healthy_possible=self.healthy_possible.copy(), known_healthy=known_healthy.copy(),
            queue=self.queue(), available_frame=self.frame)
