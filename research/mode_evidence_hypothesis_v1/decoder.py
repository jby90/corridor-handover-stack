"""Predictably budgeted mode declarations with an exact rational token bound."""
from fractions import Fraction as Q
import numpy as np


EPSILON = Q(101, 10_000_000)
ROUNDING = Q(1, 1_000_000)
SIGMA_MIN = Q(1, 25)
DECODE_DELTA = Q(1, 2000)
TOKEN = (6*EPSILON+2*ROUNDING)**2/(6*SIGMA_MIN**2)
MAX_OPPORTUNITIES = int(DECODE_DELTA//TOKEN)


class ModeDecoder:
    def __init__(self, episodes, robots, *, failed_count=2, sigma_min=.04, allow_statistical_holds=True):
        if min(episodes, robots) <= 0 or not 0 <= failed_count <= robots:
            raise ValueError("Invalid public fault-count contract")
        if allow_statistical_holds and sigma_min != float(SIGMA_MIN):
            raise ValueError("This locked prototype requires sigma_min=.04; upper bound alone is insufficient")
        self.failed_count = failed_count
        self.allow_statistical_holds = allow_statistical_holds
        self.previous_lower = np.zeros((episodes, robots, 2))
        self.previous_upper = np.zeros_like(self.previous_lower)
        self.healthy_possible = np.ones((episodes, robots), dtype=bool)
        self.used = np.zeros(episodes, dtype=int)

    def allocate(self):
        """No current outcome argument: opportunities are charged predictably."""
        eps, rounding = float(EPSILON), float(ROUNDING)
        width = self.previous_upper-self.previous_lower
        narrow = (width <= 2*eps).all(-1)
        lower = self.previous_lower-2*eps-rounding
        upper = self.previous_upper+2*eps+rounding
        interior = ((lower > -1) & (upper < 1)).all(-1)
        eligible = ~self.healthy_possible & narrow & interior
        allocated = np.zeros_like(eligible)
        for ep in range(len(eligible)):
            for robot in np.flatnonzero(eligible[ep]):
                if self.used[ep] < MAX_OPPORTUNITIES:
                    allocated[ep, robot] = True
                    self.used[ep] += 1
        return allocated

    def update(self, command, lower, upper):
        command, lo, hi = [np.asarray(x, dtype=float) for x in (command, lower, upper)]
        if any(x.shape != self.previous_lower.shape or not np.isfinite(x).all() for x in (command, lo, hi)):
            raise ValueError("Finite matching planar arrays required")
        if (lo > hi).any() or lo.min() < -1 or hi.max() > 1 or np.abs(command).max() > 1:
            raise ValueError("Invalid physical box or command")
        known_healthy = ((~self.healthy_possible).sum(-1) == self.failed_count)[:, None] & self.healthy_possible
        opportunity = self.allocate() if self.allow_statistical_holds else np.zeros_like(self.healthy_possible)
        overlap = ((lo <= self.previous_upper) & (hi >= self.previous_lower)).all(-1)
        narrow = ((hi-lo) <= 2*float(EPSILON)).all(-1)
        # 0 unknown, 1 certified fresh on valid boxes, 2 budgeted hold.
        mode = np.zeros_like(overlap, dtype=np.int8)
        mode[~overlap] = 1
        mode[known_healthy] = 1
        mode[opportunity & narrow & overlap] = 2
        self.healthy_possible &= ((lo <= command) & (hi >= command)).all(-1)
        if ((~self.healthy_possible).sum(-1) > self.failed_count).any():
            raise RuntimeError("Public healthy-role premise contradicted; no truth-based reset")
        self.previous_lower, self.previous_upper = lo.copy(), hi.copy()
        return mode, opportunity
