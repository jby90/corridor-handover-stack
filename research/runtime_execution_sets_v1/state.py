"""Actual-motion updates and immutable-parameter forecast copies."""
from dataclasses import replace

import numpy as np

from research.causal_execution_sets_v1.observer import ExecutionSets, SetConfig
from research.execution_eprocess_reference_v1.observer import AnytimeExecutionBins
from research.motion_observation_contract_v1.observer import last_force_box


class ForecastEnvelope:
    def __init__(self, lower, upper, force_lower, force_upper, history, frame):
        self.lower, self.upper = np.array(lower, copy=True), np.array(upper, copy=True)
        self.force_lower, self.force_upper = np.array(force_lower, copy=True), np.array(force_upper, copy=True)
        self.history = [(np.array(lo, copy=True), np.array(hi, copy=True)) for lo, hi in history]
        self.frame = int(frame)
        if len(history) != min(frame, 3):
            raise ValueError("Forecast queue does not match absolute time")
        self.noise = ExecutionSets(self.lower.shape[0], self.lower.shape[1], SetConfig(mission_noise_delta=.005))

    def clone(self):
        return ForecastEnvelope(self.lower, self.upper, self.force_lower, self.force_upper, self.history, self.frame)

    def advance(self, command):
        return self.advance_box(command, command)

    def advance_unknown(self):
        shape = self.force_lower.shape
        return self.advance_box(-np.ones(shape), np.ones(shape))

    def advance_box(self, command_lower, command_upper):
        lo, hi = np.asarray(command_lower, dtype=float), np.asarray(command_upper, dtype=float)
        if lo.shape != self.force_lower.shape or hi.shape != lo.shape or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo > hi) or lo.min() < -1 or hi.max() > 1:
            raise ValueError("Invalid future command box")
        values = self.history + [(lo, hi)]
        zero = np.zeros_like(lo)
        xlo = np.stack([values[-1 - d][0] if len(values) > d else zero for d in range(4)], axis=2)[:, :, :, None, :]
        xhi = np.stack([values[-1 - d][1] if len(values) > d else zero for d in range(4)], axis=2)[:, :, :, None, :]
        valid = self.lower <= self.upper
        if not valid.any((-1, -2)).all():
            raise RuntimeError("Empty execution set, no silent reset")
        gain_lo, gain_hi = [np.where(valid, x, 0.)[..., None] for x in (self.lower, self.upper)]
        products = np.stack((gain_lo * xlo, gain_lo * xhi, gain_hi * xlo, gain_hi * xhi))
        fresh_lo = np.min(np.where(valid[..., None], products.min(0), np.inf), (2, 3)) - self.noise.noise_bound(self.frame)
        fresh_hi = np.max(np.where(valid[..., None], products.max(0), -np.inf), (2, 3)) + self.noise.noise_bound(self.frame)
        self.force_lower = np.minimum(np.clip(fresh_lo, -1, 1), self.force_lower)
        self.force_upper = np.maximum(np.clip(fresh_hi, -1, 1), self.force_upper)
        self.history = [(np.array(a, copy=True), np.array(b, copy=True)) for a, b in values[-3:]]
        self.frame += 1
        return self.force_lower.copy(), self.force_upper.copy()


class ActualExecutionState:
    def __init__(self, episodes, robots, metadata, device="cuda:0"):
        self.metadata = dict(metadata)
        self.basic = ExecutionSets(episodes, robots, replace(SetConfig(), mission_noise_delta=.005))
        self.evidence = AnytimeExecutionBins(episodes, robots, device=device)
        self.gain_edges = self.evidence.gain_edges()
        shape = (episodes, robots, 4, len(self.gain_edges[0]))
        self.lower = np.broadcast_to(self.gain_edges[0], shape).copy()
        self.upper = np.broadcast_to(self.gain_edges[1], shape).copy()
        self.force_lower = np.zeros((episodes, robots, 2))
        self.force_upper = np.zeros_like(self.force_lower)
        self.frame, self.pending, self.rows = 0, None, []
        bound = (1 - np.asarray(metadata["drags"])) * np.asarray(metadata["speeds"])
        bound += metadata["dt"] * np.sqrt(2) / np.asarray(metadata["masses"])
        if not (bound < np.asarray(metadata["speeds"])).all():
            raise ValueError("Predictable free-flight/no-speed-projection contract not proved")

    def forecast(self):
        history = [(c, c) for c in self.basic.history[-3:]]
        return ForecastEnvelope(self.lower, self.upper, self.force_lower, self.force_upper, history, self.frame)

    def begin(self, velocity, free_gate):
        if self.pending is not None:
            raise RuntimeError("Duplicate physical frame begin")
        if np.asarray(velocity).shape != self.force_lower.shape or not np.isfinite(velocity).all() or np.asarray(free_gate).shape != self.force_lower.shape[:-1]:
            raise ValueError("Invalid actual motion/gate input")
        self.pending = dict(before_velocity=np.array(velocity, copy=True), gate=np.array(free_gate, copy=True),
                            available_before=self.frame)

    def commit(self, command):
        if self.pending is None or "command" in self.pending:
            raise RuntimeError("Commit must occur exactly once before native actuation")
        self.pending["command"] = np.array(command, copy=True)
        lo, hi = self.forecast().advance(command)
        self.pending.update(predicted_force_lower=lo, predicted_force_upper=hi)

    def finish(self, velocity):
        row = self.pending
        if row is None or "command" not in row:
            raise RuntimeError("Motion received before command commitment")
        md = self.metadata
        box = last_force_box(row["before_velocity"], velocity, row["gate"], md["masses"], md["drags"],
            md["speeds"], dt=md["dt"])
        if not np.array_equal(box["trusted"], row["gate"]):
            raise RuntimeError("Noise-dependent speed gating would violate the declared contract")
        basic = self.basic.update(row["command"], box["lower"], box["upper"])
        evidence = self.evidence.update(row["command"], box["lower"], box["upper"], row["gate"])
        self.lower = np.where(evidence["valid"], np.maximum(basic["lower"][..., None], self.gain_edges[0]), np.inf)
        self.upper = np.where(evidence["valid"], np.minimum(basic["upper"][..., None], self.gain_edges[1]), -np.inf)
        if not (self.lower <= self.upper).any((-1, -2)).all():
            raise RuntimeError("Contradictory physical parameter sets, no reset")
        self.force_lower = np.maximum(row["predicted_force_lower"], box["lower"])
        self.force_upper = np.minimum(row["predicted_force_upper"], box["upper"])
        if not (self.force_lower <= self.force_upper).all():
            raise RuntimeError("Contradictory force memory, no reset")
        self.frame += 1
        row.update(after_velocity=np.array(velocity, copy=True), raw_force_lower=box["lower"], raw_force_upper=box["upper"],
            filtered_force_lower=self.force_lower.copy(), filtered_force_upper=self.force_upper.copy(),
            gain_lower_after=self.lower.copy(), gain_upper_after=self.upper.copy(), available_after=self.frame)
        self.rows.append(row)
        self.pending = None

    def arrays(self):
        keys = [k for k in self.rows[0] if k not in ("available_before", "available_after")]
        return {k: np.stack([r[k] for r in self.rows], axis=1) for k in keys}
