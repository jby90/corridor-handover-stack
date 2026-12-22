"""Causal nominal-role elimination using the public fixed-fault-count contract."""
import numpy as np

from research.runtime_execution_sets_v1.state import ActualExecutionState, ForecastEnvelope


class CalibratedForecast(ForecastEnvelope):
    def __init__(self, *args, healthy, **kwargs):
        super().__init__(*args, **kwargs)
        self.healthy = np.array(healthy, dtype=bool, copy=True)

    def clone(self):
        return CalibratedForecast(self.lower, self.upper, self.force_lower, self.force_upper, self.history,
            self.frame, healthy=self.healthy)

    def advance_box(self, command_lower, command_upper):
        super().advance_box(command_lower, command_upper)
        self.force_lower[self.healthy] = np.asarray(command_lower)[self.healthy]
        self.force_upper[self.healthy] = np.asarray(command_upper)[self.healthy]
        return self.force_lower.copy(), self.force_upper.copy()


class CalibratedState(ActualExecutionState):
    def __init__(self, episodes, robots, metadata, device="cuda:0", failed_count=2):
        super().__init__(episodes, robots, metadata, device=device)
        if not 0 < failed_count < robots:
            raise ValueError("A fixed public nontrivial fault count is required")
        self.failed_count = failed_count
        self.excluded_nominal = np.zeros((episodes, robots), dtype=bool)

    @property
    def healthy(self):
        return (self.excluded_nominal.sum(-1) == self.failed_count)[:, None] & ~self.excluded_nominal

    def finish(self, velocity):
        super().finish(velocity)
        row = self.rows[-1]
        excluded = ((row["command"] < row["raw_force_lower"]) | (row["command"] > row["raw_force_upper"])).any(-1)
        self.excluded_nominal |= excluded
        if (self.excluded_nominal.sum(-1) > self.failed_count).any():
            raise RuntimeError("Public fault-count/motion observation contract contradicted")

    def forecast(self):
        lo, hi, flo, fhi = self.lower.copy(), self.upper.copy(), self.force_lower.copy(), self.force_upper.copy()
        healthy = self.healthy
        lo[healthy], hi[healthy] = np.inf, -np.inf
        for e, r in np.argwhere(healthy):
            lo[e, r, 0, 0] = hi[e, r, 0, 0] = 1.
            previous = self.basic.history[-1][e, r] if self.basic.history else np.zeros(2)
            flo[e, r] = fhi[e, r] = previous
        return CalibratedForecast(lo, hi, flo, fhi, [(c, c) for c in self.basic.history[-3:]], self.frame,
            healthy=healthy)
