"""Enforce the consecutive-prefix contract required by the lower-process proof."""
import numpy as np
from research.coarsened_likelihood_reference_v1.observer import Observer as Original


class Observer(Original):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stopped = np.zeros(self.e, bool)

    def observe(self, frame, lower, upper, issued_prefix, eligible):
        eligible = np.asarray(eligible, bool)
        if eligible.shape != (self.e,):
            raise ValueError('One eligibility flag per original task required')
        if np.any(eligible & self.stopped):
            raise ValueError('Stopped trajectories cannot reactivate with a stale previous-force box')
        result = super().observe(frame, lower, upper, issued_prefix, eligible)
        self.stopped |= ~eligible
        return result
