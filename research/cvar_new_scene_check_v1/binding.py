import numpy as np
from research.scenario_cvar_native_pilot_v1.binding import BatchProjection as Original


def padded(history, command):
    return [np.zeros_like(command) for _ in range(max(0, 3-len(history)))]+list(history[-3:])


class BatchProjection(Original):
    def __call__(self, *args, **kwargs):
        values = list(args)
        values[2] = padded(values[2], values[3])
        return super().__call__(*values, **kwargs)
