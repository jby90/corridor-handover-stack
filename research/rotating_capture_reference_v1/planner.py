"""Standard constant-angular-rate terminal forecast, frozen SCP underneath."""
import time
import numpy as np
from research.causal_capture_planning_reference_v1.planner import validate, plan_horizon as frozen_plan


def forecast_context(context, horizon):
    c = validate(context)
    angle = c['wall_angles_history'][:, 0]
    omega = float(np.arctan2(np.sin(angle[1]-angle[0]), np.cos(angle[1]-angle[0])))
    phase = float(horizon)*omega
    rotation = np.array([[np.cos(phase), -np.sin(phase)], [np.sin(phase), np.cos(phase)]])
    c['slots'] = c['slots']@rotation.T
    return c, omega


def query(payload):
    context, horizon = payload
    started = time.perf_counter()
    predicted, omega = forecast_context(context, horizon)
    result, plan = frozen_plan(predicted, horizon)
    result.update(angular_increment_per_frame=omega, terminal_rotation_from_public_slot_basis=omega*horizon,
        terminal_prediction_is_causal_not_actual_future=True,
        elapsed_with_terminal_prediction_seconds=time.perf_counter()-started)
    return result, plan
