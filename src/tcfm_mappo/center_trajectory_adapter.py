"""Bounded center-trajectory tracking for a differential-drive base."""
import math


def track_center(position, yaw, reference_position, reference_velocity, previous,
                 *, dt=.1, position_gain=1.5, heading_gain=3., max_linear=.16,
                 max_angular=.8, max_acceleration=.3, max_angular_acceleration=1.6):
    values = (*position, yaw, *reference_position, *reference_velocity, *previous,
              dt, position_gain, heading_gain, max_linear, max_angular,
              max_acceleration, max_angular_acceleration)
    if not all(math.isfinite(x) for x in values):
        raise ValueError("finite tracking inputs required")
    if min(dt, position_gain, heading_gain, max_linear, max_angular,
           max_acceleration, max_angular_acceleration) <= 0:
        raise ValueError("positive parameters required")
    ux, uy = [reference_velocity[i]+position_gain*(reference_position[i]-position[i]) for i in range(2)]
    speed = math.hypot(ux, uy)
    error, sign = 0., 1.
    if speed > 1e-8:
        error = (math.atan2(uy, ux)-yaw+math.pi) % (2*math.pi)-math.pi
        # Reverse motion is feasible; avoid an unnecessary pi-radian turn.
        if abs(error) > math.pi/2:
            sign = -1.
            error -= math.copysign(math.pi, error)
    desired_v = sign*min(speed, max_linear)*max(0., math.cos(error))
    desired_w = max(-max_angular, min(max_angular, heading_gain*error))
    v = max(previous[0]-max_acceleration*dt, min(previous[0]+max_acceleration*dt, desired_v))
    w = max(previous[1]-max_angular_acceleration*dt, min(previous[1]+max_angular_acceleration*dt, desired_w))
    return dict(linear=max(-max_linear, min(max_linear, v)),
                angular=max(-max_angular, min(max_angular, w)),
                heading_error=error, requested_speed=speed,
                position_error=math.dist(position, reference_position), limited=speed > max_linear)
