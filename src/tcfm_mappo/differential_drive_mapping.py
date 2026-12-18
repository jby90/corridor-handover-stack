"""Kinematic lookahead-point mapping, not a force or safety-filter adapter."""
import math


def velocity_to_twist(world_velocity, yaw, *, lookahead, max_linear, max_angular):
    """Map a desired POINT velocity to a bounded differential-drive twist.

    Uniform scaling preserves point-velocity direction. The chassis center cannot
    realize the point's lateral velocity; callers must not transfer a planar-force
    CBF guarantee through this mapping.
    """
    x, y = world_velocity
    if not all(math.isfinite(v) for v in (x, y, yaw, lookahead, max_linear, max_angular)):
        raise ValueError("finite inputs required")
    if min(lookahead, max_linear, max_angular) <= 0:
        raise ValueError("positive lookahead and limits required")
    c, s = math.cos(yaw), math.sin(yaw)
    linear = c*x+s*y
    angular = (-s*x+c*y)/lookahead
    scale = min(1., max_linear/max(abs(linear), 1e-12), max_angular/max(abs(angular), 1e-12))
    linear, angular = linear*scale, angular*scale
    center = (linear*c, linear*s)
    point = (center[0]-lookahead*angular*s, center[1]+lookahead*angular*c)
    return dict(linear=linear, angular=angular, scale=scale, center_velocity=center,
                point_velocity=point, center_tracking_residual=math.hypot(x-center[0], y-center[1]))
