"""Coordinate-safe resampling of a robot-frame Gazebo scan into world rays."""
import math


def resample_world_scan(ranges, angle_min, angle_increment, yaw, n_rays, max_range):
    if n_rays <= 0 or angle_increment <= 0 or max_range <= 0 or not ranges:
        raise ValueError("invalid scan geometry")
    count = len(ranges)
    result = []
    for ray in range(n_rays):
        world_angle = 2*math.pi*ray/n_rays
        local_angle = (world_angle-yaw-angle_min) % (2*math.pi)
        center = int(round(local_angle/angle_increment)) % count
        candidates = []
        for offset in (-1, 0, 1):
            value = float(ranges[(center+offset) % count])
            if math.isfinite(value) and value > 0:
                candidates.append(min(value, max_range))
        result.append(min(candidates) if candidates else max_range)
    return result
