"""Ordinary face classification: side-wall points are not end-face evidence."""

import numpy as np

from .scan_geometry import lines


def end_faces(points, lower_y, upper_y, config):
    if lower_y is None or upper_y is None:
        return []
    # In this rectangular-wall prior, a front/back face has transverse support
    # outside the aperture; coincident inner-wall returns cannot establish it.
    lower = points[points[:, 1] < lower_y - config.voxel]
    upper = points[points[:, 1] > upper_y + config.voxel]
    return sorted([x for side in (lower, upper) for x, _, _ in lines(side, 0, config)])
