import numpy as np
from research.B_upstream_projection_audit_v1.convex import system, nearest

TIE_BAND = 1e-8


def restore(a, b, active, nominal, minimum_slack):
    if minimum_slack < 0 or not np.isfinite(minimum_slack):
        raise ValueError('Invalid LP-reported slack')
    slack = float(minimum_slack) + TIE_BAND
    aa, bb, c, d = system(a, np.asarray(b, dtype=np.float64) - slack, active)
    point, dual, checks = nearest(c, d, np.asarray(nominal, dtype=np.float64).reshape(10))
    original_a, original_b, _, _ = system(a, b, active)
    violation = max(0., float((original_b-original_a@point).max()))
    assert violation <= slack + 1e-7
    assert np.abs(point).max() <= 1+1e-7
    return point, dual, checks, violation
