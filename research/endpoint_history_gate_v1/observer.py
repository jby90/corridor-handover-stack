"""Sufficient endpoint branch; unknown branches remain physical force boxes."""
import numpy as np

from tcfm_mappo.joint_queue_fastpath import fast_trajectory_margins


def endpoint_branch(p0, v0, p3, v3, c0, c2, walls, *,
                    dt=.1, damping=.75, max_speed=.8, force_bound=1.,
                    radius=.07, wall_padding=1/150, margin=1e-5,
                    numerical_radius=1e-5):
    """Known mass=1 and three substeps. Result is conditional, not certified FP.

    p/v/C have robot-major shape (N,2). No latent action or parameter is input.
    C0/C2 must be evaluated with original joint-world batch/geometry semantics.
    """
    values = [np.asarray(x, dtype=float) for x in (p0, v0, p3, v3, c0, c2)]
    p0, v0, p3, v3, c0, c2 = values
    if any(x.shape != p0.shape for x in values) or p0.ndim != 2 or p0.shape[1] != 2:
        raise ValueError("Robot-major planar arrays required")
    if not all(np.isfinite(x).all() for x in values) or min(dt, max_speed, force_bound, numerical_radius, margin) <= 0:
        raise ValueError("Finite arrays and positive constants required")
    n, h = len(p0), dt/3
    input_radius = np.sqrt(2)*force_bound
    # World speed cap bounds every substep displacement, including contacts.
    no_boundary = (np.abs(p0)+dt*max_speed < 3-margin).all(-1)
    first_speed_upper = np.linalg.norm(damping*v0+h*c0, axis=-1)+h*input_radius
    first_all = bool((no_boundary & (first_speed_upper < max_speed-margin)).all())
    z = p0+h*damping*v0+h*h*c0
    p2 = p3-h*v3
    second_speed_upper = np.linalg.norm((p2-z)/h, axis=-1)+h*input_radius
    final_inside = np.linalg.norm(v3, axis=-1) < max_speed-margin
    gaps = fast_trajectory_margins(z[None], walls, radius, wall_padding)
    first, second = np.triu_indices(n, 1)
    center_radius = h*h*input_radius
    middle_free = np.ones(n, dtype=bool)
    for k, (i, j) in enumerate(zip(first, second)):
        if gaps[k] <= 2*center_radius+margin:
            middle_free[i] = middle_free[j] = False
    if walls:
        middle_free &= (gaps[len(first):].reshape(n, len(walls)) > center_radius+margin).all(-1)
    eligible = first_all & middle_free & (second_speed_upper < max_speed-margin) & final_inside
    consistency = p2-p0-h*damping*v0-h*v3-h*h*(c0-c2)
    # A fixed explicit consistency guard, not a proof of a sensor error budget.
    eligible &= np.max(np.abs(consistency), axis=-1) < margin
    proxy = ((v3-damping*v0)/h-c0-c2)/3
    lower, upper = np.full_like(proxy, -force_bound), np.full_like(proxy, force_bound)
    lower[eligible] = np.maximum(-force_bound, proxy[eligible]-numerical_radius)
    upper[eligible] = np.minimum(force_bound, proxy[eligible]+numerical_radius)
    inconsistent = (lower > upper).any(-1)
    # Do not silently downgrade a failed consistency to a fabricated point.
    return dict(eligible=eligible, lower=lower, upper=upper, inconsistent=inconsistent,
                middle_free=middle_free, first_all=first_all,
                first_speed_upper=first_speed_upper, second_speed_upper=second_speed_upper,
                endpoint_position_residual=consistency)
