"""Motion-only free-flight exclusion gate; a baseline contract, not novelty."""
import numpy as np

from tcfm_mappo.joint_queue_fastpath import fast_trajectory_margins


def displacement_bound(velocity, masses, drags, max_speeds, *, dt=.1, substeps=3, component_force=1.):
    if dt <= 0 or substeps < 1 or component_force <= 0:
        raise ValueError("Positive dynamics parameters required")
    masses, drags, max_speeds = map(np.asarray, (masses, drags, max_speeds))
    if np.any(masses <= 0) or np.any((drags < 0) | (drags >= 1)):
        raise ValueError("Invalid masses or drag")
    free = dt * (1 - drags) * np.linalg.norm(velocity, axis=-1)
    free += dt ** 2 * (substeps + 1) / (2 * substeps) * np.sqrt(2) * component_force / masses
    return np.minimum(free, dt * max_speeds)


def interaction_free_gate(positions, velocities, walls, masses, drags, max_speeds,
                          *, radius=.07, padding=0., dt=.1, substeps=3, numerical_margin=1e-5):
    """Exclude a first contact using only interval-start geometry and motion.

    Walls must remain fixed within the frame; no gravity/friction/exogenous
    force; normalized actuator force in [-1,1]^2. Box/line padding is conservative.
    This gate does not look at realized forces, holds, identities or future data.
    """
    bound = displacement_bound(velocities, masses, drags, max_speeds, dt=dt, substeps=substeps)
    geometry = fast_trajectory_margins(np.asarray(positions)[None], walls, radius, padding)
    n = len(positions)
    first, second = np.triu_indices(n, 1)
    safe = np.ones(n, dtype=bool)
    pairs = len(first)
    for k, (i, j) in enumerate(zip(first, second)):
        if geometry[k] <= bound[i] + bound[j] + numerical_margin:
            safe[i] = safe[j] = False
    if walls:
        # Both geometry helpers group robot first, wall second.
        wall_margins = geometry[pairs:].reshape(n, len(walls)).T
        safe &= (wall_margins > bound[None] + numerical_margin).all(0)
    # An excluded neighbour may receive external contact impulses. Only members
    # of the remaining free set may share the tighter free-motion bound.
    while True:
        previous = safe.copy()
        for k, (i, j) in enumerate(zip(first, second)):
            if safe[i] and geometry[k] <= bound[i] + (bound[j] if previous[j] else dt * max_speeds[j]) + numerical_margin:
                safe[i] = False
            if safe[j] and geometry[k] <= bound[j] + (bound[i] if previous[i] else dt * max_speeds[i]) + numerical_margin:
                safe[j] = False
        if np.array_equal(previous, safe):
            break
    return safe, bound


def force_from_motion(before, after, masses, drags, *, dt=.1):
    return np.asarray(masses)[..., None] * (
        np.asarray(after, dtype=float) - (1 - np.asarray(drags)[..., None]) * np.asarray(before, dtype=float)) / dt


def last_force_box(before, after, certified_free, masses, drags, max_speeds,
                   *, dt=.1, speed_margin=1e-4, numerical_radius=1e-5):
    """Expose unavailable force as [-1,1]^2, not a fabricated point estimate.

    Radius is an explicit numerical allowance, NOT a sensor confidence bound or
    a machine-verified floating-point interval proof.
    """
    proxy = force_from_motion(before, after, masses, drags, dt=dt)
    trusted = np.asarray(certified_free) & (np.linalg.norm(after, axis=-1) < np.asarray(max_speeds) - speed_margin)
    lower, upper = np.full_like(proxy, -1.), np.full_like(proxy, 1.)
    lower[trusted] = np.maximum(-1., proxy[trusted] - numerical_radius)
    upper[trusted] = np.minimum(1., proxy[trusted] + numerical_radius)
    inconsistent = trusted & (lower > upper).any(-1)
    return dict(proxy=proxy, trusted=trusted, lower=lower, upper=upper, inconsistent=inconsistent)
