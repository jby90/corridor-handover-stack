"""Ordinary exact projected interval capture costs and nominal relaxations."""
from functools import lru_cache
from itertools import permutations, product
import numpy as np


@lru_cache(None)
def assignments(n):
    if not 1 <= n <= 5:
        raise ValueError('Finite original-task permutation enumeration supports1..5 robots')
    return np.array(list(permutations(range(n))), dtype=int)


def projected_cost(lower, upper, slots, target, center_tolerance, *, all_assignments=False):
    lower, upper, slots = np.broadcast_arrays(np.asarray(lower, float), np.asarray(upper, float), np.asarray(slots, float))
    if lower.ndim == 0 or lower.shape[-1] == 0 or np.any(lower > upper) or center_tolerance < 0:
        raise ValueError('Nonempty ordered intervals and a nonnegative center tolerance required')
    target = np.broadcast_to(np.asarray(target, float), lower.shape[:-1])
    if not all(np.isfinite(a).all() for a in (lower, upper, slots, target)):
        raise ValueError('Finite projected public model inputs required')
    n = lower.shape[-1]
    s = slots[..., assignments(n)]
    a, b = lower[..., None, :]-s, upper[..., None, :]-s
    required_sum = -slots.sum(-1)[..., None]
    cuts = np.sort(np.concatenate((a, b), axis=-1), axis=-1)
    left = cuts[..., :1]-np.abs(required_sum)[..., None]-1
    right = cuts[..., -1:]+np.abs(required_sum)[..., None]+1
    cuts = np.concatenate((left, cuts, right), axis=-1)
    # Balance inevitable positive and negative L1 errors; all breakpoints are known.
    residual = (np.maximum(a[..., None, :]-cuts[..., :, None], 0.).sum(-1)
                -np.maximum(cuts[..., :, None]-b[..., None, :], 0.).sum(-1)-required_sum[..., None])
    index = (residual <= 0).argmax(-1)[..., None]
    if np.any(index == 0):
        raise FloatingPointError('Invalid balance bracket')
    xl, xr = [np.take_along_axis(cuts, k, axis=-1)[..., 0] for k in (index-1, index)]
    fl, fr = [np.take_along_axis(residual, k, axis=-1)[..., 0] for k in (index-1, index)]
    if np.any(fl-fr <= 0):
        raise FloatingPointError('Unqualified balance interpolation')
    root = xl+fl*(xr-xl)/(fl-fr)
    low = np.maximum(lower.mean(-1), target-center_tolerance)[..., None]
    high = np.minimum(upper.mean(-1), target+center_tolerance)[..., None]
    center = np.clip(root, low, high)
    positive = np.maximum(a-center[..., None], 0.).sum(-1)
    negative = np.maximum(center[..., None]-b, 0.).sum(-1)
    value = np.maximum(2*positive-required_sum, 2*negative+required_sum)/n
    value = np.where(low <= high, np.maximum(0., value), np.inf)
    return value if all_assignments else value.min(-1)


def directions_and_weight(count=8):
    if not 1 <= count <= 12:
        raise ValueError('Small finite direction bank required')
    angles = np.arange(count)*np.pi/count
    directions = np.stack((np.cos(angles), np.sin(angles)), -1)
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    signs = np.array(list(product((-1., 1.), repeat=count)))
    constant = np.linalg.norm(signs@directions, axis=-1).max()
    return directions, 1/constant


def endpoint_intervals(positions, velocities, queue, gains, delays, horizon, directions):
    p, v, q, g, d, nu = [np.asarray(x) for x in (positions, velocities, queue, gains, delays, directions)]
    if p.ndim != 3 or p.shape[1:] != (5, 2) or v.shape != p.shape or q.shape != (*p.shape[:2], 3, 2):
        raise ValueError('Original five-robot batched public state/queue required')
    if g.shape != p.shape[:2] or d.shape != g.shape or nu.ndim != 2 or nu.shape[-1] != 2:
        raise ValueError('Point parameter and projection shapes do not match')
    if horizon < 0 or int(horizon) != horizon or np.any(g <= 0) or np.any(g > 1) or np.any((d < 0)|(d > 3)) or np.any(d != d.astype(int)):
        raise ValueError('Bounded positive nominal gains, integer delay0..3 and horizon required')
    if not all(np.isfinite(x).all() for x in (p, v, q, g, d, nu)) or np.any(np.abs(q) > 1):
        raise ValueError('Finite states and bounded own issued queue required')
    a, dt, beta = .75, .1, 1/150
    offset = p.astype(float)+dt*a*(1-a**horizon)/(1-a)*v
    radius = np.zeros_like(g, dtype=float)
    for step in range(horizon):
        age = horizon-step-1
        weight = beta+a*dt**2*(1-a**age)/(1-a)
        known = step < d
        source = np.clip(3+step-d.astype(int), 0, 2)
        force = g[..., None]*np.take_along_axis(q, source[..., None, None], axis=2)[..., 0, :]
        offset += np.where(known[..., None], weight*force, 0.)
        radius += np.where(known, 0., weight*g)
    middle = np.einsum('bna,da->bdn', offset, nu)
    halfwidth = radius[:, None, :]*np.abs(nu).sum(-1)[None, :, None]
    return middle-halfwidth, middle+halfwidth


def shape_bound(lower, upper, slots_2d, target_2d, center_tolerance, directions, weight):
    projected_slots = np.einsum('bna,da->bdn', slots_2d, directions)
    projected_target = np.einsum('ba,da->bd', target_2d, directions)
    values = projected_cost(lower, upper, projected_slots, projected_target, center_tolerance)
    return weight*values.sum(-1)
