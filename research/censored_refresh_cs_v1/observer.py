"""Time-uniform gain/delay confidence sets under clipped Gaussian refreshes.

Exact continuous delivered-force telemetry is assumed in the mathematical
model. The finite-precision gate is a simulator diagnostic, not a sensor model.
"""

import numpy as np
from scipy.special import ndtr


def clipped_gaussian_mean(mu, sigma):
    mu = np.asarray(mu, dtype=float)
    if sigma <= 0:
        return np.clip(mu, -1, 1)
    a, b = (-1-mu)/sigma, (1-mu)/sigma
    phi_a, phi_b = np.exp(-.5*a*a)/np.sqrt(2*np.pi), np.exp(-.5*b*b)/np.sqrt(2*np.pi)
    return mu*(ndtr(b)-ndtr(a))+sigma*(phi_a-phi_b)-ndtr(a)+ndtr(-b)


def refresh_design(sent, delivered, stop, max_delay=3):
    """Drop predictable ambiguous corners; detect refreshes a.s. otherwise.

    If at least one previous component is interior, equality after a Gaussian
    refresh has probability zero. Current unequal deliveries reveal refreshes.
    The corner eligibility decision depends only on previous telemetry.
    """
    if stop < 1 or stop > len(sent) or stop > len(delivered):
        raise ValueError("Invalid causal prefix")
    x, y, indices = [], [], []
    for t in range(stop):
        previous = delivered[t-1] if t else np.zeros(2)
        eligible = np.any(np.abs(previous) < 1-1e-6)
        if not eligible or np.array_equal(delivered[t], previous):
            continue
        for axis in range(2):
            x.append([sent[t-d, axis] if t >= d else 0. for d in range(max_delay+1)])
            y.append(delivered[t, axis])
        indices.append(t)
    return np.asarray(x).reshape(-1, max_delay+1), np.asarray(y), indices


def confidence_modes(sent, delivered, stop, *, alpha=.001, sigma=.04, ridge=1., gain_bounds=(.4, 1.), grid_width=.001):
    x, y, indices = refresh_design(sent, delivered, stop)
    v = x.T@x
    a = v+ridge*np.eye(x.shape[1])
    chol = np.linalg.cholesky(a)
    logdet = np.linalg.slogdet(a/ridge)[1]
    boundary = sigma*np.sqrt(2*np.log(1/alpha)+logdet)
    lo, hi = gain_bounds
    cells = int(np.ceil((hi-lo)/grid_width))
    width = (hi-lo)/cells
    centers = lo+(np.arange(cells)+.5)*width
    modes = []
    for delay in range(x.shape[1]):
        means = clipped_gaussian_mean(x[:, delay, None]*centers[None], sigma)
        score = x.T @ (y[:, None]-means)
        norm = np.sqrt(np.sum(np.linalg.solve(chol, score)**2, axis=0))
        # ||A^-1/2 X^T diag(m') x_d|| <= ||x_d|| because 0 <= m' <= 1.
        lipschitz = float(np.sqrt(v[delay, delay]))
        keep = norm <= boundary+lipschitz*width/2+1e-12
        if keep.any():
            modes.append(dict(delay=delay, lower=float(max(lo, centers[keep][0]-width/2)),
                upper=float(min(hi, centers[keep][-1]+width/2))))
    return dict(modes=modes, refresh_steps=indices, observations=len(y), alpha=alpha,
        boundary=float(boundary), logdet=float(logdet), grid_outer_cover=True)


def fleet_confidence(sent, delivered, stop, *, max_faults=2, **kwargs):
    sent, delivered = np.asarray(sent), np.asarray(delivered)
    if sent.shape != delivered.shape or sent.ndim != 3 or sent.shape[-1] != 2:
        raise ValueError("Expected [time, robot, coordinate] arrays")
    healthy = [bool(np.all(np.abs(delivered[:stop, i]-np.clip(sent[:stop, i], -1, 1)) <= 1e-7))
        for i in range(sent.shape[1])]
    required = [i for i, value in enumerate(healthy) if not value]
    rows = []
    for i, value in enumerate(healthy):
        healthy_only = value and len(required) == max_faults
        row = dict(healthy_possible=value, healthy_only_after_budget=healthy_only)
        if healthy_only:
            row.update(modes=[], observations=0)
        else:
            row.update(confidence_modes(sent[:, i], delivered[:, i], stop, **kwargs))
        rows.append(row)
    consistent = len(required) <= max_faults and all(r["healthy_possible"] or r["modes"] for r in rows)
    return dict(consistent=consistent, required_faults=required, robots=rows)
