"""Ordinary likelihood-ratio confidence reference for interval force observations."""
import numpy as np
from scipy.special import log_ndtr


def fresh_log_ratio_lower(lower, upper, null_lower, null_upper, alternative_mean, sigma=.04):
    """Coordinatewise lower ratios include continuous parts AND clipping atoms."""
    if sigma <= 0:
        raise ValueError('A known positive fresh-noise sigma is required')
    l, u, ml, mu, q = np.broadcast_arrays(lower, upper, null_lower, null_upper, alternative_mean)
    if not all(np.isfinite(a).all() for a in (l, u, ml, mu, q)):
        raise ValueError('Finite model means and observation intervals required')
    if np.any(l > u) or np.any(l < -1) or np.any(u > 1) or np.any(ml > mu):
        raise ValueError('Ordered bounded observations and ordered null means required')
    # Minimizing the Gaussian log ratio over the null mean interval gives a
    # concave, piecewise-quadratic function of x, so only interval ends matter.
    value = np.full(l.shape, np.inf)
    interior = (l < 1) & (u > -1)
    for x in (l, u):
        nearest = np.clip(x, ml, mu)
        ratio = ((x-nearest)**2-(x-q)**2)/(2*sigma**2)
        value = np.where(interior, np.minimum(value, ratio), value)
    if np.any(l == -1):
        left = log_ndtr((-1-q)/sigma)-log_ndtr((-1-ml)/sigma)
        value = np.where(l == -1, np.minimum(value, left), value)
    if np.any(u == 1):
        right = log_ndtr((q-1)/sigma)-log_ndtr((mu-1)/sigma)
        value = np.where(u == 1, np.minimum(value, right), value)
    return value


def log_factor(lower, upper, previous_lower, previous_upper, commands, gain_lower, gain_upper,
               alternative_mean, *, sigma=.04, null_mixture=.5):
    if not 0 < null_mixture < 1:
        raise ValueError('A strictly positive null mixture protects finite log wealth')
    a = commands[..., None, :]
    m1, m2 = a*gain_lower[..., None], a*gain_upper[..., None]
    terms = fresh_log_ratio_lower(lower[..., None, None, :], upper[..., None, None, :],
                                 np.minimum(m1, m2), np.maximum(m1, m2),
                                 alternative_mean[..., None, None, :], sigma)
    fresh = np.sum(terms, axis=-1)
    mixed = np.logaddexp(np.log(null_mixture), np.log1p(-null_mixture)+fresh)
    overlap = ((lower <= previous_upper) & (upper >= previous_lower)).all(-1)
    # At an unknown held atom, or a corner shared with a fresh clipped atom,
    # the full transition ratio is at least min(1, fresh mixture ratio).
    return np.where(overlap[..., None, None], np.minimum(0., mixed), mixed)


class Observer:
    def __init__(self, environments, *, alpha=.001, cells=64, sigma=.04):
        if not 0 < alpha < 1 or cells < 1 or sigma <= 0:
            raise ValueError('Valid confidence level, finite partition and fresh noise required')
        self.e, self.alpha, self.cells, self.sigma = environments, alpha, cells, sigma
        self.edges = np.linspace(0., 1., cells+1)
        self.log_wealth = np.zeros((environments, 5, 4, cells))
        self.rejected = np.zeros_like(self.log_wealth, dtype=bool)
        self.threshold = np.log(5/alpha)
        self.previous_lower = np.zeros((environments, 5, 2))
        self.previous_upper = np.zeros_like(self.previous_lower)
        self.healthy_possible = np.ones((environments, 5), bool)
        self.suu = np.full((environments, 5, 4), .01)
        self.suf = np.full_like(self.suu, .005)
        self.last_frame = -1

    def observe(self, frame, lower, upper, issued_prefix, eligible):
        lo, hi = np.asarray(lower, float), np.asarray(upper, float)
        history, eligible = np.asarray(issued_prefix, float), np.asarray(eligible, bool)
        shape = (self.e, 5, 2)
        if lo.shape != shape or hi.shape != shape or eligible.shape != (self.e,):
            raise ValueError('Original five-robot public batch required')
        if history.shape != (frame+1, *shape) or frame != self.last_frame+1:
            raise ValueError('Require each issued prefix once in causal frame order')
        if not all(np.isfinite(x).all() for x in (lo, hi, history)):
            raise ValueError('Finite public inputs required')
        if np.any(lo > hi) or np.any(lo < -1) or np.any(hi > 1) or np.any(np.abs(history) > 1):
            raise ValueError('Ordered observation boxes and bounded commands required')
        commands = np.stack([history[frame-d] if frame >= d else np.zeros(shape) for d in range(4)], axis=2)
        # Predict BEFORE learning from the current force interval. Biased or
        # imperfect plug-in estimates affect power, not null validity.
        estimate = np.clip(self.suf/self.suu, 0, 1)
        score = estimate**2*self.suu-2*estimate*self.suf
        delay = np.argmin(score, axis=2)
        selected = np.take_along_axis(commands, delay[..., None, None], axis=2).squeeze(2)
        selected_gain = np.take_along_axis(estimate, delay[..., None], axis=2).squeeze(2)
        prediction = selected*selected_gain[..., None]
        factors = log_factor(lo, hi, self.previous_lower, self.previous_upper, commands,
                             self.edges[:-1], self.edges[1:], prediction, sigma=self.sigma)
        self.log_wealth += np.where(eligible[:, None, None, None], factors, 0.)
        self.rejected |= self.log_wealth > self.threshold
        fresh = ((lo > self.previous_upper) | (hi < self.previous_lower)).any(-1) & eligible[:, None]
        midpoint = (lo+hi)/2
        self.suu += np.where(fresh[..., None], np.square(commands).sum(-1), 0.)
        self.suf += np.where(fresh[..., None], (commands*midpoint[..., None, :]).sum(-1), 0.)
        self.healthy_possible &= ~eligible[:, None] | ((lo <= history[-1]) & (history[-1] <= hi)).all(-1)
        self.previous_lower = np.where(eligible[:, None, None], lo, self.previous_lower)
        self.previous_upper = np.where(eligible[:, None, None], hi, self.previous_upper)
        self.last_frame = frame
        retained = ~self.rejected
        lower_gain = np.where(retained, self.edges[:-1], np.inf).min(-1)
        upper_gain = np.where(retained, self.edges[1:], -np.inf).max(-1)
        possible = retained.any(-1)
        lower_gain, upper_gain = np.where(possible, lower_gain, 1.), np.where(possible, upper_gain, 0.)
        forced = ~self.healthy_possible
        any_fault = possible.any(-1)
        inconsistent = (forced & ~any_fault).any(-1) | (forced.sum(-1) > 2)
        healthy = self.healthy_possible & ((forced.sum(-1) == 2)[:, None] | ~any_fault)
        return dict(lower=lower_gain, upper=upper_gain, delay_possible=possible,
                    healthy_possible=self.healthy_possible.copy(), certified_healthy=healthy,
                    inconsistent=inconsistent, definitely_fresh=fresh,
                    predictor_gain=selected_gain, predictor_delay=delay,
                    surviving_cells=retained.sum(-1))
