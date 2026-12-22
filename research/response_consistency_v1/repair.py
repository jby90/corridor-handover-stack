"""Ordinary same-information reference repairs, not a new control theory."""
import numpy as np

from research.endpoint_history_gate_v1.cache_forecast_audit import clipped_normal_mean


def predictive_box(delayed, valid, gain_lower, gain_upper, cache_lower, cache_upper,
                   known_healthy, current_command, *, sigma_upper=.04, hold_upper=.15):
    """Gaussian mean bounds; all arguments precede the predicted disturbance.

    delayed: (..., D, 2); valid: (..., D, K). Gain edges length K.
    Gaussian clipped mean is monotone in mu; for fixed sign(mu), extrema in
    sigma in [0,sigma_upper] occur at its endpoints.
    """
    x, valid = np.asarray(delayed, dtype=float), np.asarray(valid, dtype=bool)
    if x.shape[-1] != 2 or x.shape[:-1] != valid.shape[:-1]:
        raise ValueError("Delay and planar response dimensions do not match")
    if not valid.any((-1, -2)).all():
        raise ValueError("No valid parameter modes; no reset")
    if not 0 <= sigma_upper or not 0 <= hold_upper <= 1:
        raise ValueError("Invalid Gaussian/hold contract")
    lo_g = np.min(np.where(valid, np.asarray(gain_lower), np.inf), axis=-1)
    hi_g = np.max(np.where(valid, np.asarray(gain_upper), -np.inf), axis=-1)
    mode = valid.any(-1)
    a, b = np.where(mode, lo_g, 0.)[..., None]*x, np.where(mode, hi_g, 0.)[..., None]*x
    mu_lo = np.min(np.where(mode[..., None], np.minimum(a, b), np.inf), axis=-2)
    mu_hi = np.max(np.where(mode[..., None], np.maximum(a, b), -np.inf), axis=-2)
    fresh_lo = np.minimum(np.clip(mu_lo, -1, 1), clipped_normal_mean(mu_lo, sigma_upper))
    fresh_hi = np.maximum(np.clip(mu_hi, -1, 1), clipped_normal_mean(mu_hi, sigma_upper))
    lo = np.minimum(fresh_lo, (1-hold_upper)*fresh_lo+hold_upper*np.asarray(cache_lower))
    hi = np.maximum(fresh_hi, (1-hold_upper)*fresh_hi+hold_upper*np.asarray(cache_upper))
    known = np.asarray(known_healthy, dtype=bool)[..., None]
    lo, hi = np.where(known, current_command, lo), np.where(known, current_command, hi)
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or (lo > hi).any():
        raise ValueError("Invalid predictive mean interval")
    return lo, hi


def closest_response(delayed, valid, gain_lower, gain_upper, original_gain, original_delay):
    """Projection onto union of one-step nominal gain/delay segments.

    NOT a convex projection and NOT guaranteed to reduce true prediction error.
    Does not install the selected g/d into any multi-step or actual controller.
    """
    x = np.asarray(delayed, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    original_gain, original_delay = np.asarray(original_gain), np.asarray(original_delay)
    target = np.take_along_axis(x, original_delay[..., None, None], axis=-2).squeeze(-2)*original_gain[..., None]
    norm = (x*x).sum(-1)
    dot = (x*target[..., None, :]).sum(-1)
    unconstrained = np.where(norm > 0, dot/np.where(norm > 0, norm, 1.), original_gain[..., None])
    g = np.clip(unconstrained[..., None], gain_lower, gain_upper)
    response = g[..., None]*x[..., :, None, :]
    cost = ((response-target[..., None, None, :])**2).sum(-1)
    cost = np.where(valid, cost, np.inf)
    if not np.isfinite(cost.min((-1, -2))).all():
        raise ValueError("No candidate response")
    k = valid.shape[-1]
    index = cost.reshape(*cost.shape[:-2], -1).argmin(-1)
    delay, bin_id = index//k, index % k
    selected = np.take_along_axis(g.reshape(*g.shape[:-2], -1), index[..., None], -1).squeeze(-1)
    return selected, delay, cost.min((-1, -2))


def parameter_projection(valid, gain_lower, gain_upper, original_gain, original_delay):
    """Ordinary normalized parameter-space projection, before choosing a command."""
    valid = np.asarray(valid, dtype=bool)
    gain = np.clip(np.asarray(original_gain)[..., None, None], gain_lower, gain_upper)
    gain = np.broadcast_to(gain, valid.shape)
    delay_grid = np.arange(valid.shape[-2])
    gain_scale = float(np.max(gain_upper)-np.min(gain_lower))
    delay_scale = max(1, valid.shape[-2]-1)
    cost = ((gain-np.asarray(original_gain)[..., None, None])/gain_scale)**2
    cost += ((delay_grid-np.asarray(original_delay)[..., None])[..., :, None]/delay_scale)**2
    cost = np.where(valid, cost, np.inf)
    if not np.isfinite(cost.min((-1, -2))).all():
        raise ValueError("No valid parameter mode")
    k = valid.shape[-1]
    selected = cost.reshape(*valid.shape[:-2], -1).argmin(-1)
    selected_gain = np.take_along_axis(gain.reshape(*valid.shape[:-2], -1), selected[..., None], -1).squeeze(-1)
    return selected_gain, selected//k
