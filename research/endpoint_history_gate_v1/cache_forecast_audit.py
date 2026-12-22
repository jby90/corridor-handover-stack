"""Isolate cache-observation effects in the fixed strong controller's mean model."""
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def clipped_normal_mean(mu, sigma):
    mu, sigma = np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float)
    sigma = np.broadcast_to(sigma, mu.shape)
    nonzero = sigma > 0
    divisor = np.where(nonzero, sigma, 1.)
    a, b = (-1-mu)/divisor, (1-mu)/divisor
    phi = lambda z: np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    value = mu*(ndtr(b)-ndtr(a))+divisor*(phi(a)-phi(b))-ndtr(a)+1-ndtr(b)
    return np.where(nonzero, value, np.clip(mu, -1., 1.))


def clipped_normal_second(mu, sigma):
    mu, sigma = np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float)
    sigma = np.broadcast_to(sigma, mu.shape)
    nonzero = sigma > 0
    divisor = np.where(nonzero, sigma, 1.)
    a, b = (-1-mu)/divisor, (1-mu)/divisor
    pa, pb = np.exp(-.5*a*a)/np.sqrt(2*np.pi), np.exp(-.5*b*b)/np.sqrt(2*np.pi)
    inside = ndtr(b)-ndtr(a)
    value = (mu*mu+divisor*divisor)*inside+2*mu*divisor*(pa-pb)
    value += divisor*divisor*(a*pa-b*pb)+ndtr(a)+1-ndtr(b)
    return np.where(nonzero, value, np.clip(mu, -1., 1.)**2)


def errors(error, mask):
    x = error[np.broadcast_to(mask[..., None], error.shape)]
    return dict(coordinates=int(x.size), rmse=float(np.sqrt(np.mean(x*x))),
                mae=float(np.abs(x).mean()), maximum=float(np.abs(x).max()))


def main():
    out = HERE / "cache_forecast_float64_audit.json"
    if out.exists():
        raise FileExistsError(out)
    frozen = ROOT / "research/projection_cost_contract_v1"
    native = frozen / "runs/mppi/native_run/strongest_arm"
    with np.load(frozen / "model_payloads.npz") as data:
        # These are the original controller's CAUSAL estimates, not true faults.
        gain_estimate = data["gains"].transpose(1, 0, 2)
        delay_estimate = data["delays"].transpose(1, 0, 2)
        cache_old = data["cache"].transpose(1, 0, 2, 3)
        hold_probability = data["hold_probability"].transpose(1, 0, 2)
        sigma = data["sigma"].transpose(1, 0, 2)
        sent = data["issued_first"].transpose(1, 0, 2, 3)
    with np.load(native / "execution.npz") as data:
        assert np.array_equal(sent, data["intended"])
    with np.load(HERE / "strong_reference_sets.npz") as data:
        lower, upper = data["lower"], data["upper"]
    cache_new = np.zeros_like(cache_old)
    cache_new[:, 1:] = ((lower+upper)/2)[:, :-1]
    delayed = np.empty_like(sent)
    for t in range(600):
        source = np.stack([sent[:, t-d] if t >= d else np.zeros_like(sent[:, t]) for d in range(4)], axis=2)
        index = np.broadcast_to(delay_estimate[:, t, :, None, None], (48, 5, 1, 2))
        delayed[:, t] = np.take_along_axis(source, index, axis=2).squeeze(2)
    fresh_mean = clipped_normal_mean(gain_estimate[..., None]*delayed, sigma[..., None])
    prediction_old = (1-hold_probability[..., None])*fresh_mean+hold_probability[..., None]*cache_old
    prediction_new = (1-hold_probability[..., None])*fresh_mean+hold_probability[..., None]*cache_new
    # Only now load true delivered forces, roles and realized hold events.
    with np.load(native / "execution.npz") as data:
        actual, held = data["delivered"], data["held"]
        faulty = (data["gains"] != 1.) | (data["delays"] != 0)
    previous_actual = np.zeros_like(actual)
    previous_actual[:, 1:] = actual[:, :-1]
    task = next(native.glob("task_preserving*.npz"))
    with np.load(task) as data:
        done = data["complete"]
    steps = done.argmax(1)+1
    active = np.broadcast_to((np.arange(600)[None] < steps[:, None])[:, :, None], held.shape)
    result = dict(
        intervention="only substitute completed-frame box midpoint for the planning cache",
        actual_controller_changed=False, same_gain_delay_hold_sigma=True,
        future_actual_hold_noise_not_used_by_predictions=True,
        predictive_quantity="analytic clipped-Gaussian mixture mean under the SAME estimated model",
        no_claim_this_is_the_true_conditional_mean=True,
        no_claim_full_future_MPC_or_task_performance_improved=True,
        fixed_reference="full refine_J on consumed development cohort", native_efficacy_jobs=0,
        numerical_boxes_not_certified=True, original_theory=False, groups={})
    for name, mask in (("active_all", active), ("active_faulty", active & faulty),
                       ("active_realized_hold", active & held)):
        result["groups"][name] = dict(
            robot_frames=int(mask.sum()),
            old_cache_error=errors(cache_old-previous_actual, mask),
            new_cache_error=errors(cache_new-previous_actual, mask),
            old_next_force_error=errors(prediction_old-actual, mask),
            new_next_force_error=errors(prediction_new-actual, mask))
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
