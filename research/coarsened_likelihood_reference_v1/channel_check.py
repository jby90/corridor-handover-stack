"""Original actuator component only: not World simulation or complete missions."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'third_party/VMAS')]
from tcfm_mappo.heterogeneous_execution import HeterogeneousActuationChannel, FAULT_CONDITIONS
from research.coarsened_likelihood_reference_v1.observer import Observer
from research.causal_parameter_box_reference_v1.observer import Observer as Original
from research.multi_frame_risk_reference_v1.screen import write, digest


def main():
    assert not (HERE/'channel_results.json').exists()
    paths = [Path(__file__), HERE/'observer.py', HERE/'PROTOCOL.md',
             ROOT/'src/tcfm_mappo/heterogeneous_execution.py',
             ROOT/'research/causal_parameter_box_reference_v1/observer.py']
    lock = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    write(HERE/'channel_input_lock.json', lock)
    n, h, seed = 192, 600, 2026110306
    channel = HeterogeneousActuationChannel(FAULT_CONDITIONS['dual_mixed'], h, n, 5, seed=seed)
    observer, original = Observer(n), Original(n)
    truth_g, truth_d = channel.gains.numpy().copy(), channel.delays.numpy().copy()
    faulty = (truth_g < 1) | (truth_d > 0)
    rng = np.random.default_rng(seed)
    observed = np.zeros((n, 5, 2))
    history, lost, previous_lost = [], np.zeros(n, bool), np.zeros(n, bool)
    widths = {}
    started = time.perf_counter()
    torch.set_num_threads(1)
    for t in range(h):
        command = (.8*np.tanh(.6*np.sin(t/9)+.3*observed+.25*rng.normal(size=observed.shape))).astype(np.float32)
        history.append(command)
        force, _ = channel.apply(torch.as_tensor(command))
        # A declared synthetic bounded measurement error, not a sensor claim.
        observed = force.numpy().astype(float)+rng.uniform(-2e-6, 2e-6, observed.shape)
        lo, hi = np.clip(observed-2e-5, -1, 1), np.clip(observed+2e-5, -1, 1)
        current = observer.observe(t, lo, hi, np.stack(history), np.ones(n, bool))
        old = original.observe(t, lo, hi, np.stack(history), np.ones(n, bool))
        index = truth_d[..., None]
        lower = np.take_along_axis(current['lower'], index, axis=2).squeeze(2)
        upper = np.take_along_axis(current['upper'], index, axis=2).squeeze(2)
        old_lower = np.take_along_axis(old['lower'], index, axis=2).squeeze(2)
        old_upper = np.take_along_axis(old['upper'], index, axis=2).squeeze(2)
        lost |= ((faulty & ((truth_g < lower) | (truth_g > upper))).any(1))
        previous_lost |= (faulty & ((truth_g < old_lower) | (truth_g > old_upper))).any(1)
        if t in (9, 29, 99, 149, 199, 599):
            widths[str(t+1)] = dict(new_mean_true_delay_gain_hull_width=float((upper-lower)[faulty].mean()),
                                    old_mean_true_delay_gain_width=float((old_upper-old_lower)[faulty].mean()),
                                    false_exclusion_missions=int(lost.sum()))
        if (t+1) % 100 == 0:
            print(dict(channel_frames=t+1, false_exclusions=int(lost.sum()), elapsed_seconds=time.perf_counter()-started), flush=True)
    assert lock == {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    pvalue = float(binom.sf(int(lost.sum())-1, n, .001))
    result = dict(complete=True, adaptive_channel_trajectories=n, frames_per_trajectory=h,
                  original_noise_sigma=.04, original_hold_probability=.15, original_failed_gain=.4,
                  original_failed_delay=3, false_exclusion_trajectories=int(lost.sum()),
                  old_false_exclusion_trajectories=int(previous_lost.sum()),
                  nominal_per_trajectory_alpha=.001, upper_violation_rejection_pvalue=pvalue,
                  coverage_not_rejected=pvalue >= .01, widths=widths,
                  bounded_measurement_error_synthetic=True, all_true_parameters_evaluation_only=True,
                  new_native_worlds=0, new_full_missions=0, original_theory=False,
                  independent_superiority=False, elapsed_seconds=time.perf_counter()-started)
    write(HERE/'channel_results.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
