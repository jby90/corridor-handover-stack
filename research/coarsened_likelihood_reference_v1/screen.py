"""Both full consumed histories; truth is used only after the public update."""
from pathlib import Path
import time
import numpy as np
from research.coarsened_likelihood_reference_v1.observer import Observer
from research.causal_parameter_box_reference_v1.observer import Observer as Original
from research.multi_frame_risk_reference_v1.screen import ROOT, load, write, digest
from research.mission_clearance_reference_v1.metrics import active_mask

HERE = Path(__file__).resolve().parent
COHORTS = {
    'raw22': ROOT/'research/projection_cost_contract_v1/runs/mppi',
    'feedback': ROOT/'research/innovation_feedback_reference_v1/runs/feedback',
}


def main():
    assert not (HERE/'screen_results.json').exists()
    paths = [Path(__file__), HERE/'observer.py', HERE/'PROTOCOL.md',
             ROOT/'research/causal_parameter_box_reference_v1/observer.py']
    cohorts = {}
    for label, root in COHORTS.items():
        native = root/'native_run' if label != 'raw22' else root/'native_run'
        arm = native/'strongest_arm'
        task = next(arm.glob('task_preserving*.npz'))
        paths += [native/'hook_commands.npz', arm/'native_substeps.npz', arm/'execution.npz', task]
        cohorts[label] = dict(native=native, arm=arm, task=task)
    lock = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    write(HERE/'screen_input_lock.json', lock)
    report = dict(complete=True, cohorts={}, consumed_trajectories=96, new_native_worlds=0,
                  new_full_missions=0, original_theory=False, independent_superiority=False,
                  parameter_sets_not_combined_without_alpha_allocation=True)
    saved = {}
    start = time.perf_counter()
    for label, paths_by_kind in cohorts.items():
        native_root, arm = paths_by_kind['native'], paths_by_kind['arm']
        hook, task = load(native_root/'hook_commands.npz'), load(paths_by_kind['task'])
        native, truth = load(arm/'native_substeps.npz'), load(arm/'execution.npz')
        _, _, active = active_mask(task['complete'])
        contact = ((native['contact'] > 0).any(-1) | (native['endpoint'] > 0)) & active
        first_contact = np.where(contact.any(1), contact.argmax(1), 600)
        issued = hook['after'].transpose(1, 0, 2, 3)
        current, old = Observer(48), Original(48)
        g, delay = truth['gains'][:, 0], truth['delays'][:, 0]
        faulty = (g < 1) | (delay > 0)
        counts = dict(precontact_roots=0, cache_box_misses=0, new_parameter_exclusions=0,
                      old_parameter_exclusions=0, new_inconsistent_roots=0, old_inconsistent_roots=0,
                      new_true_delay_exclusions=0, old_true_delay_exclusions=0)
        rows = []
        for t in range(1, 600):
            proxy = (hook['velocity'][:, t].astype(float)-.75*hook['velocity'][:, t-1].astype(float))/.1
            lo, hi = np.clip(proxy-2e-5, -1, 1), np.clip(proxy+2e-5, -1, 1)
            reject = (np.abs(proxy) > 1+2e-5).any(-1)
            lo[reject], hi[reject] = -1., 1.
            # Completion is public. Contact/fault/cache labels are not inputs.
            out = current.observe(t-1, lo, hi, issued[:t], active[:, t])
            previous = old.observe(t-1, lo, hi, issued[:t], active[:, t])
            valid = active[:, t] & (t <= first_contact)
            counts['precontact_roots'] += int(valid.sum())
            counts['cache_box_misses'] += int((((truth['delivered'][:, t-1] < lo) |
                                                (truth['delivered'][:, t-1] > hi)).any((1, 2)) & valid).sum())
            means, possibilities = {}, {}
            for name, obj in (('new', out), ('old', previous)):
                lower = np.take_along_axis(obj['lower'], delay[..., None], axis=2).squeeze(2)
                upper = np.take_along_axis(obj['upper'], delay[..., None], axis=2).squeeze(2)
                excluded = faulty & ((g < lower) | (g > upper))
                counts[name+'_parameter_exclusions'] += int((excluded & valid[:, None]).sum())
                counts[name+'_true_delay_exclusions'] += int((faulty & (lower > upper) & valid[:, None]).sum())
                counts[name+'_inconsistent_roots'] += int((obj['inconsistent'] & valid).sum())
                width = np.where(lower <= upper, upper-lower, np.nan)
                means[name] = width
                possibilities[name] = (obj['lower'] <= obj['upper']).sum(-1)
            if t in (10, 30, 100, 150, 200, 599):
                mask = faulty & valid[:, None]
                rows.append(dict(root=t, valid_precontact_episodes=int(valid.sum()),
                                 new_mean_true_delay_gain_hull_width=float(np.nanmean(means['new'][mask])),
                                 old_mean_true_delay_gain_width=float(np.nanmean(means['old'][mask])),
                                 new_mean_number_of_possible_delays=float(possibilities['new'][mask].mean()),
                                 old_mean_number_of_possible_delays=float(possibilities['old'][mask].mean())))
            if t == 150:
                for name, obj in (('new', out), ('old', previous)):
                    saved[label+'_'+name+'_lower_at150'] = obj['lower']
                    saved[label+'_'+name+'_upper_at150'] = obj['upper']
        report['cohorts'][label] = dict(counts=counts, fixed_roots=rows,
                                        public_updates_not_gated_by_first_contact=True,
                                        truth_labels_only_validate_surviving_prefixes=True)
        print(dict(cohort=label, counts=counts, fixed_roots=rows, elapsed_seconds=time.perf_counter()-start), flush=True)
    assert lock == {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    np.savez_compressed(HERE/'screen.npz', **saved)
    report['elapsed_seconds'] = time.perf_counter()-start
    write(HERE/'screen_results.json', report)


if __name__ == '__main__':
    main()
