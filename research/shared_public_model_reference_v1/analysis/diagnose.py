"""Truth-based posthoc auditing; no control or selection inputs are generated."""
from pathlib import Path
import numpy as np
from research.shared_public_model_reference_v1.common import HERE, ROOT, read, write, digest, assert_lock
from research.shared_public_model_reference_v1.evaluate import load
from research.mission_clearance_reference_v1.metrics import active_mask
from research.mission_obstruction_audit_v1.geometry import padded_gaps, pair_label


def summarize(values, mask):
    x = np.asarray(values)[mask]
    return dict(count=int(x.size), mean=float(x.mean()) if x.size else None,
                maximum=float(x.max()) if x.size else None)


def main():
    assert not (HERE/'diagnosis.json').exists()
    assert_lock()
    assert read(HERE/'evaluation.json')['complete']
    paths = [Path(__file__), Path(__file__).with_name('VALIDATION_SCOPE.md'), HERE/'evaluation.json']
    for name in ('old', 'new'):
        folder = HERE/'runs'/name/'runs/raw'
        paths += [folder/'public_signals.npz', folder/'mpc_records.npz',
                  folder/'native_run/strongest_arm/joint_projection.json']
        paths += list((folder/'native_run/strongest_arm').glob('*.npz'))
    lock = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    write(HERE/'diagnosis_input_lock.json', lock)
    report = dict(complete=True, original_theory=False, independent_superiority=False,
        new_native_worlds=0, new_full_missions=0, labels_used_only_posthoc=True, jobs={})
    for name in ('old', 'new'):
        folder = HERE/'runs'/name/'runs/raw'
        arm = folder/'native_run/strongest_arm'
        task = load(next(arm.glob('task_preserving*.npz')))
        native, truth, walls = load(arm/'native_substeps.npz'), load(arm/'execution.npz'), load(arm/'actual_walls.npz')
        signal = {k: v.transpose(1, 0, *range(2, v.ndim)) for k, v in load(folder/'public_signals.npz').items()}
        _, first_arrival, active = active_mask(task['complete'])
        sub_contact = (native['contact'] > 0).any(-1)&active
        union = sub_contact|((native['endpoint'] > 0)&active)
        tau = np.where(union.any(1), union.argmax(1), 600)
        prefix = active&(np.arange(600)[None] <= tau[:, None])
        cache = np.concatenate((np.zeros_like(truth['delivered'][:, :1]), truth['delivered'][:, :-1]), axis=1)
        proxy_error = np.abs(signal['proxy']-cache).max((-1, -2))
        lo, hi = np.clip(signal['proxy']-2e-5, -1, 1), np.clip(signal['proxy']+2e-5, -1, 1)
        lo[signal['proxy_rejected']], hi[signal['proxy_rejected']] = -1., 1.
        cache_miss = ((cache < lo)|(cache > hi)).any((-1, -2))
        idx = truth['delays'][..., None]
        lower = np.take_along_axis(signal['gain_lower'], idx, axis=-1)[..., 0]
        upper = np.take_along_axis(signal['gain_upper'], idx, axis=-1)[..., 0]
        faulty = truth['gains'] < 1
        excluded = ((truth['gains'] < lower)|(truth['gains'] > upper))&faulty
        false_healthy = signal['substituted_healthy']&faulty
        gain_error = np.abs(signal['gains']-truth['gains'])
        original_gain_error = np.abs(signal['original_gains']-truth['gains'])
        failures = []
        projection = read(arm/'joint_projection.json')
        for ep in np.flatnonzero(union.any(1)):
            t = int(tau[ep])
            nodes = np.concatenate((native['positions'][ep, t], task['positions'][ep, t+1, None]), axis=0)
            literal, padded = padded_gaps(nodes, walls['centers'][ep, t], walls['angles'][ep, t])
            witnesses = [dict(node=int(node), pair=pair_label(int(pair)),
                literal_gap_m=float(literal[node, pair]), padded_gap_m=float(padded[node, pair]))
                for node, pair in np.argwhere(padded < 0)]
            r = max(0, t-1)
            q = projection[r*48+ep]
            assert q['episode'] == ep
            failures.append(dict(episode=int(ep), first_contact_or_endpoint_frame=t,
                first_arrival_capped_frames=int(first_arrival[ep]),
                first_contact_is_endpoint_only=bool(not sub_contact[ep, t]), witnesses=witnesses,
                last_precontact_root=dict(frame=r, gains=signal['gains'][ep, r].tolist(),
                    delays=signal['delays'][ep, r].tolist(),
                    proxy_max_abs_error=float(proxy_error[ep, r]),
                    gain_interval_contains_actual_faults=bool(not excluded[ep, r].any()),
                    cache_box_contains_actual_cache=bool(not cache_miss[ep, r]),
                    public_sets_inconsistent=bool(signal['inconsistent'][ep, r]),
                    QP={k: q[k] for k in ('accepted', 'triggered', 'reason', 'baseline_min_margin_m',
                        'candidate_min_margin_m') if k in q})))
        report['jobs'][name] = dict(prefix_scene_frames=int(prefix.sum()),
            prefix_cache_box_misses=int((cache_miss&prefix).sum()),
            prefix_actual_fault_gain_delay_exclusions=int((excluded&prefix[..., None]).sum()),
            prefix_false_healthy_substitutions=int((false_healthy&prefix[..., None]).sum()),
            prefix_inconsistent_scene_frames=int((signal['inconsistent']&prefix).sum()),
            prefix_proxy_max_coordinate_error=summarize(proxy_error, prefix),
            prefix_selected_fault_gain_error=summarize(gain_error, prefix[..., None]&faulty),
            prefix_legacy_fault_gain_error=summarize(original_gain_error, prefix[..., None]&faulty),
            failures=failures, coverage_checked_not_a_universal_certificate=True)
    assert lock == {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    write(HERE/'diagnosis.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
