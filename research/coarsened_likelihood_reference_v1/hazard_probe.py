"""Posthoc same-state risk-lower comparison; not a control or early-warning proof."""
import numpy as np
from research.multi_frame_risk_reference_v1.screen import ROOT, load, write, digest
from research.multi_frame_risk_reference_v1.walls import WallObserver
from research.mission_clearance_reference_v1.metrics import active_mask
from research.coarsened_likelihood_reference_v1.observer import Observer
from research.causal_parameter_box_reference_v1.observer import Observer as Original
from research.braking_contact_lower_v2.hazard import lower_bound
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    assert not (HERE/'hazard_results.json').exists()
    root = ROOT/'research/innovation_feedback_reference_v1/runs/feedback/native_run'
    arm = root/'strongest_arm'
    task_path = next(arm.glob('task_preserving*.npz'))
    paths = [Path(__file__), HERE/'observer.py', HERE/'PROTOCOL.md', root/'hook_commands.npz', task_path,
             arm/'native_substeps.npz', arm/'actual_walls.npz',
             ROOT/'research/braking_contact_lower_v2/hazard.py',
             ROOT/'research/braking_hazard_reference_v1/hazard.py',
             ROOT/'research/causal_parameter_box_reference_v1/observer.py',
             ROOT/'research/multi_frame_risk_reference_v1/risk.py',
             ROOT/'research/multi_frame_risk_reference_v1/free.py',
             ROOT/'research/multi_frame_risk_reference_v1/walls.py']
    lock = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    write(HERE/'hazard_input_lock.json', lock)
    hook, task = load(root/'hook_commands.npz'), load(task_path)
    native, walls = load(arm/'native_substeps.npz'), load(arm/'actual_walls.npz')
    active = active_mask(task['complete'])[2]
    contact = ((native['contact'] > 0).any(-1) | (native['endpoint'] > 0)) & active
    first = np.where(contact.any(1), contact.argmax(1), 600)
    episodes = np.flatnonzero(contact.any(1))
    issued = hook['after'].transpose(1, 0, 2, 3)
    observers = dict(likelihood=Observer(48), noise_event=Original(48))
    wall_observer = WallObserver(walls['centers'][:, 0], walls['angles'][:, 0])
    rows = []
    for t in range(int(first[episodes].max())+1):
        wall_observer.observe(t, walls['centers'][:, t], walls['angles'][:, t])
        if t:
            proxy = (hook['velocity'][:, t].astype(float)-.75*hook['velocity'][:, t-1].astype(float))/.1
            lo, hi = np.clip(proxy-2e-5, -1, 1), np.clip(proxy+2e-5, -1, 1)
            reject = (np.abs(proxy) > 1+2e-5).any(-1)
            lo[reject], hi[reject] = -1., 1.
        else:
            lo, hi = np.zeros((48, 5, 2)), np.zeros((48, 5, 2))
        outputs = {}
        for name, observer in observers.items():
            outputs[name] = observer.observe(t-1, lo, hi, issued[:t], active[:, t]) if t else dict(
                lower=np.zeros((48, 5, 4)), upper=np.ones((48, 5, 4)),
                healthy_possible=np.ones((48, 5), bool), inconsistent=np.zeros(48, bool))
        for ep in episodes:
            if t > first[ep]:
                continue
            queue = np.stack([issued[k, ep] if k >= 0 else np.zeros((5, 2)) for k in range(t-3, t)], axis=1)
            row = dict(episode=int(ep), root=t, first_contact=int(first[ep]))
            for name, out in outputs.items():
                par = {k: v[ep].copy() if isinstance(v[ep], np.ndarray) else bool(v[ep]) for k, v in out.items()
                       if k in ('lower', 'upper', 'healthy_possible', 'inconsistent')}
                answer = lower_bound(hook['position'][ep, t], hook['velocity'][ep, t], queue,
                                     lo[ep], hi[ep], par, wall_observer.tube(int(ep), 4))
                row[name] = dict(lower=answer['lower'], reason=answer['reason'], witness=answer['witness'])
            rows.append(row)
    summary = []
    for ep in episodes:
        group = [r for r in rows if r['episode'] == ep]
        answer = dict(episode=int(ep), first_contact=int(first[ep]))
        for name in observers:
            crossing = [r for r in group if r[name]['lower'] > .049]
            earliest = min(r['root'] for r in crossing) if crossing else None
            answer[name] = dict(first_lower_above_0049=earliest,
                                lead_frames=int(first[ep])-earliest if earliest is not None else None,
                                maximum_lower=max(r[name]['lower'] for r in group))
        summary.append(answer)
    assert lock == {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    write(HERE/'hazard_roots.json', rows)
    result = dict(complete=True, summary=summary, fixed_proxy_allowance=2e-5, horizon_frames=4,
                  same_contexts_same_geometry_and_sigma=True, first_contact_used_only_to_select_posthoc_reports=True,
                  new_full_missions=0, new_native_worlds=0, original_theory=False, independent_superiority=False,
                  no_controller_or_early_warning_guarantee=True)
    write(HERE/'hazard_results.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
