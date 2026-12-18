"""Complete old/new regression with independently reconstructed public signals."""
import numpy as np
from research.shared_public_model_reference_v1.common import ROOT, HERE, JOBS, read, write, digest, assert_lock
from research.shared_public_model_reference_v1.signals import PublicSignal
from research.mission_clearance_reference_v1.metrics import evaluate, active_mask
from research.strong_reference_seed_transfer_v1.analysis.evaluate import compare_tapes
from research.strong_reference_seed_transfer_v1.analysis.profile import attribution
from research.held_prefix_counterfactual_v1.common import independent_forces
from research.innovation_feedback_reference_v1.evaluate import event_metrics
from research.innovation_feedback_reference_v1.statistics import paired_summary


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def signal_audit(folder):
    signals, records = load(folder/'public_signals.npz'), load(folder/'mpc_records.npz')
    hook = load(folder/'native_run/hook_commands.npz')
    projection = read(folder/'native_run/strongest_arm/joint_projection.json')
    assert len(projection) == 600*48
    issued = hook['after'].transpose(1, 0, 2, 3)
    rebuilt = PublicSignal(48)
    signal_fields = set(signals)
    for t in range(600):
        queue = np.stack([issued[k] if k >= 0 else np.zeros((48, 5, 2), np.float32)
                          for k in range(t-3, t)], axis=2)
        c = dict(positions=hook['position'][:, t], velocities=hook['velocity'][:, t], queue=queue,
            cache=(records['cache_lower'][t]+records['cache_upper'][t])/2,
            gains=records['gains'][t], delays=records['delays'][t], nominal=records['nominal'][t],
            hold_probability=np.where(records['known_healthy'][t], 0., .15),
            sigma=np.where(records['known_healthy'][t], 0., .04),
            target=np.zeros((48, 2)), slots=np.zeros((48, 5, 2)),
            wall_centers=np.zeros((48, 13, 4, 2)), wall_angles=np.zeros((48, 13, 4)))
        rebuilt.transform(c)
        row = rebuilt.records[-1]
        assert set(row) == signal_fields
        for key, value in row.items():
            np.testing.assert_array_equal(signals[key][t], value, err_msg=f'public_signal:{t}:{key}')
        for ep in range(48):
            actual = projection[t*48+ep]
            assert actual['episode'] == ep
            np.testing.assert_array_equal(np.asarray(actual['estimated_gains'], np.float32), signals['gains'][t, ep])
            np.testing.assert_array_equal(actual['estimated_delays_steps'], signals['delays'][t, ep])
    assert read(folder/'public_model_audit.json')['actual_MPC_inputs_verified'] == 600
    return dict(public_prefix_reconstruction_exact=True, root_signals=600,
        final_QP_gain_delay_input_checks=28800, actual_MPC_inputs_verified=600,
        substituted_fault_robot_frames=int(signals['substituted_fault'].sum()),
        substituted_healthy_robot_frames=int(signals['substituted_healthy'].sum()),
        publicly_inconsistent_scene_frames=int(signals['inconsistent'].sum()),
        proxy_rejected_robot_frames=int(signals['proxy_rejected'].sum()),
        contact_or_future_truth_never_used_to_reconstruct_inputs=True,
        signal_containment_or_safety_not_implied=True)


def references(name):
    if name == 'old':
        return dict(raw=ROOT/'research/projection_cost_contract_v1/runs/mppi/native_run/strongest_arm',
            gated_hinge=ROOT/'research/exit_gated_task_reference_v1/runs/gated_hinge/runs/mppi/native_run/strongest_arm',
            gated_exact=ROOT/'research/exit_gated_task_reference_v1/runs/gated_exact/runs/mppi/native_run/strongest_arm')
    return {key: ROOT/'research/fresh_strong_reference_diagnostic_v1/runs'/key/'native_run/strongest_arm'
            for key in ('raw', 'gated_hinge')}


def main():
    assert not (HERE/'evaluation.json').exists()
    assert_lock()
    assert read(HERE/'launch_results.json')['successful']
    report = dict(complete=True, original_theory=False, independent_superiority=False,
        goal_achieved=False, ordinary_reference=True, new_full_task_missions=96,
        two_consumed_development_cohorts=True, new_gated_exact_comparison_missing=True,
        missing_reference_not_treated_as_worse=True, jobs={})
    inputs = {}
    for name in JOBS:
        folder = HERE/'runs'/name/'runs/raw'
        assert read(folder/'result.json')['complete']
        native_dir = folder/'native_run/strongest_arm'
        current = evaluate(native_dir)
        metrics, task, execution, walls = current
        refs = {k: evaluate(path) for k, path in references(name).items()}
        for v in refs.values():
            compare_tapes(current, v)
        done, first, active = active_mask(task['complete'])
        forces = independent_forces(execution['intended'], {k: execution[k] for k in ('gains', 'delays', 'noise', 'held')})
        np.testing.assert_array_equal(forces, execution['delivered'])
        records, refinements = load(folder/'mpc_records.npz'), load(folder/'refinement.npz')
        np.testing.assert_array_equal(records['final'].transpose(1, 0, 2, 3), execution['intended'])
        assert len(refinements['selected_cost']) == 600
        tol = np.maximum(1e-6, np.abs(refinements['proposal_cost'])*1e-6)
        assert np.all(refinements['selected_cost'] <= refinements['proposal_cost']+tol)
        native = load(native_dir/'native_substeps.npz')
        strata = np.argmax(task['task_commands'][:, 0], axis=-1)
        report['jobs'][name] = dict(canonical=metrics, separate_events=event_metrics(native, active),
            profile=attribution(task, execution, active), public_signals=signal_audit(folder),
            references={k: v[0] for k, v in refs.items()},
            paired_time={k: paired_summary(first, active_mask(v[1]['complete'])[1], strata) for k, v in refs.items()},
            surrogate_guard_passed=True, actual_delivered_forces_rebuilt_exact=True,
            exogenous_tapes_and_initial_tasks_paired_exact=True,
            runtime=dict(job_seconds=read(folder/'result.json')['elapsed_seconds'],
                root_batch_median=float(np.median(records['elapsed_seconds'][:, 0])),
                root_batch_p95=float(np.quantile(records['elapsed_seconds'][:, 0], .95)),
                concurrent_descriptive_only=True, real_time_claim=False))
        a = report['jobs'][name]
        a['development_pareto_improves_each_available_reference'] = all(
            metrics['completed'] >= v[0]['completed'] and
            metrics['native_contact_free_completions'] >= v[0]['native_contact_free_completions'] and
            metrics['native_contact_frames'] <= v[0]['native_contact_frames'] and
            metrics['mean_first_arrival_capped_frames'] < v[0]['mean_first_arrival_capped_frames']
            for v in refs.values())
        for root in (native_dir,):
            for p in root.glob('*.npz'):
                inputs[p.relative_to(ROOT).as_posix()] = digest(p)
        for p in (folder/'public_signals.npz', folder/'mpc_records.npz', folder/'refinement.npz', folder/'result.json',
                  native_dir/'joint_projection.json'):
            inputs[p.relative_to(ROOT).as_posix()] = digest(p)
    report['input_sha256'] = inputs
    assert_lock()
    write(HERE/'evaluation.json', report)
    print(dict(complete=True, original_theory=False, independent_superiority=False,
        jobs={k: dict(canonical=v['canonical']|{'per_episode': 'retained in JSON'},
            events=v['separate_events'], public_signals=v['public_signals'],
            raw_paired_time_mean=v['paired_time']['raw']['mean'],
            development_pareto_improves_each_available_reference=v['development_pareto_improves_each_available_reference'])
            for k, v in report['jobs'].items()}), flush=True)


if __name__ == '__main__':
    main()
