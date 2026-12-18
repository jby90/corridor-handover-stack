import runpy
import numpy as np

from research.native_admission_reference_v1.common import HERE, JOBS, read, write, assert_lock, hashes
from research.native_admission_reference_v1.integration.common import verify
from research.held_prefix_counterfactual_v1.common import load
from research.stopped_event_checkpoint_v1.seal import tests
from research.mission_clearance_reference_v1.metrics import active_mask


if __name__ == '__main__':
    assert_lock()
    verify()
    tests(HERE / 'tests.xml', 2)
    tests(HERE / 'analysis/delegate_tests.xml', 2)
    for gpu in (0, 1):
        preflight = read(HERE / f'preflight_gpu{gpu}.json')
        assert preflight['passed'] and preflight['files'] == hashes()
    folders = {name:HERE/'runs'/name/'runs/raw' for name in JOBS}
    for folder in folders.values():
        result = read(folder / 'native_run/results.json')
        assert result['complete'] and result['episodes'] == 6 and result['root_calls'] == 600
    phase_metrics = {}
    for name, folder in folders.items():
        arm = folder / 'native_run/strongest_arm'
        task = load(next(arm.glob('task_preserving*.npz')))
        native = load(arm / 'native_substeps.npz')
        _, first_arrival, active = active_mask(task['complete'])
        contacts = ((native['contact'] > 0).any(-1) | (native['endpoint'] > 0)) & active
        phases = active[...,None] & (task['stage_before'][...,None] == np.arange(3))
        frames = phases.sum(1)
        np.testing.assert_array_equal(frames.sum(-1), first_arrival)
        phase_metrics[name] = dict(per_scene_phase_frames=frames.tolist(),
            mean_phase_frames=frames.mean(0).tolist(),
            phase_contact_frames=(phases & contacts[...,None]).sum((0,1)).tolist())
    phase_delta = (np.array(phase_metrics['admitted']['per_scene_phase_frames'])
        - np.array(phase_metrics['unchanged']['per_scene_phase_frames']))
    write(HERE / 'analysis/phase_metrics.json', dict(complete=True, arms=phase_metrics,
        paired_phase_frame_changes=phase_delta.tolist(),
        auxiliary_descriptive_analysis_added_during_run_before_outcomes=True,
        not_a_replacement_for_whole_task_metrics=True))
    admission = load(folders['admitted'] / 'admission.npz')
    changed = admission['changed'].any((1,2))
    first = int(np.flatnonzero(changed)[0]) if changed.any() else 600
    old = load(folders['unchanged'] / 'native_run/hook_commands.npz')
    new = load(folders['admitted'] / 'native_run/hook_commands.npz')
    for key in ('position', 'velocity', 'after'):
        np.testing.assert_array_equal(old[key][:,:first], new[key][:,:first])
    for key in ('position', 'velocity'):
        if first < 600:
            np.testing.assert_array_equal(old[key][:,first], new[key][:,first])
    write(HERE / 'analysis/qualification_audit.json', dict(complete=True,
        root_tests=2, additional_delegate_tests=2, total_unique_tests=4,
        root_and_batch_harness_locks_valid=True, both_GPU_preflights_passed=True,
        first_parameter_intervention_root=first,
        before_intervention_native_states_and_commands_byte_exact=True,
        state_at_first_intervention_byte_exact=True, required_exec_sessions_running=False,
        original_theory=False, independent_superiority=False, goal_achieved=False))
    runpy.run_module('research.native_admission_reference_v1.evaluate', run_name='__main__')
