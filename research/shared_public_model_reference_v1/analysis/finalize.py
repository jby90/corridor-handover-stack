from research.shared_public_model_reference_v1.common import HERE, ROOT, read, write, assert_lock, digest
from research.stopped_event_checkpoint_v1.seal import verify_lock, verify_inventory, tests, seal


def main():
    assert not (HERE/'inventory.json').exists()
    assert_lock()
    tests(HERE/'tests.xml', 9)
    assert read(HERE/'launch_results.json')['successful'] and read(HERE/'live_processes.json') == {}
    for name in ('diagnosis_input_lock.json', 'legacy_parameter_audit_lock.json'):
        verify_lock(HERE/name)
    evaluation, diagnosis, legacy = [read(HERE/name) for name in (
        'evaluation.json', 'diagnosis.json', 'legacy_parameter_audit.json')]
    for relative, expected in evaluation['input_sha256'].items():
        assert digest(ROOT/relative) == expected
    for name in ('old', 'new'):
        item = evaluation['jobs'][name]
        assert item['canonical']['completed'] == item['canonical']['native_contact_free_completions'] == 48
        assert item['canonical']['native_contact_frames'] == item['canonical']['literal_overlap_frames'] == 0
        assert item['public_signals']['final_QP_gain_delay_input_checks'] == 28800
        assert item['public_signals']['actual_MPC_inputs_verified'] == 600
        assert item['profile']['independently_reconstructed_threshold_events_exact']
        d = diagnosis['jobs'][name]
        assert d['prefix_cache_box_misses'] == d['prefix_actual_fault_gain_delay_exclusions'] == 0
        assert d['prefix_false_healthy_substitutions'] == d['prefix_inconsistent_scene_frames'] == 0
        assert legacy['cohorts'][name]['gain_mismatches'] == legacy['cohorts'][name]['delay_mismatches'] == 0
    assert not legacy['original_gain_delay_cross_layer_mismatch_established']
    old = {name: verify_inventory(ROOT/'research'/name) for name in (
        'fresh_strong_reference_diagnostic_v1', 'coarsened_likelihood_reference_v1',
        'public_cache_mission_reference_v1', 'stochastic_backup_moment_reference_v1')}
    state = dict(complete=True, previous_goal_turn_classification='progress', this_goal_turn_classification='progress',
        goal_status='active', goal_achieved=False, original_theory=False, independent_superiority=False,
        new_full_task_missions=96, consumed_development_cohorts=2,
        contact_free_completions=96, native_contact_frames=0, literal_overlap_frames=0,
        unit_tests_passed=9, two_gpu_preflights_passed=True,
        actual_MPC_public_input_checks=1200, final_QP_parameter_checks=57600,
        original_gain_delay_cross_layer_mismatch_established=False,
        ordinary_reference_retained_not_promoted_as_original_method=True,
        time_advantage_statistically_established=False, previous_inventories=old,
        required_exec_sessions_running=False,
        next_gate='ground_an_executable_non_subsumed_property_beyond_the_new_ordinary_reference_without_relabeling_estimator_sharing')
    write(HERE/'stage_audit.json', state)
    print(dict(**state, inventory=seal(HERE)), flush=True)


if __name__ == '__main__':
    main()
