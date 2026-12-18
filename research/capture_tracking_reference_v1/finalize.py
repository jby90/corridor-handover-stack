from research.stopped_event_checkpoint_v1.seal import ROOT, read, write, tests, verify_lock, seal

HERE = ROOT / 'research/capture_tracking_reference_v1'

if __name__ == '__main__':
    verify_lock(HERE / 'input_lock.json')
    tests(HERE / 'tests.xml', 5)
    result = read(HERE / 'results.json')
    assert result['complete'] and len(result['records']) == 12
    assert sum(r['sham_native_identity_passed'] for r in result['records']) == 6
    assert result['summaries']['12']['feedback']['contact_free_B_captures'] == 94
    write(HERE / 'stage_audit.json', dict(complete=True, previous_goal_turn_classification='progress',
        this_goal_turn_classification='progress', goal_status='active', goal_achieved=False,
        original_theory=False, independent_superiority=False, new_complete_task_missions=0,
        native_sham_windows=263, native_feedback_windows=263, tests_passed=5,
        required_exec_sessions_running=False, state='ordinary_causal_delayed_LQR_tracking_reference_qualified',
        next_gate='specific_new_theory_residue_review_against_stronger_ordinary_standards'))
    print(seal(HERE), flush=True)
