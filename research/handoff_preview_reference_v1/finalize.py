from research.handoff_preview_reference_v1.common import HERE, read, write, assert_lock
from research.stopped_event_checkpoint_v1.seal import tests, seal


if __name__ == '__main__':
    assert_lock()
    tests(HERE / 'tests.xml', 8)
    assert read(HERE / 'evaluation.json')['complete'] and read(HERE / 'analysis.json')['complete']
    assert (HERE / 'REPORT_zh.md').exists()
    write(HERE / 'stage_audit.json', dict(complete=True, previous_goal_turn_classification='progress',
        this_goal_turn_classification='progress', new_complete_task_missions=96,
        original_theory=False, independent_superiority=False, goal_achieved=False, goal_status='active',
        tests_passed=8, required_exec_sessions_running=False,
        state='ordinary_downstream_preview_complete_original_task_reference',
        next_gate='use_whole_mission_evidence_and_standard_extensions_before_claiming_non_subsumed_theory'))
    print(seal(HERE), flush=True)
