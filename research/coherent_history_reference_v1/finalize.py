"""Freeze three complementary reachability checks without promoting failed gates."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read, write, digest
from research.temporal_enclosure_reference_v1.finalize import lock, freeze

STAGES = ('plan_commitment_reference_v1', 'pulse_actor_feedback_v1',
    'continuous_temperature_reference_v1', 'physical_clearance_audit_v1',
    'full_pair_physics_reference_v1', 'causal_plan_reference_v1',
    'renewal_hold_reference_v1', 'long_plan_reference_v1',
    'risk_attribution_reference_v1', 'temporal_forest_reference_v1',
    'temporal_enclosure_reference_v1', 'robust_forest_guard_v1',
    'gain_partition_reference_v1', 'causal_closed_loop_reference_v1',
    'canonical_contact_reference_v1', 'terminal_backup_reference_v1',
    'monotone_terminal_reference_v1', 'observed_cache_terminal_reference_v1')
NEW = ('coherent_history_reference_v1', 'residual_polytope_reference_v1',
       'finite_support_reference_v1')


def verify_old():
    for stage in STAGES:
        for key, expected in read(ROOT/'research'/stage/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key) == expected, key
    primary = read(ROOT/'results/c3mr_contact_mitigation_final_protocol_v1/protocol.json')
    legacy = read(ROOT/'research/intervention_opportunity_v1/budget12/source_lock.json')
    for mapping in (primary['source_sha256'], legacy):
        for key, expected in mapping.items():
            assert digest(ROOT/key) == expected, key
    for actor in primary['actors']:
        assert digest(ROOT/actor['run']/'final_actor.pt') == actor['actor_sha256']
    return primary, legacy


def main():
    primary, legacy = verify_old()
    for name in NEW:
        assert not (ROOT/'research'/name/'stage_audit.json').exists()
        lock(ROOT/'research'/name/'runs')
    beam, poly, finite = [read(ROOT/'research'/name/'runs/results.json') for name in NEW]
    assert all(x['complete'] and not x['objective_achieved'] for x in (beam, poly, finite))
    assert beam['jobs'] == 12 and beam['exact_first_violation_jobs'] == 0
    assert beam['native_first_violation_jobs'] == 0 and beam['all_numerical_prefixes_passed']
    assert poly['updates'] == 40 and not poly['after']['physical_bounds_passed']
    assert not finite['all_command_phases_passed'] and finite['all_words_covered']
    files = [p for name in (*STAGES, *NEW) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT/'src'))),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    result = subprocess.run([sys.executable, '-m', 'pytest', *map(str, files),
        '--import-mode=importlib', '-q', '-W', 'error', '--junitxml', str(HERE/'pytest_results.xml')],
        cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    (HERE/'pytest_output.log').write_text(result.stdout+result.stderr, encoding='utf-8')
    assert result.returncode == 0, result.stdout+result.stderr
    suites = list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count = sum(int(s.attrib['tests']) for s in suites)
    assert count == 122
    assert not any(int(s.attrib.get(k, 0)) for s in suites for k in ('errors', 'failures', 'skipped'))
    status_path = ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(status_path, HERE/'prior_continuation_status.json')
    common = dict(original_theory=False, objective_achieved=False, combined_regression_tests=count,
        new_five_robot_task_rollouts=0, formal_certificate=False)
    for name, extra in zip(NEW, (
        dict(tests_total=5, jobs=12, found_violations=0, exhaustive=False),
        dict(tests_total=4, updates=40, physical_bounds_passed=False, support_calls=95325),
        dict(tests_total=2, maximum_command_upper=finite['maximum_command_upper'], physical_bounds_passed=False))):
        freeze(ROOT/'research'/name, dict(**common, **extra))
    status = read(status_path)
    status.update(goal_status='active', goal_achieved=False, this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress', required_exec_sessions_running=False)
    status['active_execution'] = dict(state='three reachability checks terminal', required_sessions_running=False,
        terminal_sessions={'74531': 0}, new_five_robot_task_rollouts=0)
    for name in NEW:
        status[name+'_checkpoint'] = dict(root=str(ROOT/'research'/name), report='STAGE_REPORT_zh.md',
            audit='stage_audit.json', original_theory=False, objective_achieved=False)
    status['current_candidate']['next_candidate_gate'] = str(ROOT/'research/finite_support_reference_v1/NEXT_GATE_zh.md')
    status['next_actions'] = [
        'Latest: coherent constant-gain histories: 12 native replays without violation; search is not exhaustive',
        'Residual polytope reference: 40 updates failed physical gates; do not turn enclosure growth into physical failures',
        'Complete depth6 mode trees plus analytic ideal tail: command upper2.258686 >1; no safety certificate',
        'Next fixed gate: directly design a physically constrained invariant ellipsoid; classical reference, not original theory'
    ] + status.get('next_actions', [])
    write(status_path, status)
    verify_old()
    for name in NEW:
        for key, expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key) == expected, key
    print(dict(complete=True, tests=count, legacy=len(legacy), primary=len(primary['source_sha256']),
        actors=len(primary['actors']), goal_status='active', objective_achieved=False), flush=True)


if __name__ == '__main__':
    main()
