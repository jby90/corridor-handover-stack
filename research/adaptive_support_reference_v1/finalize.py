"""Freeze scalar reference completion and exact periodic diagnostic separately."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read, write, load, digest
from research.temporal_enclosure_reference_v1.finalize import lock, freeze
from research.coherent_history_reference_v1.finalize import STAGES, NEW, verify_old
from research.adaptive_support_reference_v1.model import verify_tree
from research.public_switching_diagnostic_v1.model import exact_witness

OLDER = (*STAGES, *NEW, 'direct_ellipsoid_reference_v1', 'direct_tail_reference_v1')


def main():
    primary, legacy = verify_old()
    for name in OLDER:
        for key, expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key) == expected, key
    public = ROOT/'research/public_switching_diagnostic_v1'
    for folder in (HERE, public):
        assert not (folder/'stage_audit.json').exists()
        lock(folder/'runs')
    result = read(HERE/'runs/results.json')
    data = load(HERE/'runs/inputs.npz')
    assert result['all_scalar_physical_rows_numerically_passed']
    assert len(result['records']) == 88 and result['new_adaptive_queries'] == 1
    for record in result['records']:
        if record['source'] != 'adaptive_complete_cover':
            continue
        index = record['row_index']
        check = verify_tree(load(HERE/f'runs/tree_{index:03d}.npz'), data['rows'][index],
            data['matrices'], data['noise_map'], float(data['noise']), data['covariances'],
            record['search']['target'])
        assert check['complete'] and check['numerical_threshold_passed']
        assert check['nodes_reconstructed'] == 6035
    diagnosed = read(public/'runs/results.json')
    assert diagnosed['controllers'] == 9 and diagnosed['exact_unstable_switching_witnesses'] == 2
    interpretations = []
    for record in diagnosed['records']:
        if record['exact_sign_witness'] is None:
            continue
        proof = exact_witness(record['K'], record['best_word'])
        assert proof == record['exact_sign_witness'] and proof['exact_real_eigenvalue_outside_unit_disk']
        gains = [.2 if m//7 == 0 else 1. for m in record['best_word']]
        assert set(gains) == {1.}
        interpretations.append(dict(controller=record['controller'], gains=gains,
            hold_counts=[m % 7 for m in record['best_word']],
            gain_switching_required=False, fixed_gain_in_public_interval=True,
            fixed_gain_outside_certified_narrow_interval=True, exact_ideal_unstable=True,
            native_task_failure_proven=False))
    write(public/'witness_interpretations.json', dict(complete=True, records=interpretations))
    files = [p for name in (*OLDER, HERE.name, public.name)
             for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT/'src'))),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    tests = subprocess.run([sys.executable, '-m', 'pytest', *map(str, files),
        '--import-mode=importlib', '-q', '-W', 'error', '--junitxml', str(HERE/'pytest_results.xml')],
        cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    (HERE/'pytest_output.log').write_text(tests.stdout+tests.stderr, encoding='utf-8')
    assert tests.returncode == 0, tests.stdout+tests.stderr
    suites = list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count = sum(int(s.attrib['tests']) for s in suites)
    assert count == 137
    assert not any(int(s.attrib.get(k, 0)) for s in suites for k in ('errors', 'failures', 'skipped'))
    status_path = ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(status_path, HERE/'prior_continuation_status.json')
    common = dict(original_theory=False, objective_achieved=False, full_five_robot_certificate=False,
        new_task_rollouts=0, combined_regression_tests=count, formal_certificate=False)
    freeze(public, dict(**common, tests_total=4, controllers=9, maximum_word_length=4,
        exact_unstable_periodic_witnesses=2, both_witnesses_constant_gain=True))
    freeze(HERE, dict(**common, tests_total=5, scalar_physical_rows=88,
        all_scalar_rows_numerically_passed=True, adaptive_queries=1, generated_nodes=6035,
        deepest_generated=7, command_upper=result['groups']['command'],
        legacy_sources_unchanged=len(legacy), primary_sources_unchanged=len(primary['source_sha256']),
        frozen_actors_unchanged=len(primary['actors'])))
    status = read(status_path)
    status.update(goal_status='active', goal_achieved=False, this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress', required_exec_sessions_running=False)
    status['active_execution'] = dict(state='adaptive scalar reference and exact periodic diagnostics terminal',
        required_sessions_running=False, terminal_sessions={}, new_task_rollouts=0)
    status['adaptive_support_reference_checkpoint'] = dict(root=str(HERE), report='STAGE_REPORT_zh.md',
        all88_scalar_rows_numerically_passed=True, groups=result['groups'], generated_nodes=6035,
        narrow_calibrated_single_robot_only=True, full_five_robot_certificate=False,
        formal_certificate=False, original_theory=False, objective_achieved=False,
        combined_regression_tests=count)
    status['public_switching_diagnostic_checkpoint'] = dict(root=str(public), report='STAGE_REPORT_zh.md',
        controllers=9, exact_unstable_periodic_witnesses=2, both_witnesses_gain_constant=True,
        no_other_controller_stability_proof=True, no_native_task_failure_proof=True,
        original_theory=False, objective_achieved=False)
    status['current_candidate']['next_candidate_gate'] = str(HERE/'NEXT_GATE_zh.md')
    status['next_actions'] = [
        'Latest adaptive_support_reference_v1: narrow calibrated robot2 ideal zero-reachable support passes all88 scalar rows, not a five-robot terminal certificate',
        'New complete covering tree6035 nodes reaches depth7; previous depth6 failed artifact immutable; no mode omission or constraint relaxation',
        'Public range nine-controller diagnosis: two exact unstable periodic words use CONSTANT gain1 and alternating holds; cannot blame these failures on gain switching',
        'Seven remaining controllers have no short periodic counterexample, NOT a proof of global stability or efficacy',
        'Next five-robot backup interface/geometry audit; do not copy one robot gain interval or conflate reachability with current-state membership',
        'No original theory, superiority over complete strong baseline, new task/Gazebo/hardware result this turn']+status.get('next_actions', [])
    write(status_path, status)
    verify_old()
    for name in (*OLDER, HERE.name, public.name):
        for key, expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key) == expected, key
    print(dict(complete=True, tests=count, all88_scalar_rows_numerically_passed=True,
        exact_periodic_witnesses=2, both_constant_gain=True, original_theory=False, goal_status='active'), flush=True)


if __name__ == '__main__':
    main()
