from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'third_party/VMAS')]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_lock(path):
    for relative, expected in read(path).items():
        assert digest(ROOT / relative) == expected, (str(path), relative)


def verify_inventory(folder):
    inventory = read(folder / 'inventory.json')
    for relative, expected in inventory['files'].items():
        assert digest(folder / relative) == expected, (str(folder), relative)
    return dict(payloads=len(inventory['files']), inventory_sha256=digest(folder / 'inventory.json'))


def seal(folder):
    assert not (folder / 'inventory.json').exists()
    files = {p.relative_to(folder).as_posix(): digest(p) for p in folder.rglob('*')
             if p.is_file() and not any(part in ('.git', '__pycache__', '.pytest_cache') for part in p.parts)
             and p.name != 'inventory.json'}
    write(folder / 'inventory.json', dict(files=files, file_count=len(files),
          updated_utc=datetime.now(timezone.utc).isoformat()))
    return verify_inventory(folder)


def tests(path, count):
    root = ET.parse(path).getroot()
    assert sum(int(node.get('tests', 0)) for node in root.iter('testsuite')) == count
    assert not any(int(node.get('failures', 0)) + int(node.get('errors', 0)) for node in root.iter('testsuite'))


def main():
    assert not (HERE / 'inventory.json').exists()
    from research.causal_task_automaton_reference_v1.common import assert_lock
    assert_lock()
    evidence = {'theory_reframe_checkpoint_v2': verify_inventory(ROOT / 'research/theory_reframe_checkpoint_v2')}
    primary = ROOT / 'research/jcc_primary_bridge_v1'
    stopped = ROOT / 'research/stopped_motion_observer_probe_v1'
    prototype = ROOT / 'research/one_frame_risk_reference_v1'
    support = ROOT / 'research/one_frame_risk_support_reference_v1'
    verify_lock(primary / 'probe_input_lock.json')
    verify_lock(stopped / 'input_lock.json')
    verify_lock(prototype / 'screen_input_lock.json')
    verify_lock(support / 'screen_input_lock.json')
    verify_lock(support / 'source_lock.json')
    evidence['one_frame_risk_reference_v1'] = verify_inventory(prototype)
    tests(prototype / 'tests.xml', 10)
    tests(support / 'tests.xml', 5)
    sources = read(primary / 'primary_sources.json')
    assert sources['jcc_pdf']['body_recovered'] and sources['jcc_html']['body_recovered']
    assert not sources['author_code']['author_examples_executed']
    for relative, expected in sources['author_code']['files'].items():
        assert digest(primary / 'upstream' / relative) == expected
    assert digest(primary / 'jcc_pdf.pdf') == sources['jcc_pdf']['sha256']
    assert read(primary / 'probe_result.json')['one_step_native_worlds'] == 3328
    assert read(primary / 'queue_result.json')['delivered_force_samples_byte_identical_for_selected_episode']
    stop_result = read(stopped / 'results.json')
    assert stop_result['complete'] and stop_result['consumed_trajectories'] == 432
    assert sum(row['survivor_robot_roots'] for row in stop_result['cohorts']) == 704785
    assert sum(row['old_wide_boxes_on_survivors'] for row in stop_result['cohorts']) == 177439
    result = read(support / 'screen_results.json')
    assert result['complete'] and result['all_active_roots'] == 14969
    assert result['sum_bound_at_most_005_episodes'] == 42
    assert sum(value <= .05 for value in result['per_episode_accumulated_gated']) == 4
    assert result['tight_smaller'] == 431 and result['tight_larger'] == 0
    native = read(support / 'native_check_results.json')
    assert native['one_step_worlds'] == 49152 and native['all_bounds_not_rejected']
    assert sum(row['native_contact_or_endpoint_unsafe_trials'] for row in native['rows']) == 0
    report = read(support / 'diagnosis.json')
    assert report['total_selected'] == 12 and not report['truth_used_to_compute_bound']
    for folder in (primary, stopped, support):
        evidence[folder.name] = seal(folder)
    state = dict(complete=True, previous_goal_turn_classification='progress',
        this_goal_turn_classification='progress', goal_status='active',
        state='stopped_history_identity_and_concrete_ordinary_one_frame_event_producer_screen',
        original_theory=False, independent_superiority=False, goal_achieved=False,
        new_full_task_missions=0, native_one_step_worlds=3328 + 49152,
        unit_tests_passed=15, consumed_trajectories=432, all_active_risk_roots=14969,
        risk_admission_controller_executed=False, recursive_feasibility_established=False,
        mathematical_interval_certificate=False, required_exec_sessions_running=False,
        next_gate='strengthen deterministic_geometry_and_clipped_tail_standards_then_budget_controller_novelty_and_full_missions',
        evidence=evidence, updated_utc=datetime.now(timezone.utc).isoformat())
    write(HERE / 'stage_audit.json', state)
    seal(HERE)
    print(dict(sealed=True, evidence=evidence, native_one_step_worlds=52480,
               new_full_task_missions=0, original_theory=False, goal_achieved=False), flush=True)


if __name__ == '__main__':
    main()
