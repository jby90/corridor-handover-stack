"""Verify the bounded audit and preserve all evidence without claiming success."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest
from research.temporal_enclosure_reference_v1.finalize import lock,freeze
from research.causal_queue_prefix_reference_v1.finalize import OLDER as PRIOR,verify_old
OLDER = (*PRIOR,'causal_queue_prefix_reference_v1')


def verify():
    for name in OLDER:
        for key,value in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key) == value, key


def source_check():
    manifest = read(HERE/'source_manifest.json')
    assert manifest['all_attempted'] and len(manifest['records']) == 7
    for row in manifest['records']:
        assert row['status'] == 'success'
        for suffix,key in (('.pdf','pdf_sha256'),('.txt','text_sha256')):
            assert digest(HERE/'sources'/(row['id']+suffix)) == row[key]
    parent = read(HERE/'parent_comparison.json')
    other = read(HERE/'source_comparison.json')
    ids = [row['id'] for row in parent['records']] + list(other['papers'])
    assert len(ids) == len(set(ids)) == 7
    assert set(ids) == {row['id'] for row in manifest['records']}
    assert not parent['candidate_generation_gate_lifted']
    review = read(HERE/'review_parent.json')
    assert review['verdict'] == 'accurate_with_precision_notes'
    assert not review['material_corrections_required']
    assert {row['id'] for row in review['records']} == {'network_smpc_2025','ddsf_2024'}
    return parent,other,review


if __name__ == '__main__':
    assert not (HERE/'stage_audit.json').exists()
    primary,legacy = verify_old()
    verify()
    source_check()
    for folder in ('census','boundary_followup'):
        lock(HERE/folder)
        assert read(HERE/folder/'results.json')['complete']
    census = read(HERE/'census/results.json')
    assert census['all_six_jobs'] and census['totals']['full']['robot_frames'] == 864000
    assert census['totals']['active']['robot_frames'] == 548925
    assert census['totals']['active']['force_clip_activated'] == 0
    assert census['totals']['active']['either_LTI_discrepancy'] == 4
    followup = read(HERE/'boundary_followup/results.json')
    exceptions = followup['all_original_exceptions']
    assert len(exceptions) == 220
    assert sum(not row['original_task_active'] and row['explained_at_fixed_tolerance'] for row in exceptions) == 216
    assert sum(row['corrected_bad'] for row in followup['rows']) == 4
    assert sum(row['corrected_bad_without_native_contact'] for row in followup['rows']) == 0
    semantics = read(HERE/'semantic_results.json')
    assert semantics['complete'] and len(semantics['records']) == 8
    tests = [p for name in (*OLDER,HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env = dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),
               OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    result = subprocess.run([sys.executable,'-m','pytest',*map(str,tests),'--import-mode=importlib',
                             '-q','-W','error','--junitxml',str(HERE/'combined_pytest_results.xml')],
                            cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (HERE/'combined_pytest_output.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    assert result.returncode == 0, result.stdout+result.stderr
    suites = list(ET.parse(HERE/'combined_pytest_results.xml').getroot().iter('testsuite'))
    count = sum(int(row.attrib['tests']) for row in suites)
    assert count == 342 and not any(int(row.attrib.get(key,0)) for row in suites for key in ('errors','failures','skipped'))
    report = HERE/'STAGE_REPORT_zh.md'
    report.write_text(report.read_text(encoding='utf-8')+'\n验证：本轮新增16项测试；累计342项严格回归通过。历史阶段、61个旧来源、10个主来源及3个actor哈希未变。\n',encoding='utf-8')
    progress = HERE/'README.md'
    progress.write_text(progress.read_text(encoding='utf-8').replace(
        '- [ ] Verify frozen history, preserve results and decide next scientific action.',
        '- [x] Verify frozen history, preserve results and decide next scientific action.'
    ),encoding='utf-8')
    status_path = ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(status_path,HERE/'prior_continuation_status.json')
    freeze(HERE,dict(original_theory=False,objective_achieved=False,new_native_trials=0,new_training=False,
                     combined_regression_tests=count,new_tests=16,primary_documents=7,
                     active_robot_frames=548925,active_clip_events=0,
                     remaining_contact_coincident_robot_frames=4,postcompletion_world_clamps_explained=216,
                     legacy_sources_unchanged=len(legacy),primary_sources_unchanged=len(primary['source_sha256']),
                     frozen_actors_unchanged=len(primary['actors'])))
    audit = read(HERE/'stage_audit.json')
    for path in (HERE/'sources').iterdir():
        audit['hashes'][str(path.relative_to(ROOT))] = digest(path)
    write(HERE/'stage_audit.json',audit)
    status = read(status_path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
                  previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution'] = dict(state='source/native premise audit terminal; no novel theorem or superior controller',required_sessions_running=False)
    status['source_native_semantics_checkpoint'] = dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        new_tests=16,combined_regression_tests=count,primary_documents=7,original_theory=False,
        new_native_trials=0,active_robot_frames=548925,active_force_clipping=0,
        contact_coincident_robot_frames=4,goal_achieved=False)
    status['next_actions'] = [
        'Read source_native_semantics_v1/STAGE_REPORT_zh.md and source ledgers: clipping/speed saturation not an observed active-task bottleneck in consumed288missions; actual-force linear core plus native world-boundary rule reconstructs every noncontact endpoint',
        'Do not grant realized force or true gain/delay to an online controller; build an appropriately causal standard queue/cache uncertainty model and verify coverage, event/horizon, backup and initial feasibility before claiming a theorem gap',
        'SMPC delayed acknowledgments/bounded network age, CBC uplink delay/noise placement and DDSF noiseless data are explicit model distinctions, not proofs these families cannot adapt; do_not_generate remains binding',
        'Goal active and unachieved; no new controller, efficacy comparison, Gazebo, hardware or training result in this stage'] + status.get('next_actions',[])
    write(status_path,status)
    verify_old()
    verify()
    assert all(digest(ROOT/key)==value for key,value in audit['hashes'].items())
    print(dict(complete=True,tests=count,primary_documents=7,new_native_trials=0,goal_status='active',original_theory=False),flush=True)
