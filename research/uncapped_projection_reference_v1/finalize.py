"""Freeze mathematical baseline checks and their call-chain correction."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest
from research.temporal_enclosure_reference_v1.finalize import lock,freeze
from research.uncapped_projection_reference_v1.run import history,OLDER as PRIOR
OLDER=PRIOR


def verify():
    history()


if __name__=='__main__':
    assert not (HERE/'stage_audit.json').exists()
    history()
    for folder in ('audit','guarded_followup','legacy_caller_check','legacy_caller_check_retry2'):
        lock(HERE/folder)
    audit=read(HERE/'audit/results.json');assert audit['complete']
    assert audit['fixed_gain_cases']==128 and audit['MILP_cases']==audit['MILP_passes']==16
    native=read(HERE/'audit/native_queries.json')
    assert native['row_count']==3840 and native['mode_checks']==13072
    assert native['maximum_memory_rectangle_gap']<2e-10
    guarded=read(HERE/'guarded_followup/results.json');assert guarded['complete']
    assert guarded['guarded_endpoint_gap_rows']==8
    assert not read(HERE/'legacy_caller_check/failure.json')['complete']
    actual=read(HERE/'legacy_caller_check_retry2/results.json')
    assert actual['complete'] and actual['row_count']==3840 and actual['values_differ_above_tolerance']==0
    assert actual['witness']['actual_caller_corrects_endpoint_simplification']
    assert actual['no_full_reference_bug_demonstrated']
    review=read(HERE/'independent_review.json')
    resolution=read(HERE/'review_resolution.json')
    assert not review['unconditional_incorrect_claims_found']
    assert resolution['verdict']=='accurate_with_scope_qualifications'
    tests=[p for name in (*OLDER,HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    p=subprocess.run([sys.executable,'-m','pytest',*map(str,tests),'--import-mode=importlib','-q','-W','error',
                      '--junitxml',str(HERE/'combined_pytest_results.xml')],cwd=ROOT,env=env,capture_output=True,
                     text=True,encoding='utf-8',errors='replace')
    (HERE/'combined_pytest_output.log').write_text(p.stdout+p.stderr,encoding='utf-8')
    assert p.returncode==0,p.stdout+p.stderr
    suites=list(ET.parse(HERE/'combined_pytest_results.xml').getroot().iter('testsuite'))
    count=sum(int(row.attrib['tests']) for row in suites)
    assert count==355 and not any(int(row.attrib.get(k,0)) for row in suites for k in ('errors','failures','skipped'))
    report=HERE/'STAGE_REPORT_zh.md'
    report.write_text(report.read_text(encoding='utf-8')+'\n验证：新增13项测试，累计355项严格回归通过；全部历史阶段和3个actor哈希不变。\n',encoding='utf-8')
    status_path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(status_path,HERE/'prior_continuation_status.json')
    freeze(HERE,dict(original_theory=False,objective_achieved=False,new_native_trials=0,new_training=False,
        new_tests=13,combined_regression_tests=count,fixed_gain_cases=128,independent_global_MILP_cases=16,
        native_shaped_support_rows=3840,native_shaped_product_modes=13072,
        actual_caller_DP_queries=actual['DP_calls'],actual_caller_support_differences=0,
        actual_old_caller_already_handles_gain_clip_knots=True,
        endpoint_only_counterexample_is_not_full_reference_failure=True,initial_dtype_failure_preserved=True))
    status=read(status_path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
                  previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution']=dict(state='uncapped directional standard-reference audit terminal; strong caller matches',required_sessions_running=False)
    status['uncapped_projection_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        combined_regression_tests=count,new_native_trials=0,original_theory=False,goal_achieved=False,
        native_shaped_rows=3840,actual_caller_differences=0,call_chain_correction_retained=True)
    status['next_actions']=[
        'Read uncapped_projection_reference_v1/STAGE_REPORT_zh.md and CALL_CHAIN_CORRECTION.md: fixed-direction nonnegative-weight uncapped-hold rows have no memory-vs-independent envelope advantage within the declared product model',
        'Actual frozen adaptive caller already inserts historical clipping gain knots; all3840guarded queries match its knot-aware DP. Endpoint-only negative control is not a defect of the complete reference and must not be promoted as superiority',
        'No original theorem/controller or new native mission. Stop repackaging memoryDP/clippingknots; any next candidate needs a genuine full-task decision distinction versus adequately matched standard continuation/safety-progress construction',
        'Past causal mode coverage still conditional; future hold-cap removal and exact product-mode support do not prove original belief coverage, backup, recursive feasibility, task progress, continuous safety or novelty']+status.get('next_actions',[])
    write(status_path,status)
    history()
    for key,value in read(HERE/'stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==value,key
    print(dict(complete=True,tests=count,native_support_rows=3840,actual_caller_differences=0,
               new_native_trials=0,original_theory=False,goal_status='active'),flush=True)
