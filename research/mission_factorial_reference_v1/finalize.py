"""Freeze four-cell component evidence; no automatic novelty declaration."""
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
from research.mission_soft_restore_reference_v1.finalize import OLDER as PRIOR,verify_old
OLDER=(*PRIOR,'mission_soft_restore_reference_v1')


def verify():
    for name in OLDER:
        for key,h in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==h,key


def main():
    assert not (HERE/'stage_audit.json').exists()
    primary,legacy=verify_old();verify()
    assert read(HERE/'preflight/results.json')['passed']
    for name in ('native_run','evaluation'):
        lock(HERE/name)
    for key,h in read(HERE/'integration_source_lock.json').items():
        assert digest(ROOT/key)==h,key
    run,r,audit=read(HERE/'native_run/results.json'),read(HERE/'evaluation/results.json'),read(HERE/'native_run/policy_audit.json')
    assert run['complete'] and r['complete'] and r['scene_fault_wall_pairing_exact'] and r['configurations_exact']
    assert audit['DASR_enabled'] and audit['post_DASR_return_log_exact'] and audit['root_delegate_calls']==600
    assert audit['delegate_name']=='ResidualPolicyAction'
    assert audit['delegate_module']=='scripts.run_c3mr_contact_mitigation_prospective'
    tests=[p for name in (*OLDER,HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    p=subprocess.run([sys.executable,'-m','pytest',*map(str,tests),'--import-mode=importlib','-q','-W','error',
        '--junitxml',str(HERE/'pytest_results.xml')],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (HERE/'pytest_output.log').write_text(p.stdout+p.stderr,encoding='utf-8')
    assert p.returncode==0,p.stdout+p.stderr
    suites=list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count=sum(int(s.attrib['tests']) for s in suites)
    assert count==311 and not any(int(s.attrib.get(k,0)) for s in suites for k in ('errors','failures','skipped'))
    order=('off_hard','on_hard','off_soft','on_soft')
    lines=['# DASR与普通软恢复：四格配对开发实验','',
        '新运行仅缺失的DASR on+soft单元，48组完整原任务、冻结actor22、600帧，其他三格来自已冻结运行。',
        'RTX4090用于actor推理；同步非实时VMAS，不是新Gazebo/实机，不是新训练。',
        '所有场景、完整外生故障、实际墙轨迹严格配对，控制参数相同，首观测策略输出相同。',
        '600次DASR委托输出与actor_action日志逐位一致；该日志为残差之后，并非单独raw网络输出。','',
        '|指标|off+hard|on+hard|off+soft|on+soft|','|---|---:|---:|---:|---:|']
    for key in ('completed','native_contact_free_completions','native_contact_frames','native_contact_episodes',
        'literal_overlap_frames','mean_first_arrival_capped_frames','minimum_literal_gap_m','minimum_padded_gap_m'):
        lines.append('|'+key+'|'+'|'.join(f"{r['metrics'][k][key]:.8g}" for k in order)+'|')
    lines+=['','首次完成帧乘0.1为模拟秒；不是脚本运行秒。','',
        '|代理量均值|off+hard|on+hard|off+soft|on+soft|','|---|---:|---:|---:|---:|']
    for key in ('mean_reference_error','issued_command_square_sum','delivered_force_square_sum','issued_command_change_square_sum'):
        lines.append('|'+key+'|'+'|'.join(f"{r['means'][k][key]:.8g}" for k in order)+'|')
    lines+=['','指令平方/变化代理不是实测能耗。','',
        '## 相同soft恢复下DASR的配对差异','',
        '以下全部为on_soft减off_soft；正负优劣取决于指标，不合成为事后挑选的总分。',
        '|指标|均值差|较小/相同/较大组数|描述性95%均值区间|','|---|---:|---:|---|']
    for key in ('native_contact_frames','first_arrival_capped_frames','minimum_literal_gap_m','mean_reference_error',
        'issued_command_square_sum','issued_command_change_square_sum'):
        row=r['factorial_effects'][key]['dasr_effect_soft'];lo,hi=row['descriptive_95pct_mean_interval']
        lines.append(f"|{key}|{row['mean']:.8g}|{row['negative']}/{row['zero']}/{row['positive']}|[{lo:.8g},{hi:.8g}]|")
    lines+=['','完整逐组四格、两方向主效应和差分之差在evaluation/results.json；不将192条轨迹当192个独立场景。','',
        '## 数值与物理边界','']
    for arm in ('off_soft','on_soft'):
        d=r['diagnostics'][arm]
        lines.append(f"- {arm}: 有效原任务恢复尝试{d['restoration_attempted']}次，应用{d['restoration_applied']}次，失败{d['restoration_failed']}次；应用预测负间距{d['applied_negative_forecast']}次；单组投影超过100ms {d['single_team_projection_over100ms']}次。")
    lines+=['','所有求解失败保留；松弛可行不等于安全认证。未建立可靠实时门槛。',
        '普通恢复不包含完整PCBF的终端CBF/递增收紧；不能继承该文定理或称完整发表强方法复现。',
        '四组CMR分支仍用raw actor，且求解器在分支也生效；没有暗中改为完整DASR预测。',
        '相同规划预算不保证分支选择相同；本比较是闭环组件对照，不是只改变某一根指令的因果实验。',
        '单actor、重复开发数据及描述性bootstrap不支持跨训练种子、独立泛化或普遍必要性结论。','',
        f'新增4项测试、累计{count}项严格回归通过；历史冻结源码和三个actor不变。',
        '研究解释与下一步见RESEARCH_DECISION_zh.md、NEXT_GATE_zh.md；目标仍active，理论原创尚未建立。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(path,HERE/'prior_continuation_status.json')
    freeze(HERE,dict(original_theory=False,objective_achieved=False,tests_total=4,combined_regression_tests=count,
        new_original_task_native_episodes=48,four_cells_completed=True,independent_confirmation=False,actor_count=1,
        scene_fault_wall_pairing_exact=True,policy_post_DASR_calls_exact=600,metrics=r['metrics'],
        legacy_sources_unchanged=len(legacy),primary_sources_unchanged=len(primary['source_sha256']),frozen_actors_unchanged=len(primary['actors'])))
    status=read(path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution']=dict(state='four-cell DASR/restoration original mission reference terminal',required_sessions_running=False)
    status['mission_factorial_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        combined_regression_tests=count,original_theory=False,objective_achieved=False,
        metrics={k:{q:v for q,v in m.items() if q!='per_episode'} for k,m in r['metrics'].items()})
    status['current_candidate']['next_candidate_gate']=str(HERE/'NEXT_GATE_zh.md')
    status['next_actions']=[
        'Read mission_factorial_reference_v1/STAGE_REPORT_zh.md and RESEARCH_DECISION_zh.md: complete fixed four-cell DASR x ordinary-restoration original mission comparison, one actor48 known scenes',
        'Use same-recovery DASR contrast and all costs, not old hard-only19 contacts to assert necessity or victory; all failures/negative forecasts retained',
        'Original-theory goal unachieved; no automatic idea-generation restart without decision obstruction and explicit non-subsumed theorem claim']+status.get('next_actions',[])
    write(path,status)
    verify_old();verify()
    for key,h in read(HERE/'stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==h,key
    print(dict(complete=True,tests=count,goal_status='active',original_theory=False,
        native_contacts={k:m['native_contact_frames'] for k,m in r['metrics'].items()}),flush=True)


if __name__=='__main__':
    main()
