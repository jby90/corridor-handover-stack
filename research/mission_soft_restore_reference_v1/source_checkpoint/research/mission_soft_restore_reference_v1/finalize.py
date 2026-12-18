"""Freeze standard-reference evidence without upgrading it to original theory."""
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
from research.mission_no_dasr_reference_v1.finalize import OLDER as PRIOR,verify_old
OLDER=(*PRIOR,'mission_no_dasr_reference_v1')


def verify():
    for name in OLDER:
        for key,h in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==h,key


def main():
    assert not (HERE/'stage_audit.json').exists()
    primary,legacy=verify_old();verify()
    assert not read(HERE/'preflight_retry2/results.json')['passed']
    assert read(HERE/'preflight_retry3/results.json')['passed']
    for folder in ('native_run','evaluation'):
        lock(HERE/folder)
    run,r=read(HERE/'native_run/results.json'),read(HERE/'evaluation/results.json')
    assert run['complete'] and run['root_calls']==600 and run['raw_actor_return_log_exact']
    assert r['scene_fault_wall_pairing_exact'] and r['complete']
    files=[p for name in (*OLDER,HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    p=subprocess.run([sys.executable,'-m','pytest',*map(str,files),'--import-mode=importlib','-q','-W','error',
        '--junitxml',str(HERE/'pytest_results.xml')],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (HERE/'pytest_output.log').write_text(p.stdout+p.stderr,encoding='utf-8')
    assert p.returncode==0,p.stdout+p.stderr
    suites=list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count=sum(int(s.attrib['tests']) for s in suites)
    assert count==307 and not any(int(s.attrib.get(k,0)) for s in suites for k in ('errors','failures','skipped'))
    rows=['# 标准名义软恢复：完整原任务对照','',
        '目的：检查硬QP失败后直接返回原请求是否削弱了参照，不是将普通松弛优化称为新方法。',
        '48组既有开发场景、冻结actor22、RTX4090推理、600帧、真实增益/延迟/保持/噪声/裁剪。',
        '没有新训练；同步非实时VMAS，不是新Gazebo或实机验证。','',
        '|原任务指标|DASR on8mm|DASR off8mm|DASR off8mm+软恢复|','|---|---:|---:|---:|']
    for key in ('completed','native_contact_free_completions','native_contact_frames','literal_overlap_frames',
        'native_contact_episodes','mean_first_arrival_capped_frames','minimum_literal_gap_m','minimum_padded_gap_m'):
        rows.append('|'+key+'|'+'|'.join(f"{r['metrics'][k][key]:.8g}" for k in ('dasr_on','dasr_off','dasr_off_soft'))+'|')
    rows+=['','平均首次完成帧乘0.1才是模拟秒，不是程序运行秒。','',
        '|指令代理量均值|DASR on|DASR off|DASR off+软恢复|','|---|---:|---:|---:|']
    for key in ('mean_reference_error','issued_command_square_sum','delivered_force_square_sum','issued_command_change_square_sum'):
        rows.append('|'+key+'|'+'|'.join(f"{r['proxy_means'][k][key]:.8g}" for k in ('dasr_on','dasr_off','dasr_off_soft'))+'|')
    d=r['diagnostics']
    rows+=['','## 恢复和失败','',
        f"原任务有效帧内尝试{d['restoration_attempted']}次，应用{d['restoration_applied']}次，失败{d['restoration_failed']}次。",
        f"已应用方案中预测负几何间距{d['applied_predicted_negative_margin']}次，松弛超过请求8mm为{d['applied_slack_above_requested_clearance']}次。",
        f"最大已应用松弛{d['maximum_applied_slack_m']}m。松弛接受绝不是硬安全证书。",
        f"有效原任务中单组投影调用超过100ms有{d['active_projection_calls_above100ms']}次；此口径还不是整批48组控制帧。",
        f"全部native运行耗时{run['elapsed_seconds']:.3f}s。没有通过可靠实时控制门槛。",'',
        '## 证据边界','',
        '场景/完整外生故障/墙轨迹严格配对，首观测actor输出相同；干预后的状态正常反馈，未强制相同轨迹。',
        '保留全部48组、未完成上限和所有求解失败；完整逐组结果与描述性配对区间见evaluation/results.json。',
        '该普通共同松弛LP+性能QP没有终端CBF与递增收紧，不是完整PCBF复现，也不继承恢复或鲁棒安全定理。',
        '一位actor和已使用的开发场景不能说明跨训练种子、独立泛化或最优调参后所有强基线已被超越。',
        '初次新增预检3通过2失败，参数数量错误修复，失败日志和源码保留；未运行错误版native实验。',
        f'新增6项测试，累计{count}项严格回归通过；历史阶段、原始源码与三个actor哈希保持不变。',
        '目标保持active，尚未建立超越完整强基线的理论原创。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(rows),encoding='utf-8')
    path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(path,HERE/'prior_continuation_status.json')
    freeze(HERE,dict(original_theory=False,objective_achieved=False,tests_total=6,combined_regression_tests=count,
        new_original_task_native_episodes=48,independent_confirmation=False,actor_count=1,
        scene_fault_wall_pairing_exact=True,metrics=r['metrics'],diagnostics=d,
        complete_PC_BF_reproduction=False,legacy_sources_unchanged=len(legacy),
        primary_sources_unchanged=len(primary['source_sha256']),frozen_actors_unchanged=len(primary['actors'])))
    status=read(path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution']=dict(state='ordinary soft-restoration original mission reference terminal',required_sessions_running=False)
    status['mission_soft_restoration_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        combined_regression_tests=count,original_theory=False,objective_achieved=False,
        metrics={k:{q:v for q,v in m.items() if q!='per_episode'} for k,m in r['metrics'].items()})
    status['current_candidate']['next_candidate_gate']=str(HERE/'NEXT_GATE_zh.md')
    status['next_actions']=[
        'Read mission_soft_restore_reference_v1/STAGE_REPORT_zh.md and RESEARCH_DECISION_zh.md: full48 original missions with ordinary nominal minimax soft recovery on hard-QP failures, not PCBF reproduction',
        'Preserve all soft-accepted negative margin forecasts and native contacts; do not equate soft optimization feasibility with safety or use one development actor as confirmatory superiority',
        'No new original theory established; next gate requires original-task unmet capability and non-subsumed theorem claim, not more renamed standard solver layers']+status.get('next_actions',[])
    write(path,status)
    verify_old();verify()
    for key,h in read(HERE/'stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==h,key
    print(dict(complete=True,tests=count,goal_status='active',original_theory=False,
        native_contacts={k:m['native_contact_frames'] for k,m in r['metrics'].items()}),flush=True)


if __name__=='__main__':
    main()
