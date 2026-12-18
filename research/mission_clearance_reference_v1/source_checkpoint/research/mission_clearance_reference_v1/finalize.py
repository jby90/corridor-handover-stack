"""Freeze ordinary whole-mission parameter reference without claiming innovation."""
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
from research.coherent_history_reference_v1.finalize import verify_old
from research.mission_obstruction_audit_v1.finalize import OLDER

PREVIOUS=(*OLDER,'mission_obstruction_audit_v1')


def verify():
    for name in PREVIOUS:
        for key,expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected,key


def report(r,run,count):
    lines=['# 原任务普通8mm缓冲距离强参照','',
        '这是已知开发集上的单一标准参数诊断，不是新算法、独立确认队列或原创理论。',
        '原始A/B/C任务从reset完整48组运行，actor22在RTX4090推理；VMAS原生非实时，',
        '不是后完成停车窗口、Gazebo或真机。','',
        '## 唯一控制改变','',
        'JointQueueConfig.clearance由.002改.008m；wall padding4/600m另外保留。',
        'H8、trust2、SQP、actor/CMR、估计接口、自己已有队列、完整故障和物理内核不变。',
        '场景/初态/任务参数、全部外生故障、完整实际墙位姿逐位一致，身份hook未改命令。','',
        '|原任务指标|旧2mm联合QP|普通8mm联合QP|','|---|---:|---:|']
    for key,label in (('completed','完成组数'),('native_contact_frames','native接触帧'),
        ('native_contact_episodes','native接触组数'),('native_contact_free_completions','无native接触完成组数'),
        ('literal_overlap_frames','literal重叠帧'),('mean_first_arrival_capped_frames','平均首次完成步（失败600封顶）'),
        ('minimum_literal_gap_m','全体最小literal间隙/m'),('minimum_padded_gap_m','全体最小padding后间隙/m')):
        lines.append(f"|{label}|{r['original'][key]:.7g}|{r['buffered'][key]:.7g}|")
    lines+=['','## 同条件逐组连续指标','',
        '|指标均值|旧2mm|普通8mm|新低/同/高组数|','|---|---:|---:|---|']
    for key in ('mean_reference_error','issued_command_square_sum','delivered_force_square_sum','issued_command_change_square_sum'):
        x=r['paired_summary'][key]
        lines.append(f"|{key}|{x['original_mean']:.7g}|{x['buffered_mean']:.7g}|{x['buffered_lower']}/{x['equal']}/{x['buffered_higher']}|")
    lines+=['','全部48组和共同完成组分别保留；失败未从全样本均值、接触或完成统计删除。',
        '完整差值和描述性bootstrap见evaluation/results.json，开发场景/单actor不作确认性推断。',
        '指令/执行力平方和与变化是代理量，不是电耗/物理能量或能效实测。',
        'native接触不能混称literal实体重叠，两者均按原协议到首次完成为止统计。','',
        '## 计算与拒绝','',
        f"完整600帧重放实测{run['elapsed_seconds']:.3f}s；未做真实时钟推进的deadline执行，不证明10Hz。",
        f"旧active QP：{r['full600_QP_diagnostics']['original']['active_task']}。",
        f"新active QP：{r['full600_QP_diagnostics']['buffered']['active_task']}。",
        '所有拒绝保留并沿用原指令；局部失败不证明全局/所有控制器不可行。','',
        '## 如何用于创新判断','',
        '该参照检验是否简单保守参数就足以消除当前剩余现象。无论结果如何，都不能',
        '把它包装成新理论；更不能把旧默认2mm故意写成所有已有方法的最强能力。',
        '需根据完整配对结果决定是否收敛该现象，再提出有原任务必要性的非重复命题。',
        '本轮结果与下一项no-DASR同条件消融准入见RESEARCH_DECISION_zh.md；当前两方案都保留DASR，不能据此断言它无用。',
        '当前没有建立原创理论、完整鲁棒PSF/递归安全或新方法相对强基线优势，原目标active。',
        f'新增3项配置/任务口径/代理量测试，累计{count}项通过，原源码与三个actor未变。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    assert not (HERE/'stage_audit.json').exists()
    primary,legacy=verify_old();verify()
    assert read(HERE/'preflight/results.json')['passed']
    lock(HERE/'native_run');lock(HERE/'evaluation')
    run,r=read(HERE/'native_run/results.json'),read(HERE/'evaluation/results.json')
    assert run['complete'] and r['complete'] and r['all_scene_arrays_exact'] and r['all_exogenous_faults_exact'] and r['all_walls_exact']
    files=[p for name in (*PREVIOUS,HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    proc=subprocess.run([sys.executable,'-m','pytest',*map(str,files),'--import-mode=importlib','-q','-W','error',
        '--junitxml',str(HERE/'pytest_results.xml')],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (HERE/'pytest_output.log').write_text(proc.stdout+proc.stderr,encoding='utf-8')
    assert proc.returncode==0,proc.stdout+proc.stderr
    suites=list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count=sum(int(s.attrib['tests']) for s in suites)
    assert count==296 and not any(int(s.attrib.get(k,0)) for s in suites for k in ('errors','failures','skipped'))
    report(r,run,count)
    path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(path,HERE/'prior_continuation_status.json')
    freeze(HERE,dict(original_theory=False,objective_achieved=False,tests_total=3,combined_regression_tests=count,
        new_original_task_native_episodes=48,known_development_scenes=48,independent_confirmation=False,
        only_control_change='JointQueueConfig.clearance.002 to.008',original_metrics=r['original'],buffered_metrics=r['buffered'],
        all_scene_fault_wall_pairing_exact=True,legacy_sources_unchanged=len(legacy),
        primary_sources_unchanged=len(primary['source_sha256']),frozen_actors_unchanged=len(primary['actors'])))
    status=read(path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution']=dict(state='ordinary8mm clearance original mission reference terminal',required_sessions_running=False,
        original_task_native_episodes=48)
    status['mission_clearance_reference_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        original_metrics={k:v for k,v in r['original'].items() if k!='per_episode'},
        buffered_metrics={k:v for k,v in r['buffered'].items() if k!='per_episode'},
        original_theory=False,objective_achieved=False,combined_regression_tests=count)
    status['current_candidate']['next_candidate_gate']=str(HERE/'NEXT_GATE_zh.md')
    status['next_actions']=[
        'Latest mission_clearance_reference_v1: ALL48 original A/B/C missions from reset, ordinary buffer.002 to.008 ONLY; original H8/actor/queues/faults/kernel unchanged',
        'Read complete first-completion task metrics, all successes/failures/contact definitions and command proxies; all scene/fault/wall pairing exact',
        'Known development-set one-parameter diagnostic, not independent confirmation, novel controller, robust PSF or theoretical originality; do_not_generate still binding',
        'Ordinary8mm yields48/48 native-contact-free completions, but BOTH compared arms retainDASR; do NOT infer noDASR equivalence',
        'Next inspect ActorOnlyPolicy vs ResidualPolicyAction differences, then matched full48 noDASR8mm original-task ablation without changing other safeguards/recovery; necessity test not novelty certificate']+status.get('next_actions',[])
    write(path,status)
    verify_old();verify()
    for key,expected in read(HERE/'stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==expected,key
    print(dict(complete=True,tests=count,original_theory=False,goal_status='active',
        buffered_completed=r['buffered']['completed'],buffered_native_contacts=r['buffered']['native_contact_frames']),flush=True)


if __name__=='__main__':
    main()
