"""Freeze original-task scope and contact semantics audit."""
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
from research.cost_margin_native_reference_v1.finalize import PREVIOUS

OLDER=(*PREVIOUS,'cost_margin_native_reference_v1')


def verify():
    for name in OLDER:
        for key,expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected,key


def main():
    assert not (HERE/'stage_audit.json').exists()
    primary,legacy=verify_old();verify()
    lock(HERE/'audit');lock(HERE/'audit_retry2')
    r=read(HERE/'audit_retry2/results.json')
    assert r['complete'] and r['recorded_runs']==96
    assert all(len(a['per_team_minimum_literal_gap_m'])==48 for a in r['arms'])
    assert all(a['native_vs_padded_geometry_mismatches']==0 for a in r['arms'])
    files=[p for name in (*OLDER,HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    proc=subprocess.run([sys.executable,'-m','pytest',*map(str,files),'--import-mode=importlib','-q','-W','error',
        '--junitxml',str(HERE/'pytest_results.xml')],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (HERE/'pytest_output.log').write_text(proc.stdout+proc.stderr,encoding='utf-8')
    assert proc.returncode==0,proc.stdout+proc.stderr
    suites=list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count=sum(int(s.attrib['tests']) for s in suites)
    assert count==293 and not any(int(s.attrib.get(k,0)) for s in suites for k in ('errors','failures','skipped'))
    lines=['# 原始A/B/C任务障碍核查','',
        '事后全量读取96条冻结canonical原生轨迹，不是新独立实验；不含后完成停车子问题。',
        'native接触与literal实体重叠分开；墙接触有4/600m padding，机器人对无该padding。',
        '全部active帧的独立padding几何与native标记零不一致，没有修改判据强行对齐。','',
        '|方案|首次完成|平均首次完成步|native接触帧|literal重叠帧|','|---|---:|---:|---:|---:|']
    for a in r['arms']:
        lines.append(f"|{a['arm']}|{a['completed']}/48|{a['mean_first_arrival']:.6f}|{a['native_contact_frames']}|{a['literal_overlap_frames']}|")
    a=r['arms'][1]
    lines+=['','## 剩余现象在哪里','',
        '更强联合QP的3个native接触帧都在episode32/frame210..212、目标B阶段，且墙正在移动。',
        '它们没有literal重叠，不应混称实体穿透；也不能因literal为0删除native接触。',
        'B阶段共有10次local_qp_not_solved，A/C阶段没有该拒绝。局部primal infeasible',
        '不是全局不可达、更不是所有鲁棒MPC/PSF不可能。','',
        '|阶段|active帧|native接触帧|literal重叠帧|wall motion帧|','|---|---:|---:|---:|---:|']
    for p in a['phase_metrics']:
        lines.append(f"|{p['target']}|{p['active_frames']}|{p['native_contact_frames']}|{p['literal_overlap_frames']}|{p['wall_motion_frames']}|")
    lines+=['','## 研究决定','',
        '该原任务剩余现象尚不足以证明新理论缺口。下一步先核对普通较大clearance参照，',
        '完整48组从起点运行，不只选episode32，不改模型/队列/故障制造优势。',
        '若普通参照足够，则收敛该现象；若不足，仍须具体机制和最接近定理对照。',
        '初次输出的per_team字段误存逐active帧分布，源码/原数据保留；仅修正导出分组，',
        '正确输出在audit_retry2，详见SCHEMA_CORRECTION.md，所有主接触/阶段统计不变。',
        f'新增2项几何/运动定义测试，累计{count}项通过，原源码与三个actor未变。',
        '未建立原创理论或超越强基线，原目标active。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(path,HERE/'prior_continuation_status.json')
    freeze(HERE,dict(original_theory=False,objective_achieved=False,tests_total=2,combined_regression_tests=count,
        frozen_runs_audited=96,new_native_rollouts=0,contact_geometry_mismatches=0,
        schema_correction_retained=True,legacy_sources_unchanged=len(legacy),
        primary_sources_unchanged=len(primary['source_sha256']),frozen_actors_unchanged=len(primary['actors'])))
    status=read(path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution']=dict(state='original mission obstruction audit terminal',required_sessions_running=False,
        frozen_runs_audited=96,new_native_rollouts=0)
    status['mission_obstruction_audit_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        native_vs_padded_geometry_mismatches=0,remaining_native_contact_frames=3,literal_overlap_frames=0,
        original_theory=False,objective_achieved=False,combined_regression_tests=count)
    status['current_candidate']['next_candidate_gate']=str(HERE/'NEXT_GATE_zh.md')
    status['next_actions']=[
        'Latest mission_obstruction_audit_v1: full96 canonical original-task traces, all active native flags match explicit wall-padding geometry; no new physics',
        'Strong jointQP remaining3 contact frames are episode32/frame210..212 moving-wall B-stage padded wall contacts, NOT literal overlap; only10 localQP rejections occur in B',
        'Next ordinary larger-clearance full48 development reference before calling a theoretical gap; retain original mission/queues/faults/kernel and all failures; do_not_generate still binding']+status.get('next_actions',[])
    write(path,status)
    verify_old();verify()
    for key,expected in read(HERE/'stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==expected,key
    print(dict(complete=True,tests=count,original_theory=False,goal_status='active'),flush=True)


if __name__=='__main__':
    main()
