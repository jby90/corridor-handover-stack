"""Freeze the entire predeclared external diagnostic and unchanged history."""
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
from research.mission_factorial_reference_v1.finalize import OLDER as PRIOR,verify_old
OLDER=(*PRIOR,'mission_factorial_reference_v1')


def verify():
    for name in OLDER:
        for key,h in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==h,key


def main():
    assert not (HERE/'stage_audit.json').exists()
    primary,legacy=verify_old();verify()
    assert read(HERE/'preflight/results.json')['passed']
    for key,h in read(HERE/'source_lock.json').items():assert digest(ROOT/key)==h,key
    batch=read(HERE/'runs/results.json');r=read(HERE/'evaluation/results.json')
    literature=read(HERE/'prior_art_validation.json')
    assert literature['complete'] and not literature['new_theorem_found']
    audit_root=Path(literature['audit_root'])
    assert digest(audit_root/'audit_freeze.json')==literature['audit_freeze_sha256']
    for key,h in read(audit_root/'audit_freeze.json')['hashes'].items():assert digest(ROOT/key)==h,key
    manifest=read(HERE/'manifest.json')
    assert batch['complete'] and batch['all_six_jobs_attempted'] and batch['all_jobs_successful']
    assert r['complete'] and r['scene_fault_wall_pairing_exact'] and len(r['actors'])==3
    assert r['planned_native_tasks']==288 and len(batch['records'])==6
    assert [x['job'] for x in batch['records']]==manifest['jobs']
    for job in manifest['jobs']:
        root=HERE/'runs'/job['id']
        lock(root/'native_run')
        audit=read(root/'native_run/policy_audit.json')
        assert audit['root_delegate_calls']==600 and audit['policy_return_log_exact'] and audit['job']==job
    lock(HERE/'evaluation')
    lock(HERE/'contact_diagnostic')
    assert read(HERE/'contact_diagnostic/results.json')['complete']
    tests=[p for name in (*OLDER,HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    p=subprocess.run([sys.executable,'-m','pytest',*map(str,tests),'--import-mode=importlib','-q','-W','error',
        '--junitxml',str(HERE/'pytest_results.xml')],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (HERE/'pytest_output.log').write_text(p.stdout+p.stderr,encoding='utf-8')
    assert p.returncode==0,p.stdout+p.stderr
    suites=list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count=sum(int(s.attrib['tests']) for s in suites)
    assert count==318 and not any(int(s.attrib.get(k,0)) for s in suites for k in ('errors','failures','skipped'))
    registry=read(HERE/'preflight/seed_registry.json')
    lines=['# 三个冻结actor、新场景、相同软恢复：固定六作业诊断','',
        '全部6个预定作业均完成后才综合评估，共288次原生任务、144个配对场景。',
        '不是新训练、不是五个统一训练种子，也不是延长旧powered replication的确认性检验。',
        '冻结参数，任务仍为完整A/B/C；无根据中途结果调参、扩样本或删失败。','',
        '|actor|off完成|on完成|off无接触完成|on无接触完成|off接触帧|on接触帧|off平均秒|on平均秒|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a in r['actors']:
        off,on=a['off'],a['on']
        lines.append(f"|{a['actor']}|{off['completed']}|{on['completed']}|{off['native_contact_free_completions']}|{on['native_contact_free_completions']}|{off['native_contact_frames']}|{on['native_contact_frames']}|{off['mean_first_arrival_capped_frames']*.1:.4f}|{on['mean_first_arrival_capped_frames']*.1:.4f}|")
    lines+=['','## 全部144对的计数','',
        '|指标|DASR off+soft|DASR on+soft|','|---|---:|---:|']
    for key in ('episodes','completed','native_contact_free_completions','native_contact_frames',
        'native_contact_episodes','literal_overlap_frames','literal_overlap_episodes','mean_first_arrival_capped_frames'):
        lines.append(f"|{key}|{r['totals']['off'][key]:.8g}|{r['totals']['on'][key]:.8g}|")
    lines+=['','均值首次完成帧乘0.1为模拟秒，不是脚本耗时。','',
        '## 各actor配对权衡','',
        '以下差值均为on减off，描述性区间仅在该actor内按场景配对重采样。',
        '|actor|指标|均值差|描述性95%均值区间|负/零/正组数|','|---|---|---:|---|---:|']
    for a in r['actors']:
        for key in ('native_contact_frames','first_arrival_capped_frames','minimum_literal_gap_m',
            'mean_reference_error','issued_command_square_sum','issued_command_change_square_sum'):
            row=a['paired'][key];lo,hi=row['descriptive95_mean_delta']
            lines.append(f"|{a['actor']}|{key}|{row['on_minus_off_mean']:.8g}|[{lo:.8g},{hi:.8g}]|{row['negative']}/{row['equal']}/{row['positive']}|")
    lines+=['','指令平方/变化代理不是电能；没有在看结果后设计加权总分。',
        '总体保留全部600帧上限；完成不一致时的共同完成对子统计另存evaluation/results.json。','',
        '## 数据和运行证据','',
        f"种子元数据审计解析{registry['parsed_files']}份配置、{registry['seed_fields_checked']}处scene/fault字段，预定种子命中{len(registry['matches'])}处。",
        '核对范围为<=2MiB且文件名含protocol/config/spec的JSON，排除当前阶段和历史快照；不是所有历史物理场景从未出现的证明。',
        '场景/完整外生故障/实际墙轨迹均严格配对。记录的十项联合场景指纹与旧48组的重复数如下：','']
    for a in r['actors']:
        lines.append(f"- {a['actor']}: {a['duplicate_joint_scene_fingerprints_vs_previous48']} /48。")
    lines+=['','每个作业600次真实策略委托输出与任务日志逐位一致；on日志为残差后输出，off为直接网络返回。',
        '没有额外网络调用、改故障队列、真实未来故障输入或轨迹回放。',
        'CBF、补偿、CMR/PD仍保留，不能将该结果称为MAPPO裸actor独立完成。',
        'CMR分支两组仍用raw actor，软投影也影响分支选择；不是只修改一条根指令的实验。','',
        '## 数值和保证边界','']
    for a in r['actors']:
        for arm in ('off','on'):
            d=a['diagnostics'][arm]
            lines.append(f"- {a['actor']} {arm}: 恢复{d['restoration_attempted']}尝试/{d['restoration_applied']}应用/{d['restoration_failed']}失败；应用负预测间距{d['applied_negative_forecast']}次；单组投影>100ms {d['single_team_projection_over100ms']}次。")
            lines.append(f"  native接触与独立填充几何不一致帧：{a[arm]['native_vs_padded_geometry_mismatches']}。")
    lines+=['','RTX4090用于冻结actor推理；同步非实时VMAS，不是Gazebo或实机；没有通过可靠实时门槛。',
        '普通软恢复不含完整PCBF的终端CBF/递增收紧，不继承其恢复或鲁棒安全定理。',
        '三位既有actor与场景诊断不支持普遍安全、所有强基线失败或训练种子总体显著性。',
        f'新增7项测试、累计{count}项严格回归通过；历史冻结源码和三个actor哈希不变。','',
        '另有独立先验技术审计：五篇原始论文定点正文核查，未建立新增定理；不是证明一篇文献已包含全部组合。',
        '审计和原文校验见research/paired_residual_prior_art_external_v1/AUDIT_zh.md及本阶段prior_art_validation.json。',
        '原始残差零和不保证裁剪后或异质执行的质心不变；精确代数反例是基础条件核对，不是原创理论，也不否证任务完成。',
        '研究决定和下一准入见RESEARCH_DECISION_zh.md、NEXT_GATE_zh.md。目标active，原创理论未建立。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    freeze(HERE,dict(original_theory=False,objective_achieved=False,tests_total=7,combined_regression_tests=count,
        new_original_task_native_episodes=288,paired_scenes=144,actor_count=3,all_six_jobs_complete=True,
        scene_fault_wall_pairing_exact=True,totals=r['totals'],independent_confirmatory_trial=False,
        legacy_sources_unchanged=len(legacy),primary_sources_unchanged=len(primary['source_sha256']),frozen_actors_unchanged=len(primary['actors'])))
    # Keep the separately authored primary-source audit under subsequent hash checks.
    frozen=read(HERE/'stage_audit.json')
    frozen['hashes'].update(read(audit_root/'audit_freeze.json')['hashes'])
    frozen['hashes'][str((audit_root/'audit_freeze.json').relative_to(ROOT))]=digest(audit_root/'audit_freeze.json')
    write(HERE/'stage_audit.json',frozen)
    status=read(path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution']=dict(state='fixed six-job external native diagnostic evaluated and frozen',required_sessions_running=False)
    status['mission_external_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        combined_regression_tests=count,original_theory=False,objective_achieved=False,totals=r['totals'])
    status['current_candidate']['next_candidate_gate']=str(HERE/'NEXT_GATE_zh.md')
    status['next_actions']=[
        'Read mission_external_reference_v1/STAGE_REPORT_zh.md and RESEARCH_DECISION_zh.md: ALL6 fixed jobs/288 original native missions, three frozen actors with paired48 new-seed scenes each; not new training or confirmation',
        'Preserve actor-specific failures, capped arrival, native and literal geometry and all command/reference tradeoffs; no old hard-only19-frame necessity argument',
        'Original-theory goal remains unachieved; new mechanism requires genuine decision obstruction and explicit closest-theorem distinction, not numerical failure or weakened PCBF implementation']+status.get('next_actions',[])
    write(path,status)
    verify_old();verify()
    for key,h in read(HERE/'stage_audit.json')['hashes'].items():assert digest(ROOT/key)==h,key
    print(dict(complete=True,tests=count,goal_status='active',original_theory=False,totals=r['totals']),flush=True)


if __name__=='__main__':main()
