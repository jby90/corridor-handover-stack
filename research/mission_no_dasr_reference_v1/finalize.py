"""Freeze matched DASR ablation with conditional benefit and all limitations."""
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
from research.mission_clearance_reference_v1.finalize import PREVIOUS

OLDER=(*PREVIOUS,'mission_clearance_reference_v1')


def verify():
    for name in OLDER:
        for key,expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected,key


def main():
    assert not (HERE/'stage_audit.json').exists()
    primary,legacy=verify_old();verify()
    assert not read(HERE/'preflight/results.json')['passed']
    assert read(HERE/'preflight_retry2/results.json')['passed']
    for name in ('native_run','evaluation','head_audit'):
        lock(HERE/name)
    run,r,h=read(HERE/'native_run/results.json'),read(HERE/'evaluation/results.json'),read(HERE/'head_audit/results.json')
    assert run['complete'] and r['complete'] and h['complete']
    assert r['all_scene_arrays_exact'] and r['all_exogenous_faults_exact'] and r['all_walls_exact'] and r['same_projection_config']
    assert run['actor_only_root_calls']==600 and r['raw_actor_log_exact'] and r['first_observation_actor_output_exact']
    files=[p for name in (*OLDER,HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    proc=subprocess.run([sys.executable,'-m','pytest',*map(str,files),'--import-mode=importlib','-q','-W','error',
        '--junitxml',str(HERE/'pytest_results.xml')],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (HERE/'pytest_output.log').write_text(proc.stdout+proc.stderr,encoding='utf-8')
    assert proc.returncode==0,proc.stdout+proc.stderr
    suites=list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count=sum(int(s.attrib['tests']) for s in suites)
    assert count==301 and not any(int(s.attrib.get(k,0)) for s in suites for k in ('errors','failures','skipped'))
    lines=['# 同8mm条件的no-DASR完整原任务消融','',
        '完整48组开发场景，冻结actor22使用RTX4090推理；VMAS原生非实时，不是Gazebo或新训练。',
        '只删除根策略封装DASR残差/滞回；CBF、补偿、队列故障、CMR/PD及8mm联合QP保留。',
        '两个策略封装的raw actor调用对象相同；原CMR分支均直接用raw actor，未另行改规划器。',
        '初态/任务/完整外生故障/墙位姿逐位一致，初始同观测actor输出相同。',
        '600次actor-only委托调用被动记录，返回张量与no-DASR日志逐位一致，没有额外调用网络。','',
        '|原任务指标|DASR on|DASR off|','|---|---:|---:|']
    for key in ('completed','native_contact_frames','native_contact_episodes','native_contact_free_completions',
        'literal_overlap_frames','mean_first_arrival_capped_frames','minimum_literal_gap_m'):
        lines.append(f"|{key}|{r['dasr_on'][key]:.7g}|{r['dasr_off'][key]:.7g}|")
    lines+=['','## 代价和主张边界','',
        '差异集中于一个开发场景；旧端点15帧不能替代原生子步口径19帧。',
        '关闭DASR更快、指令平方和和变化代理量更低；完整逐组配对及描述性区间见evaluation/results.json。',
        '该固定设置下存在安全增量，但不是全指标支配、跨随机种子必要性或最优调参后的普遍优越性。',
        '实际CMR/PD仍保留，no-DASR绝不是MAPPO裸actor单独完成的结论。',
        '旧arm字符串必须保留以关闭另一适配器，不能用frozen_dasr标签猜测本次组件开关；见LEGACY_ARM_LABEL_zh.md。','',
        '## 名义首帧诊断','']
    for a in h['arms']:
        lines.append(f"- {a['arm']}: active拒绝{a['active_rejection_frames']}次，其中{a['rejected_with_exact_pair_margin_obstruction']}次有理想名义单对8mm减原容差的精确排除；接受方案出现此排除{a['accepted_with_exact_pair_margin_obstruction']}次。")
    lines+=['','角点/范数上界是标准凸性工具，范围只限当前首帧自由动力学和因果点估计。',
        '它不覆盖接触耦合、未来噪声/保持或完整联合安全；不是新定理、真实不可避免碰撞或浮点形式认证。',
        '“8mm无法满足”与“任何无重叠动作都不存在”不同，应检查已有可行性恢复参照。','',
        '## 依赖预检修复与验证','',
        '初次严格叶测在导入旧训练依赖时因TorchRL弃用警告失败，未到行为断言；日志和原源码保留。',
        '重试直接解析并执行冻结源码的ClassDef/FunctionDef和真实风险助手，不抑制警告，不改旧算法或依赖。',
        '父进程仍经真实配置入口核对函数身份，且完整原生运行验证了实际600次调用。见PREFLIGHT_NOTES.md。',
        f'新增5项测试，累计{count}项回归通过；历史源码和三个actor哈希不变。','',
        '## 研究决定','',
        '本轮支持固定强参照下DASR有条件安全增量，不支持将标准pair force/滞回直接包装为原创理论。',
        '下一项先检查可行性恢复机制、等预算缓冲设置与发表理论前提；不能把弱化PCBF当作完整复现。',
        '详见RESEARCH_DECISION_zh.md、FEASIBILITY_REFERENCE_zh.md与NEXT_GATE_zh.md。',
        '原目标active，未建立超越完整强基线的原创理论。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(path,HERE/'prior_continuation_status.json')
    freeze(HERE,dict(original_theory=False,objective_achieved=False,tests_total=5,combined_regression_tests=count,
        new_original_task_native_episodes=48,known_development_scenes=48,independent_confirmation=False,
        ablation='DASR root policy residual and trigger only',actor_only_root_calls=600,raw_actor_return_log_exact=True,
        dasr_on_metrics=r['dasr_on'],dasr_off_metrics=r['dasr_off'],full_scene_fault_wall_pairing_exact=True,
        head_diagnostic_exact_scope=h['exact_scope'],initial_dependency_preflight_failure_retained=True,
        universal_component_redundancy_proven=False,legacy_sources_unchanged=len(legacy),
        primary_sources_unchanged=len(primary['source_sha256']),frozen_actors_unchanged=len(primary['actors'])))
    status=read(path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution']=dict(state='matched noDASR8mm original mission ablation terminal',required_sessions_running=False,
        original_task_native_episodes=48,actor_only_calls=600)
    status['mission_no_dasr_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        dasr_on_metrics={k:v for k,v in r['dasr_on'].items() if k!='per_episode'},
        dasr_off_metrics={k:v for k,v in r['dasr_off'].items() if k!='per_episode'},
        conditional_safety_increment_observed=True,original_theory=False,objective_achieved=False,combined_regression_tests=count)
    status['current_candidate']['next_candidate_gate']=str(HERE/'NEXT_GATE_zh.md')
    status['next_actions']=[
        'Latest mission_no_dasr_reference_v1: full48 original missions, same8mm jointQP, root DASR residual/trigger removed ONLY; raw actor600 returned arrays exact and all scene/fault/wall pairing exact',
        'DASRon48/48 no-contact completions vs off47/48, off19 native AND literal contact frames in episode7; off faster/lower command proxies; conditional component benefit not theoretical novelty',
        'ALL selected failures/contact heads: on6/32 and off40/71 rejected frames have exact ideal nominal single-pair requested-margin obstruction; not physical/global impossibility or a safe joint action',
        'Next standard feasibility restoration and fair margin settings before claiming necessity vs complete strong baselines; do not label simple slackQP as full PCBF without terminal/tightening premises; do_not_generate still binding']+status.get('next_actions',[])
    write(path,status)
    verify_old();verify()
    for key,expected in read(HERE/'stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==expected,key
    print(dict(complete=True,tests=count,dasr_on_contacts=r['dasr_on']['native_contact_frames'],
        dasr_off_contacts=r['dasr_off']['native_contact_frames'],original_theory=False,goal_status='active'),flush=True)


if __name__=='__main__':
    main()
