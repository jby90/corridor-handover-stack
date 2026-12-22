"""Freeze an empirical premise audit, not an original safety theorem."""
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
from research.mission_external_reference_v1.finalize import OLDER as PRIOR,verify_old
OLDER=(*PRIOR,'mission_external_reference_v1')


def verify():
    for name in OLDER:
        for key,h in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==h,key


if __name__=='__main__':
    assert not (HERE/'stage_audit.json').exists()
    primary,legacy=verify_old();verify()
    assert not read(HERE/'preflight/results.json')['passed']
    assert read(HERE/'preflight_retry2/results.json')['passed']
    for name in ('audit','assessment'):lock(HERE/name)
    run,r=read(HERE/'audit/results.json'),read(HERE/'assessment/results.json')
    assert run['complete'] and run['all_six_attempted'] and r['complete']
    assert len(run['records'])==6 and all(a['channel_reconstruction_bitwise_exact'] for a in run['records'])
    tests=[p for name in (*OLDER,HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    p=subprocess.run([sys.executable,'-m','pytest',*map(str,tests),'--import-mode=importlib','-q','-W','error',
        '--junitxml',str(HERE/'pytest_results.xml')],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (HERE/'pytest_output.log').write_text(p.stdout+p.stderr,encoding='utf-8')
    assert p.returncode==0,p.stdout+p.stderr
    suites=list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count=sum(int(s.attrib['tests']) for s in suites)
    assert count==321 and not any(int(s.attrib.get(k,0)) for s in suites for k in ('errors','failures','skipped'))
    lines=['# 执行保证契约及288条新轨迹的旁路前提核验','',
        '没有新控制器、actor训练、原生任务、Gazebo或实机实验。所有行为和冻结结果不变。',
        '复用既有运动观测器与AgeState，参数未放宽；每组先保存因果输出，再读取真值评分。',
        '下一帧可用性和未来前缀不变性经过测试；全6组源通道重建逐位一致。','',
        '|指标|计数|','|---|---:|',f"|全部机器人时刻|{r['total_robot_frames']}|",
        f"|任务完成前机器人时刻|{r['total_active_robot_frames']}|",
        f"|经验运动力盒遗漏|{r['observed_force_box_misses']}|",
        f"|声明前缀条件成立时的状态遗漏|{r['conditional_misses']}|",
        f"|全600帧状态遗漏|{r['full_misses']}|",f"|任务完成前状态遗漏|{r['active_misses']}|",'',
        '力盒包含宽[-1,1]回退；紧运动盒和数值半径不构成实机传感器或浮点形式化保证。',
        '全程与原任务内的遗漏不能混淆；配对共享故障，不当独立越界样本。','',
        '|作业|全程遗漏|任务内遗漏|任务内前缀越界帧|最大真实hold年龄|','|---|---:|---:|---:|---:|']
    for j in r['jobs']:
        lines.append(f"|{j['job']}|{j['full_misses']}|{j['active_misses']}|{j['active_declared_prefix_failed_frames']}|{j['maximum_true_hold_age']}|")
    lines+=['','## 接触前信息与缺失的保证','',
        'actor22 off episode39的158..162决策前，声明/观测前缀条件成立，真实g/d/cache均保留；',
        '两台delay3已单独保留，年龄仍有歧义。点估计也在保留分量中，不是一个被该集合排除的参数。',
        '这排除了“必然根本观察不到”的轻率归因；但当前状态包含真值并不保证所有未来执行安全。',
        '增广信息、联合几何可达性、实际执行后备和任务进展不能互相替代。','',
        '## 理论定位','',
        'GUARANTEE_CONTRACT_zh.md分开定义输入、缓存/队列、决策信息、残差零和、任务语义、首次完成和安全时域。',
        '与已有延迟CBF/PSF/PCBF前提的差异目前是未补齐的认证/实现条件，不是已经成立的新理论。',
        '窄C7、静态参考和完成后捕获等旧结果保留原范围，不重做、不扩大为全领域不可能。','',
        '初次测试构造误让五台车违背健康条件，冻结估计器正确报错；改为仅一台未来变化后通过，原失败和源码保留。',
        f'新增3项测试，累计{count}项严格回归通过，历史冻结源码、独立文献审计和三个actor哈希不变。',
        '下一项限制见NEXT_GATE_zh.md；目标active，未建立超越强基线的原创理论。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(path,HERE/'prior_continuation_status.json')
    freeze(HERE,dict(original_theory=False,objective_achieved=False,tests_total=3,combined_regression_tests=count,
        new_native_trials=0,new_training=False,source_channel_robot_frames_exact=r['total_robot_frames'],
        observed_force_box_misses=r['observed_force_box_misses'],conditional_state_misses=r['conditional_misses'],
        full_state_misses=r['full_misses'],active_state_misses=r['active_misses'],
        causal_output_saved_before_truth_access=True,legacy_sources_unchanged=len(legacy),
        primary_sources_unchanged=len(primary['source_sha256']),frozen_actors_unchanged=len(primary['actors'])))
    status=read(path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution']=dict(state='execution guarantee contract and passive external premise audit terminal',required_sessions_running=False)
    status['execution_contract_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        combined_regression_tests=count,original_theory=False,objective_achieved=False,
        conditional_misses=r['conditional_misses'],full_misses=r['full_misses'],active_misses=r['active_misses'])
    status['current_candidate']['next_candidate_gate']=str(HERE/'NEXT_GATE_zh.md')
    status['next_actions']=[
        'Read execution_guarantee_contract_v1/GUARANTEE_CONTRACT_zh.md and STAGE_REPORT_zh.md: frozen observer pass over all288 existing trajectories;864000 source-channel robot frames exact, no new controller/native trial',
        'Conditional state coverage0 misses but full708/active185 misses after finite-bound premise violations; do not report unconditional sensor/state/safety guarantee',
        'Incident decision158..162 has true state and used point parameters retained in causal B_t; not information-theoretic unobservability, not proof all MPC fails',
        'Next verify existing queue/uncertainty safety prefix conditions on same causal snapshots, no residual retuning or duplicate observer replay; novelty gate remains closed']+status.get('next_actions',[])
    write(path,status)
    verify_old();verify()
    for key,h in read(HERE/'stage_audit.json')['hashes'].items():assert digest(ROOT/key)==h,key
    print(dict(complete=True,tests=count,full_misses=r['full_misses'],active_misses=r['active_misses'],
        original_theory=False,goal_status='active'),flush=True)
