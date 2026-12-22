"""Freeze a standard prefix diagnostic without promoting warnings to efficacy."""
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
from research.execution_guarantee_contract_v1.finalize import OLDER as PRIOR,verify_old
OLDER=(*PRIOR,'execution_guarantee_contract_v1')


def verify():
    for name in OLDER:
        for key,h in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==h,key


if __name__=='__main__':
    assert not (HERE/'stage_audit.json').exists()
    primary,legacy=verify_old();verify()
    assert read(HERE/'preflight/results.json')['passed']
    assert read(HERE/'preflight_retry2/results.json')['passed']
    assert not read(HERE/'audit/failure.json')['complete']
    for name in ('audit','audit_retry2'):lock(HERE/name)
    r=read(HERE/'audit_retry2/results.json');assert r['complete']
    assert len(r['records'])==1630 and r['supported_pair_frames']==r['eligible_pair_frames']
    tests=[p for name in (*OLDER,HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    p=subprocess.run([sys.executable,'-m','pytest',*map(str,tests),'--import-mode=importlib','-q','-W','error',
        '--junitxml',str(HERE/'pytest_results.xml')],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (HERE/'pytest_output.log').write_text(p.stdout+p.stderr,encoding='utf-8')
    assert p.returncode==0,p.stdout+p.stderr
    suites=list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count=sum(int(s.attrib['tests']) for s in suites)
    assert count==326 and not any(int(s.attrib.get(k,0)) for s in suites for k in ('errors','failures','skipped'))
    lines=['# 因果队列前缀：标准不确定性条件能否更早提示','',
        '冻结事故actor22-off episode39，检查0..162全部10对，共1630个对子时刻。',
        f"其中{r['eligible_pair_frames']}个有正不可控前缀，全部满足本自由速度模型检查；其他不是已安全。",
        '只用当前观测、自己的队列与上一帧可用B_t，不读取真实参数、hold/noise或未来实际轨迹。','',
        f"- 8mm数值充分条件首次不能通过：frame{r['first_numerically_uncertified8mm_frame']}。",
        f"- 无重叠数值充分条件首次不能通过：frame{r['first_numerically_uncertified_nonoverlap_frame']}。",
        f"- 区间不能通过但点模型无重叠仍通过的帧：{r['nominal_nonoverlap_pass_interval_fail_frames']}。",
        '- 原生接触首次161帧；两种门槛分别提前22与5个0.1秒周期，不能混用。','',
        '盒距离下界失败只代表不能认证，不是可实现碰撞轨迹、物理不可避免或找到安全新指令。',
        '没有部署、重训练、新原生任务、Gazebo或实机；标准队列/可达性思想不作为创新。',
        '自由运动假设、静态参数/缓存外包、条件噪声/保持范围与浮点计算均保留限制。',
        '不是完整Singletary CBF/PSF/PCBF：没有不变后备、连续时间/墙面/原生尾力和递归保证。','',
        '初次四项叶测通过，但runner变量名笔误导致NameError；失败元数据与精确源码保留。',
        '加入同模型比较器的delay3不变性及delay0负控后，retry2完成；没有放宽模型或门槛。',
        f'新增5项测试，累计{count}项严格回归通过；历史冻结源码、文献审计和三个actor不变。','',
        'RESEARCH_DECISION_zh.md解释为何这削弱旧必要性主张，但尚不能证明标准控制器已避免事故。',
        'NEXT_GATE_zh.md规定下一步：保留原任务重构理论问题，不再残差调参。目标active，理论原创未建立。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(path,HERE/'prior_continuation_status.json')
    freeze(HERE,dict(original_theory=False,objective_achieved=False,tests_total=5,combined_regression_tests=count,
        posthoc_known_incident=True,pair_frames=1630,eligible_pair_frames=r['eligible_pair_frames'],
        first_uncertified_nonoverlap_frame=r['first_numerically_uncertified_nonoverlap_frame'],
        first_uncertified8mm_frame=r['first_numerically_uncertified8mm_frame'],
        new_native_trials=0,new_safe_command_found=False,physical_inevitability_proved=False,
        full_CBF_reproduction=False,formal_interval_certificate=False,initial_failure_preserved=True,
        legacy_sources_unchanged=len(legacy),primary_sources_unchanged=len(primary['source_sha256']),frozen_actors_unchanged=len(primary['actors'])))
    status=read(path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution']=dict(state='standard causal queue-prefix numerical diagnostic terminal',required_sessions_running=False)
    status['causal_queue_prefix_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        combined_regression_tests=count,original_theory=False,objective_achieved=False,
        first_nonoverlap_uncertified=r['first_numerically_uncertified_nonoverlap_frame'],
        first8mm_uncertified=r['first_numerically_uncertified8mm_frame'],new_safe_command_found=False)
    status['current_candidate']['next_candidate_gate']=str(HERE/'NEXT_GATE_zh.md')
    status['next_actions']=[
        'Read causal_queue_prefix_reference_v1/STAGE_REPORT_zh.md and RESEARCH_DECISION_zh.md: all1630 pair/frames0..162, existing causal interval-prefix condition numerically uncertified at156(0mm),139(8mm) before contact161',
        'This is a sufficient-condition warning, not deployed collision avoidance, physical inevitability, formal native reachability, complete CBF reproduction or new theory',
        'Stop residual tuning and repeated variants; default preserve original task while reframing theory/main method; user scope preference asked asynchronously, no response is not a blocker',
        'New-theorem/strong-baseline objective active and unachieved; do_not_generate gate remains until a genuine non-subsumed decision-relevant delta exists']+status.get('next_actions',[])
    write(path,status)
    verify_old();verify()
    for key,h in read(HERE/'stage_audit.json')['hashes'].items():assert digest(ROOT/key)==h,key
    print(dict(complete=True,tests=count,first_uncertified0mm=r['first_numerically_uncertified_nonoverlap_frame'],
        first_uncertified8mm=r['first_numerically_uncertified8mm_frame'],original_theory=False,goal_status='active'),flush=True)
