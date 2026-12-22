"""Freeze analytic enclosures, exact guard proof and actual structural checks."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest


def lock(directory):
    for key,expected in read(directory/'source_lock.json').items():
        archive=directory/'source_checkpoint'/key
        assert digest(archive if archive.exists() else ROOT/key)==expected,(str(directory),key)


def freeze(folder,summary):
    checkpoint=folder/'source_checkpoint'
    checkpoint.mkdir(exist_ok=False)
    for source in list(folder.glob('*.py'))+list(folder.glob('*.md')):
        target=checkpoint/source.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
    files=[p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts
        and p.name!='stage_audit.json' and p.suffix in ('.py','.md','.json','.npz','.xml','.log')]
    write(folder/'stage_audit.json',dict(complete=True,**summary,
        hashes={str(p.relative_to(ROOT)):digest(p) for p in files}))


def main():
    guard=ROOT/'research/robust_forest_guard_v1'
    assert not (HERE/'stage_audit.json').exists() and not (guard/'stage_audit.json').exists()
    for stage in ('temporal_forest_reference_v1','risk_attribution_reference_v1','long_plan_reference_v1',
                  'renewal_hold_reference_v1','causal_plan_reference_v1','plan_commitment_reference_v1'):
        for key,expected in read(ROOT/'research'/stage/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected,key
    primary=read(ROOT/'results/c3mr_contact_mitigation_final_protocol_v1/protocol.json')
    legacy=read(ROOT/'research/intervention_opportunity_v1/budget12/source_lock.json')
    for mapping in (primary['source_sha256'],legacy):
        for key,expected in mapping.items():
            assert digest(ROOT/key)==expected,key
    for actor in primary['actors']:
        assert digest(ROOT/actor['run']/'final_actor.pt')==actor['actor_sha256']
    for folder in (HERE/'runs',guard/'runs',guard/'structure_checks'):
        lock(folder)
    bracket=read(HERE/'runs/results.json')
    counter=read(guard/'runs/results.json')
    proof=read(guard/'exact_rational_proof.json')
    structure=read(guard/'structure_checks/results.json')
    assert all(r['complete'] for r in (bracket,counter,proof,structure))
    assert len(bracket['records'])==4 and bracket['conditional_numerical_passes']==1
    assert [r['target_met'] for r in bracket['records']]==[True,True,False,False]
    assert not bracket['formal_certificate']
    assert proof['all_comparisons_exact_rational'] and counter['strongest_small_reference_is_tighter_than_coupled_bound']
    assert all(r['all_atomic_gain_slopes_exactly_zero'] and r['all_cauchy_inequalities_passed'] for r in structure['records'])
    stages=('plan_commitment_reference_v1','pulse_actor_feedback_v1','continuous_temperature_reference_v1',
        'physical_clearance_audit_v1','full_pair_physics_reference_v1','causal_plan_reference_v1',
        'renewal_hold_reference_v1','long_plan_reference_v1','risk_attribution_reference_v1',
        'temporal_forest_reference_v1','temporal_enclosure_reference_v1','robust_forest_guard_v1')
    files=[]
    for stage in stages:
        files+=sorted((ROOT/'research'/stage).glob('test_*.py'))
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    tests=subprocess.run([sys.executable,'-m','pytest',*map(str,files),'--import-mode=importlib','-q','-W','error',
        '--junitxml',str(HERE/'pytest_results.xml')],cwd=ROOT,env=env,capture_output=True,text=True,
        encoding='utf-8',errors='replace')
    (HERE/'pytest_output.log').write_text(tests.stdout+tests.stderr,encoding='utf-8')
    assert tests.returncode==0,tests.stdout+tests.stderr
    suites=list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count=sum(int(s.attrib['tests']) for s in suites)
    assert count==73 and not any(int(s.attrib.get(k,0)) for s in suites for k in ('failures','errors','skipped'))
    lines=['# 时序风险参照的解析积分夹界','',
        '原目标仍为active：没有建立超越强基线的原创理论。本轮是progress。','',
        '## 替换了什么','',
        '将旧128/256节点求积差的经验余量，替换为独立平均量/差量分区的解析概率夹界。每个区间取条件阈值极值，遗漏尾质量进入上界。',
        '精度预算统一为5e-5，最初64分区、最多4096分区；保持所有原子和每条历史的概率括号，不删除稀有模式。',
        '按相同4个固定方案、相同106条森林边和原完整故障模型重算，没有重新优化或跑物理任务。','',
        '|方案|固定森林表达式区间|5e-5预算达到|通过1%条件数值门槛|','|---|---|---|---|']
    for r in bracket['records']:
        lo,hi=r['forest_expression_bracket']
        lines.append(f"|{r['profile']}|[{lo:.9f}, {hi:.9f}]|{'是' if r['target_met'] else '否'}|{'是' if r['passed_conditional_numerical_gate'] else '否'}|")
    lines += ['','成功候选的上界约0.973707%，仍低于1%；解析积分/截断间隙约4.885e-5。',
        '两个原失败方案在4096分区上限仍未达到预定精度，结果保留为target_met=false，没有放宽预算或只报告成功者。',
        '区间下端是森林表达式的下端，不是实际碰撞概率下界。',
        '## 仍然不是形式化安全证书','',
        '当前scalar CDF使用±5e-15数值误差假设，该全域误差尚未证明；物理系数、开方、概率控制网和求和均未完全向外舍入。',
        '因此解析积分误差获得控制，不等于整个机器计算已形式化认证。参数置信失败、后续反馈及整任务风险也未由此补齐。',
        '11项本阶段测试通过；所有本轮与旧阶段合计73项回归通过，原源码和actor未变。','',
        '## 本轮新增理论护栏','',
        'robust_forest_guard_v1给出一个与现有两步执行保持动力学一致的反例：对未知增益和保持率，各项单独最大化后相减可能低估联合风险。',
        '反例有精确有理数Taylor/Mills界核验，而非只靠网格。该错误表达式并非已发表强基线，不能用它宣称胜利。',
        '四个真实H12方案各227152个源历史满足固定原子与Cauchy界，但全局常数过松，均匀增益扫描没有实际可用性证据。',
        '详细推导、强小模型参照和文献负筛查见robust_forest_guard_v1。下一项准入见NEXT_GATE_zh.md。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    true_ref=counter['parameter_consistent_reference']['union']
    lines=['# 参数一致性护栏与结构验证','',
        '本阶段不是原创理论已经成立。它排除一个不安全的简化，并保留更强的参数一致参照。','',
        '## 模型与反例','',
        '使用现有dt0.1、3子步、drag0.25、mass1的两步正力响应；增益[0.4,0.6]、保持率[0,0.15]、Gaussian标准差0.04，输入和初始缓存力逐分量均不超过1。',
        '两个正交方向的终点线性安全事件，不是新的五机器人物理实验。初始缓存力与延迟状态按协议固定。',
        '对未被任何已发表基线声称使用的表达式 sup P(A)+sup P(B)-sup P(A交B)，解析全盒界给出：',
        f"- 表达式最多{counter['analytic']['invalid_formula_uniform_upper']:.12f}；",
        f"- 某个合法固定参数下联合风险至少{counter['analytic']['actual_union_at_gain04_p015_lower']:.5f}；",
        f"- 严格低估至少{counter['analytic']['strict_underestimate_gap_at_least']:.12f}。",
        'exp正项级数、有理数π夹界及Mills不等式完成精确比较，不调用浮点CDF或求积。独立有理数子步动力学核对所有4种保持历史。',
        '完整推导见DERIVATION.md，机器可核对结果见exact_rational_proof.json。','',
        '## 不隐藏更强参照','',
        f"真实参数一致的小模型风险位于[{true_ref['grid_lower']:.9f},{true_ref['box_upper']:.9f}]；",
        f"现有支撑包络耦合森林上界为{counter['valid_coupled_support_forest_upper']:.9f}，比该强参考更松。",
        '所以不能由此宣布现有包络超越最强基线，更不能将否定一个错误实现当作研究的主贡献。','',
        '## 一个已推导、但未完成查新的结构性质','',
        '固定未来传输方案、正Gaussian刷新噪声、延迟固定、缓存区间与增益独立的当前放松模型中：零方差保持原子的增益斜率为0。',
        'Cauchy与Gaussian密度界给出不依赖最小正方差的增益灵敏度。它不覆盖σ为0、任意未来反馈或增益相关缓存先验。',
        '实际4个H12方案各227152个源保持历史全部核验，含218个源原子，原子增益斜率逐位为0。',
        '成功方案的森林两维全局灵敏度约4036与5130；其充分均匀网格半径约5.45e-9。该粗界过松，不代表任何更聪明算法都做不到。',
        '结构输出的初始字段for_5e5被更正为明确的desired_probability_gap=5e-5，数值未变，原始源码及JSON已归档。','',
        '## 已有工作不能改名','',
        '[条件化选树后加权](https://mast.queensu.ca/~fady/Conference/ctmc99.pdf)已有明确先例；',
        '[Policy Smoothing第4.1节](https://arxiv.org/html/2106.11420v3#S4.SS1)已有自适应路径级Gaussian概率迁移。',
        '这只是针对两个具体操作的负筛查，不是完整新候选的穷尽查重。PRIOR_SCREEN.md给出正文锚点和范围。',
        '6项本阶段测试通过，合计73项回归通过。没有新独立任务、控制器效能或原创性成立结论。','']
    (guard/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    status_path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(status_path,HERE/'prior_continuation_status.json')
    common=dict(original_theory=False,objective_achieved=False,new_physical_rollouts=0)
    freeze(guard,dict(**common,tests_total=6,exact_rational_guard_verified=True,
        strongest_small_reference_still_tighter=True,actual_source_histories_per_profile=227152,actual_profiles=4))
    freeze(HERE,dict(**common,tests_total=11,combined_regression_tests=count,cases=4,
        precision_targets_met=2,precision_targets_not_met_at_cap=2,conditional_numerical_passes=1,
        formal_certificate=False,legacy_sources_unchanged=len(legacy),primary_sources_unchanged=len(primary['source_sha256']),
        frozen_actors_unchanged=len(primary['actors'])))
    status=read(status_path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution']=dict(state='analytic enclosure and guard computations terminal',
        required_sessions_running=False,terminal_sessions={'82354':0},new_physical_rollouts=0)
    status['temporal_enclosure_reference_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',audit='stage_audit.json',
        successful_profile_forest_bracket=bracket['records'][0]['forest_expression_bracket'],targets_met=2,targets_missed_at_cap=2,
        scalar_cdf_uniform_error_verified=False,formal_certificate=False,combined_regression_tests=count,original_theory=False)
    status['robust_forest_guard_checkpoint']=dict(root=str(guard),report='STAGE_REPORT_zh.md',audit='stage_audit.json',
        exact_rational_counterexample=True,not_an_attack_on_published_baseline=True,
        strongest_small_reference_tighter_than_current_bound=True,actual_histories_per_profile=227152,
        original_theory=False,objective_achieved=False)
    status['next_actions']=[
        'LATEST: temporal_enclosure_reference_v1/STAGE_REPORT_zh.md: analytic integration brackets keep selected candidate below1%; full floating certificate not established',
        'LATEST: robust_forest_guard_v1/STAGE_REPORT_zh.md: exact model-matched subtraction counterexample; strongest parameter-consistent tiny reference remains tighter',
        'Next actual gate: temporal_enclosure_reference_v1/NEXT_GATE_zh.md; evaluate all gain subboxes on four unchanged actual profiles, combine by max then retain best valid bound',
        'Do not assert raw forest expression monotonicity under event inclusion or parameter subdivision; forest count can be nonmonotone',
        'Do not promote conditional tree averaging or generic adaptive Gaussian path smoothing as original theory; primary precedents recorded',
        'Fixed-atom global sensitivity proved/checked but loose: no practical algorithm superiority follows']+status.get('next_actions',[])
    status['current_candidate']['next_candidate_gate']=str(HERE/'NEXT_GATE_zh.md')
    write(status_path,status)
    print(dict(complete=True,combined_regression_tests=count,forest_bracket=bracket['records'][0]['forest_expression_bracket'],
        exact_guard_verified=True,original_theory=False,goal_status='active'),flush=True)


if __name__=='__main__':
    main()
