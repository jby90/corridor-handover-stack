"""Freeze ordinary stronger references and an ideal-model necessary certificate."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read, write, digest
from research.temporal_enclosure_reference_v1.finalize import lock, freeze
from research.coherent_history_reference_v1.finalize import verify_old
from research.native_prediction_attribution_v1.finalize import OLDER

PREVIOUS = (*OLDER, 'native_prediction_attribution_v1')


def verify():
    for name in PREVIOUS:
        for key, expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected, key


def report(r, exact, count):
    s = r['paired_nominal_statistics']
    lines = ['# 普通最大裕量参照和理想名义可达性核查', '',
        '本阶段全部是冻结48个初始快照上的离线名义分析，无新物理闭环、训练或actor修改。',
        '标准LP/支撑函数分离不是新理论，不宣称超越强基线。', '',
        '## 参照保持了什么', '',
        '原H40、终端位置/速度、末4零命令、真实已发队列、因果点估计、原始5600行约束。',
        '对原几何支撑下界增加公共非负裕量，普通LP最大化它；初始间隙同样计入上界。',
        '无真值g/d/held/noise优化输入，不使用旧最优解warm start，不调整目标或过滤失败。',
        '此处最大化的是固定支撑方向的共同下界，不是全局非线性几何间隙最优。', '',
        f"全部48组：{r['accepted_nominal_witnesses']}组通过独立原始约束/几何/终端检查，episode29数值报告不可行。",
        '47组原第一份QP计划也已接受，按同一快照配对；episode29完整保留，不进入47对均值。', '',
        '|47对名义计划指标|原QP|普通最大裕量LP|LP升/近似相等/降|',
        '|---|---:|---:|---|']
    for key, label in (('minimum_support_margin_m', '最小支撑下界/m'),
            ('minimum_literal_gap_m', '字面最小几何间隙/m'), ('original_quadratic_cost', '原二次代价'),
            ('squared_command_effort', '指令平方和')):
        x = s[key]
        lines.append(f"|{label}|{x['old_QP_mean']:.7g}|{x['max_margin_LP_mean']:.7g}|{x['LP_larger']}/{x['numerically_equal']}/{x['LP_smaller']}|")
    lines += ['', '支撑下界47组都改善，但字面几何间隙有5组下降，且指令平方和约增至原来的',
        f"{s['squared_command_effort']['max_margin_LP_mean']/s['squared_command_effort']['old_QP_mean']:.3f}倍。",
        '这是标准优化目标之间的权衡，不是全面支配。最大裕量LP会选择大量边界指令，',
        '不能据此刻意设置一个不顾能耗的弱参照；后续应采用普通分层/多目标参照。', '',
        'episode26同一初始快照存在名义最小间隙约3.896cm的见证，但它不是实际执行轨迹，',
        '不能与先前原生1.058mm的不同执行轨迹直接混作闭环改善百分比。', '',
        '## episode29：精确但有限的解释', '',
        '另外在全部480个机器人-坐标初始条件上，用有理数计算标准2D终端zonotope支撑函数。',
        f"排除的episode为{exact['excluded_ideal_nominal_episodes']}，排除的标量条件数{exact['excluded_scalar_cases']}。",
        '唯一排除是episode29、机器人4、x轴。对于终端增量z=(位置增量,速度增量)，',
        '取分离法向(1,-461/810)，该理想名义模型所有允许命令的投影最多约0.2809483868，',
        '而指定终端点投影约0.2906010267，严格正差约0.0096526399（混合投影单位）。',
        '完整有理数不等式保存在reachability_audit/results.json，不依赖浮点求解器status。',
        f"有理递推与浮点直接递推/消元模型数值一致性最大差{exact['maximum_floating_consistency_error']:.6g}。",
        '但没有机器浮点向外舍入传递证明，因此证书只覆盖理想有理系数、当时因果点估计、',
        '原队列和固定H40的标量名义模型；不是对真实增益/保持噪声或VMAS任务的不可能性证明。',
        '其他479个未被排除的标量条件也不自动证明完整耦合几何可行。', '',
        '## 对创新探索的约束', '',
        '当前发现是参照目标权衡及一个受限终端要求的名义可达边界，不是新理论缺口。',
        '标准分层MPC、可行参考、人工参考和预测时域适配均需先作强参照，再判断新增内容。',
        '没有新闭环效果、鲁棒终端保障、原任务优势或原创定理；原目标仍active。',
        f'新增5项测试，累计{count}项回归通过；历史源码和三个actor哈希不变。', '']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    assert not (HERE/'stage_audit.json').exists()
    primary, legacy = verify_old()
    verify()
    lock(HERE/'witnesses')
    lock(HERE/'reachability_audit')
    r, exact = read(HERE/'witnesses/results.json'), read(HERE/'reachability_audit/results.json')
    assert r['complete'] and exact['complete'] and r['episodes']==48 and exact['scalar_cases']==480
    files = [p for name in (*PREVIOUS, HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT/'src'))),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    tests = subprocess.run([sys.executable, '-m', 'pytest', *map(str, files), '--import-mode=importlib',
        '-q', '-W', 'error', '--junitxml', str(HERE/'pytest_results.xml')], cwd=ROOT, env=env,
        capture_output=True, text=True, encoding='utf-8', errors='replace')
    (HERE/'pytest_output.log').write_text(tests.stdout+tests.stderr, encoding='utf-8')
    assert tests.returncode==0, tests.stdout+tests.stderr
    suites = list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count = sum(int(s.attrib['tests']) for s in suites)
    assert count==284
    assert not any(int(s.attrib.get(k, 0)) for s in suites for k in ('failures', 'errors', 'skipped'))
    report(r, exact, count)
    path = ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(path, HERE/'prior_continuation_status.json')
    freeze(HERE, dict(original_theory=False, objective_achieved=False, tests_total=5,
        combined_regression_tests=count, native_rollouts=0, standard_reference=True, snapshot_cases=48,
        accepted_nominal_witnesses=r['accepted_nominal_witnesses'], paired_nominal_statistics=r['paired_nominal_statistics'],
        exact_scalar_cases=480, excluded_ideal_nominal_episodes=exact['excluded_ideal_nominal_episodes'],
        closed_loop_superiority_proven=False, robust_certificate=False,
        legacy_sources_unchanged=len(legacy), primary_sources_unchanged=len(primary['source_sha256']),
        frozen_actors_unchanged=len(primary['actors'])))
    status = read(path)
    status.update(goal_status='active', goal_achieved=False, this_goal_turn_classification='progress',
                  previous_goal_turn_classification='progress', required_exec_sessions_running=False)
    status['active_execution'] = dict(state='ordinary max-margin reference and ideal-model separation terminal',
        required_sessions_running=False, new_native_rollouts=0, snapshot_cases=48)
    status['max_margin_capture_checkpoint'] = dict(root=str(HERE), report='STAGE_REPORT_zh.md',
        accepted_nominal_witnesses=r['accepted_nominal_witnesses'], paired_nominal_statistics=r['paired_nominal_statistics'],
        excluded_ideal_nominal_episodes=exact['excluded_ideal_nominal_episodes'],
        original_theory=False, objective_achieved=False, combined_regression_tests=count)
    status['current_candidate']['next_candidate_gate'] = str(HERE/'NEXT_GATE_zh.md')
    status['next_actions'] = [
        'Latest max_margin_capture_reference_v1: all48 first snapshots,47 accepted independent nominal LP witnesses,episode29 numerical infeasible; no new native rollout',
        '47 support margins improve, true literal minimum41 improve1 tie5 worsen; mean squared commands28.56 to336.90 and original cost1.41 to24.78: no Pareto dominance or new theory',
        'All480 ideal rational scalar reachability cases checked; onlyepisode29 robot4x excluded by exact normal(1,-461/810), strict support gap0.00965; not native impossibility or formal floating transfer',
        'Next strong standard multiobjective/lexicographic feasible-reference MPC, honest cost-margin constraints and matched native rollout protocol; do_not_generate remains binding until genuinely new theorem-level obstruction']+status.get('next_actions', [])
    write(path, status)
    verify_old()
    verify()
    for key, expected in read(HERE/'stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==expected, key
    print(dict(complete=True, tests=count, nominal_witnesses=r['accepted_nominal_witnesses'],
               ideal_exclusions=exact['excluded_ideal_nominal_episodes'], goal_status='active', original_theory=False), flush=True)


if __name__=='__main__':
    main()
