"""Freeze the standard nominal frontier and a causal interface preflight."""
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
from research.max_margin_capture_reference_v1.finalize import PREVIOUS

OLDER = (*PREVIOUS, 'max_margin_capture_reference_v1', 'max_margin_lift_validation_v1')


def verify():
    for name in OLDER:
        for key, expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected, key


def report(r, online, count):
    lines = ['# 标准分层代价-裕量参照', '',
        '全部是原48初始快照的离线名义计划与接口预检，没有新原生闭环、Gazebo或真机。',
        '标准epsilon-constraint/分层优化，不是原创理论或超越完整强基线。', '',
        '## 完整覆盖与比较规则', '',
        '原始H40、终端点/速度、末4零命令、故障前真实已发队列、因果点估计均不变。',
        'tier1求最大支撑裕量；tier2在预定比例的裕量下最小化原跟踪/速度/指令/变化代价。',
        '五档theta=0,.25,.5,.75,1；满裕量仅允许事前指定的1微米最优面数值余量。',
        f"全部{r['requested_cases']}个请求：{r['actual_QP_attempts']}次QP均通过完整后检；episode29的5档保留为tier1未建立。",
        f"theta0与原QP同快照匹配{r['theta0_reference_matches']}/47；共同成功集固定47组。",
        '提高margin之后重新计算screening，全部5600行原始收紧约束仍逐条后检。', '',
        '|theta|最小支撑下界均值/m|字面最小间隙均值/m|原代价均值|指令平方和均值|',
        '|---|---:|---:|---:|---:|']
    for theta, s in r['common_all_theta_summary'].items():
        m = s['metric_mean_on_accepted']
        lines.append(f"|{theta}|{m['minimum_support_margin_m']:.7g}|{m['minimum_literal_gap_m']:.7g}|{m['original_quadratic_cost']:.7g}|{m['squared_command_effort']:.7g}|")
    base = r['common_all_theta_summary']['0.0']['metric_mean_on_accepted']
    half = r['common_all_theta_summary']['0.5']['metric_mean_on_accepted']
    full = r['common_all_theta_summary']['1.0']['metric_mean_on_accepted']
    lines += ['', '## 必须修正的参照解释', '',
        '纯最大裕量LP可以停在代价很差的最优面极点，不能把那种指令投入当作',
        '“增加余量必然代价高”的证据。标准第二层优化已经大幅消除该人为弱点。',
        f"满裕量标准分层计划相对原QP：原代价均值增加{100*(full['original_quadratic_cost']/base['original_quadratic_cost']-1):.4f}%，",
        f"指令平方和均值增加{100*(full['squared_command_effort']/base['squared_command_effort']-1):.4f}%，",
        f"字面最小间隙均值增加{100*(full['minimum_literal_gap_m']/base['minimum_literal_gap_m']-1):.4f}%。",
        '这些是共同47组的均值比，不是逐组统一改善或闭环优势。',
        f"半裕量档原代价均值增加{100*(half['original_quadratic_cost']/base['original_quadratic_cost']-1):.4f}%；它在看到结果前就指定为未来原生测试档，不是调参胜者。",
        f"满裕量第二层代价不高于纯LP的组数{r['full_margin_cost_no_larger_than_pure_LP']}/47；",
        f"嵌套约束代价单调性核查{len(r['monotonic_comparisons'])}对全部通过，实际几何间隙不要求单调。", '',
        '## 因果接口预检与实时边界', '',
        '在线封装只收p/v、自己队列、原target、因果g/d和当前墙；每次重新算tier1。',
        '不能把第一快照离线保存的b_max或旧QP最优控制作为后续部署输入。',
        f"48次API调用均匹配离线结果，接受{online['accepted']}次、可直接发出的有限盒内首命令{online['usable_native_first_commands']}次；失败case29回退。",
        f"完整两层实测秒数分位{online['measured_two_tier_seconds']}，100ms超时{online['deadline100ms_misses']}/48。",
        '该API预检没有推进物理时间，也没有构成完整机器人控制栈或实时证明。',
        'frontier中的QP耗时不包括tier1，不能用它冒充完整两层调用耗时。', '',
        '## 下一步与主张边界', '',
        '按NEXT_GATE_zh.md做theta.5完整原生配对，保持原任务、队列、故障、墙和失败处理。',
        '若普通分层优化已有效，就必须作为强参照，不能新增一个名字包装同一机制。',
        '未证明原任务性能超越、完整鲁棒终端保障或原创理论，原目标仍active。',
        f'新增5项测试，累计{count}项通过，历史源码与三个actor哈希不变。', '']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    assert not (HERE/'stage_audit.json').exists()
    primary, legacy = verify_old()
    verify()
    assert read(HERE/'preflight/results.json')['passed']
    lock(HERE/'frontier'); lock(HERE/'online_preflight')
    r, online = read(HERE/'frontier/results.json'), read(HERE/'online_preflight/results.json')
    assert r['complete'] and online['complete'] and r['requested_cases']==240
    assert r['actual_QP_attempts']==235 and r['propagated_tier1_failures']==5
    assert r['monotonic_cost_checks_passed'] and online['offline_matching_cases']==48
    files = [p for name in (*OLDER, HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT/'src'))),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    tests = subprocess.run([sys.executable, '-m', 'pytest', *map(str, files), '--import-mode=importlib', '-q', '-W', 'error',
        '--junitxml', str(HERE/'pytest_results.xml')], cwd=ROOT, env=env, capture_output=True,
        text=True, encoding='utf-8', errors='replace')
    (HERE/'pytest_output.log').write_text(tests.stdout+tests.stderr, encoding='utf-8')
    assert tests.returncode==0, tests.stdout+tests.stderr
    suites = list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count = sum(int(s.attrib['tests']) for s in suites)
    assert count==289
    assert not any(int(s.attrib.get(k, 0)) for s in suites for k in ('errors', 'failures', 'skipped'))
    report(r, online, count)
    path = ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(path, HERE/'prior_continuation_status.json')
    freeze(HERE, dict(original_theory=False, objective_achieved=False, tests_total=5,
        combined_regression_tests=count, requested_cases=240, actual_QP_attempts=235, accepted_plans=r['accepted_plans'],
        offline_by_theta=r['by_theta'], native_rollouts=0, fixed_native_theta_before_frontier=.5,
        interface_accepted=online['accepted'], interface_100ms_misses=online['deadline100ms_misses'],
        full_two_tier_seconds=online['measured_two_tier_seconds'],
        legacy_sources_unchanged=len(legacy), primary_sources_unchanged=len(primary['source_sha256']),
        frozen_actors_unchanged=len(primary['actors'])))
    status = read(path)
    status.update(goal_status='active', goal_achieved=False, this_goal_turn_classification='progress',
                  previous_goal_turn_classification='progress', required_exec_sessions_running=False)
    status['active_execution'] = dict(state='standard cost-margin frontier and causal API preflight terminal',
        required_sessions_running=False, new_native_rollouts=0, accepted_QP_plans=235)
    status['cost_margin_capture_checkpoint'] = dict(root=str(HERE), report='STAGE_REPORT_zh.md',
        by_theta=r['by_theta'], theta0_reference_matches=r['theta0_reference_matches'],
        online_preflight=online['measured_two_tier_seconds'], interface_100ms_misses=online['deadline100ms_misses'],
        original_theory=False, objective_achieved=False, combined_regression_tests=count)
    status['current_candidate']['next_candidate_gate'] = str(HERE/'NEXT_GATE_zh.md')
    status['next_actions'] = [
        'Latest cost_margin_capture_reference_v1: all5 prespecified theta levels,235 QPs accepted,episode29 propagated across5 tiers; theta0 matches frozen original47/47',
        'Standard cost minimization on margin face eliminates wasteful LP energy: full-margin mean cost1.4887 vs original1.4134, squared commands30.1379 vs28.5649; no originality',
        'Causal recomputed-tier1 API matches48/48 offline cases,47 usable commands; all48 two-tier calls exceed100ms, median0.263s; no real-time/native claim',
        'Next full48 native post-completion pairing uses theta.5 fixed BEFORE frontier, unchanged queues/faults/walls, all failure and contact definitions; do_not_generate still binding']+status.get('next_actions', [])
    write(path, status)
    verify_old(); verify()
    for key, expected in read(HERE/'stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==expected, key
    print(dict(complete=True, tests=count, accepted_QP_plans=r['accepted_plans'],
               goal_status='active', original_theory=False), flush=True)


if __name__=='__main__':
    main()
