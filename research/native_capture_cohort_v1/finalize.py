"""Freeze the full descriptive cohort without promoting standard MPC to novelty."""
import os
from pathlib import Path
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
from research.adaptive_support_reference_v1.finalize import OLDER

PREVIOUS = (*OLDER, 'adaptive_support_reference_v1', 'public_switching_diagnostic_v1',
    'five_robot_terminal_interface_v1', 'completion_tail_audit_v1', 'finite_iterate_terminal_reference_v1',
    'causal_age_state_reference_v1', 'interval_mixture_cs_reference_v1', 'reference_capture_diagnostic_v1',
    'nominal_dynamic_capture_reference_v1', 'qp_capture_equivalence_reference_v1',
    'condensed_capture_reference_v1', 'polished_capture_reference_v1', 'piqp_capture_reference_v1',
    'native_capture_interface_v1')


def verify_previous():
    for name in PREVIOUS:
        for key, expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected, key


def report(r, run, count):
    s = r['window_summary']
    lines = ['# 完整48组原生终点捕获队列', '',
        '这是已消费开发场景上的描述性扩展，不是新独立确认队列。',
        'VMAS原生物理、冻结actor22使用GPU；不是Gazebo或真机。',
        '每组在首次完成原访问任务后介入40帧，其后恢复原控制。', '',
        '## 配对与覆盖', '',
        '48组干预前任务/执行/原生子步前缀逐位一致；全长外生故障和动态墙逐位一致。',
        '原访问任务首次完成时刻一致；瞬时complete标记并非锁存量，其后允许因运动变化。',
        '首次评价误把该标记视为锁存量而失败，保留原评价和源码；修正语义后未重跑物理。',
        '不能把新的停车子任务表现或瞬时条件驻留当作原任务成功率提升。',
        f"共{r['attempts']}次求解，应用{r['applied']}次，fallback {r['fallbacks']}次。",
        '目标固定为每组介入时原waypoint+assigned slots，命令通过原队列/增益/保持/噪声通道。',
        '优化仅读取现有因果estimated接口、自己已发命令、实测位置速度和当前墙体。', '',
        '## 主窗口：48组均值', '',
        '|指标|原冻结控制|标准名义MPC接入|较低/相等/较高组数|',
        '|---|---:|---:|---|']
    labels = dict(terminal_max_target_error_m='终点最大目标误差/m',
        terminal_max_speed_mps='终点最大速度/(m/s)', terminal_pair_distance_rmse_m='终点对间距RMSE/m',
        minimum_literal_gap_m='最小字面间隙/m（越大越好）',
        native_contact_frames='原生接触帧/组', literal_overlap_frames='字面重叠帧/组')
    for key, label in labels.items():
        x = s[key]
        lines.append(f"|{label}|{x['identity_mean']:.7g}|{x['capture_mean']:.7g}|{x['capture_lower_count']}/{x['capture_equal_count']}/{x['capture_higher_count']}|")
    lines += ['', f"终点误差与最大速度同时改善{r['simultaneous_error_and_speed_improvement']}/48组。",
        '全部逐组结果和描述性配对bootstrap区间见evaluation_retry2/results.json。',
        'bootstrap单位是同一actor下的开发场景，不是独立训练种子；不做确认性显著性宣传。', '',
        '## 求解与模型边界', '',
        f"100ms超时{r['deadline100ms_misses']}/{r['attempts']}次。每队callback秒数分位：{r['callback_seconds_quantiles']}。",
        f"整个600帧重放实测耗时{run['elapsed_seconds']:.3f}s。",
        '这是理想同步离线执行，物理暂停等待求解；不能据此声称10Hz在线可靠。',
        '名义预测假设未来无保持/噪声且墙体冻结，实际原生通道和墙继续运行。',
        '保存的逐步预测偏差和g/d真实误差仅是事后诊断，不是控制器可访问输入。',
        '所有拒绝、命令约束检查、原始候选计划均保留，不丢弃失败帧。', '',
        '29/48组最小几何间隙下降，最低单组仅约1.06mm；零接触不等于裕量改善。',
        '4次拒绝均为episode29开头的迭代上限结果，候选命令越盒；不证明QP严格不可行。',
        '详见POSTHOC_FAILURE_AUDIT.md，不以失败日志作未经识别的因果结论。', '',
        '## 完整尾段', '',
        '全尾段和退出介入后的尾段均按协议统计至第599帧，逐组保留不同分母。',
        '退出后恢复actor，继续运动不等于停车控制器失效，也不构成永久停稳证明。']
    for label, scores in (('全尾段', r['full_tail_summary']), ('退出后', r['post_release_summary'])):
        x, y = scores['native_contact_frames'], scores['literal_overlap_frames']
        lines.append(f"- {label}原生接触总帧：{48*x['identity_mean']:g}→{48*x['capture_mean']:g}；字面重叠总帧：{48*y['identity_mean']:g}→{48*y['capture_mean']:g}。")
    lines += ['', '## 对研究主张的约束', '',
        '标准名义MPC的结果是参照能力，不是我们独创的方法；与未被训练为永久停车的',
        '访问策略相比改善停稳，不能单独构成超越强基线。当前仍无完整鲁棒PSF、',
        '递归可行性、完整五机器人终端RPI或原创理论成立的证据。',
        '接触和停稳必须分开报告；若双方接触为零，则没有碰撞优势可宣称。',
        f"瞬时complete全长差异{sum(x['changed_flags'] for x in r['posthoc_completion_semantics_diagnostics'])}帧；其分窗口驻留统计仅作事后语义诊断。",
        f'累计{count}项回归测试通过，历史源码与三个actor哈希不变。',
        '原目标仍active，下一步准入条件见NEXT_GATE_zh.md。', '']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    assert not (HERE/'stage_audit.json').exists()
    primary, legacy = verify_old()
    verify_previous()
    assert read(HERE/'preflight/results.json')['passed']
    lock(HERE/'native_run')
    lock(HERE/'evaluation')
    lock(HERE/'evaluation_retry2')
    run, r = read(HERE/'native_run/results.json'), read(HERE/'evaluation_retry2/results.json')
    assert run['complete'] and r['complete'] and r['episodes']==48 and r['attempts']==1920
    assert r['all_preintervention_prefixes_exact'] and r['all_exogenous_faults_and_walls_exact']
    assert r['first_arrival_exact']
    files = [p for name in (*PREVIOUS, HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT/'src'))),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    tests = subprocess.run([sys.executable, '-m', 'pytest', *map(str, files), '--import-mode=importlib',
        '-q', '-W', 'error', '--junitxml', str(HERE/'pytest_results.xml')], cwd=ROOT,
        env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    (HERE/'pytest_output.log').write_text(tests.stdout+tests.stderr, encoding='utf-8')
    assert tests.returncode==0, tests.stdout+tests.stderr
    suites = list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count = sum(int(s.attrib['tests']) for s in suites)
    assert count==275
    assert not any(int(s.attrib.get(k, 0)) for s in suites for k in ('errors', 'failures', 'skipped'))
    report(r, run, count)
    path = ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(path, HERE/'prior_continuation_status.json')
    freeze(HERE, dict(original_theory=False, objective_achieved=False, tests_total=8,
        combined_regression_tests=count, existing_scene_replays=48, native_intervened_episodes=48,
        attempts=r['attempts'], applied=r['applied'], fallbacks=r['fallbacks'],
        deadline100ms_misses=r['deadline100ms_misses'], window_summary=r['window_summary'],
        all_preintervention_prefixes_exact=True, all_exogenous_faults_and_walls_exact=True,
        non_real_time=True, independent_efficacy_cohort=False, complete_PSF=False,
        legacy_sources_unchanged=len(legacy), primary_sources_unchanged=len(primary['source_sha256']),
        frozen_actors_unchanged=len(primary['actors'])))
    status = read(path)
    status.update(goal_status='active', goal_achieved=False, this_goal_turn_classification='progress',
                  previous_goal_turn_classification='progress', required_exec_sessions_running=False)
    status['active_execution'] = dict(state='complete corresponding native capture cohort terminal',
        required_sessions_running=False, native_intervened_episodes=48, new_full_mission_controller_evaluations=0)
    status['native_capture_cohort_checkpoint'] = dict(root=str(HERE), report='STAGE_REPORT_zh.md',
        attempts=r['attempts'], applied=r['applied'], fallbacks=r['fallbacks'],
        deadline100ms_misses=r['deadline100ms_misses'], window_summary=r['window_summary'],
        all_preintervention_prefixes_exact=True, all_exogenous_faults_and_walls_exact=True,
        non_real_time=True, independent_efficacy_confirmation=False, original_theory=False,
        objective_achieved=False, combined_regression_tests=count)
    status['current_candidate']['next_candidate_gate'] = str(HERE/'NEXT_GATE_zh.md')
    status['next_actions'] = [
        'Latest native_capture_cohort_v1: full48 fixed first40 post-completion native intervention windows, 1920 attempts; read all paired outcomes and failures',
        'Standard nominal MPC is a reference, not originality or whole-task superiority; causal estimated inputs, unchanged queue/faults/walls, GPU actor22',
        'NON-REAL-TIME VMAS, not Gazebo or independent efficacy confirmation; 100ms misses preserved; do not restart unbounded solver tuning',
        'Follow NEXT_GATE_zh.md: examine all actual deterioration/rejections and formulate a falsifiable theoretical gap against complete standard robust references before new claims']+status.get('next_actions', [])
    write(path, status)
    verify_old()
    verify_previous()
    for key, expected in read(HERE/'stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==expected, key
    print(dict(complete=True, tests=count, applied=r['applied'], fallbacks=r['fallbacks'],
               original_theory=False, goal_status='active'), flush=True)


if __name__=='__main__':
    main()
