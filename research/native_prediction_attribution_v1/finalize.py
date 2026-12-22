"""Freeze attribution evidence and corrected scope, without a novelty claim."""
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
from research.native_capture_cohort_v1.finalize import PREVIOUS

OLDER = (*PREVIOUS, 'native_capture_cohort_v1')


def verify():
    for name in OLDER:
        for key, expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected, key


def report(r, c, count):
    worst = c['smallest_native_gap_case']
    s = r['vector_norm_summaries']
    lines = ['# 原生预测偏差与最小间隙机制核查', '',
        '本轮只读取冻结完整48组数据，没有新控制器、物理重放、训练或参数调整。',
        '属于事后诊断，不能据此宣布因果识别、原创理论或闭环强基线优势。', '',
        '## 改变下一步判断的事实', '',
        f"- 全{r['events']}个发出命令（含4次fallback）的原生信道重建误差为{r['maximum_channel_reconstruction_error']:.3g}。",
        f"- 已应用{r['applied_plans_audited']}个完整计划，预测区间内发生墙位姿变化的计划数{r['accepted_plans_with_changing_walls']}。",
        f"- 全48组从介入至599帧的尾段，墙位姿变化的组数{c['teams_with_any_tail_wall_motion']}。",
        '- 因而不能用动态墙遗漏解释本次终点接管的间隙变化。原环境确有动态阶段，但这批捕获片段已处于静止阶段。',
        f"- 48组实际窗口最小间隙中，机器人对{c['teams_with_pair_minimum']}组、机器人与墙{c['teams_with_wall_minimum']}组。",
        f"- 固定终端目标在完整已记录墙体尾段中发生几何重叠的组数{r['fixed_targets_with_any_recorded_overlap']}。",
        '  这不是鲁棒可达性或不变性证明，只排除已记录墙序列下的静态目标重叠。', '',
        '## 最小间隙不是本例执行误差压缩造成', '',
        f"最小值在episode{worst['episode']}、物理frame{worst['frame']}、{worst['geometry_pair']}、{worst['node']}子步后：",
        f"- 保存计划同位置/同约束预测间隙：{1000*worst['saved_plan_same_node_gap_m']:.6f}mm；",
        f"- 实际原生间隙：{1000*worst['actual_gap_m']:.6f}mm；",
        f"- 实际反而增加：{1000*worst['signed_gap_shift_m']:.6f}mm。",
        '原优化允许的名义间隙为1mm（机器人中心间距约束0.141m、半径各0.07m）。',
        '因此该最险点的计划本身就在约束边界附近，不能说是模型原本留足余量、',
        '然后被未建模故障大幅压缩。其他时刻/场景仍可能有执行误差，不作普遍否定。',
        f"全48个各自最小值节点，最大同节点名义/实际间隙差为{1000*c['maximum_same_node_signed_gap_shift_m']:.6f}mm。", '',
        '## 力误差与运动误差的核对', '',
        '按延迟、增益、噪声、float32算术、保持、限幅顺序作精确向量恒等分解。',
        '顺序是定义的一部分，不是唯一因果归因；各项范数不能相加当作贡献百分比。',
        f"向量恒等式最大残差{r['maximum_ordered_force_identity_residual']:.3g}，运动分解残差{r['maximum_affine_motion_identity_residual']:.3g}。",
        '利用实际delivered力重建自由积分，再与原生位置/速度比较：',
        f"- 机器人帧最大位置残差{1e6*s['native_position_residual']['quantiles']['max']:.6f}微米；",
        f"- 最大速度残差{s['native_velocity_residual']['quantiles']['max']:.6g}m/s。",
        '这仅是该VMAS捕获数据与其自由积分的一致性，不外推到Gazebo、真实机器人或接触场景。',
        f"实际发力相对因果名义发力的机器人帧平均范数{s['force_error']['mean']:.6g}、最大{s['force_error']['quantiles']['max']:.6g}。",
        f"对应下一步位置预测误差平均{1000*s['position_error']['mean']:.6g}mm、最大{1000*s['position_error']['quantiles']['max']:.6g}mm。",
        '保持/非保持分组原始分布在audit/results.json；两组混合了不同机器人状态，不能据此作因果比较。', '',
        '## 研究决定', '',
        '这批证据更支持先检查标准优化目标的几何裕量权衡，而不是宣称发现新动力学难题。',
        '下一步是普通最大裕量参照的同条件可行轨迹核查；若它解决问题，就承认现有技术足够。',
        '未建立相对标准鲁棒MPC/PSF的新命题，原idea-spark终止结论没有被这些数据解除。',
        '下一准入见NEXT_GATE_zh.md，原目标仍active。', '',
        f'新增4项恒等式/队列/几何映射测试，累计{count}项通过；历史源码和三个actor哈希不变。', '']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines), encoding='utf-8')


def main():
    assert not (HERE/'stage_audit.json').exists()
    primary, legacy = verify_old()
    verify()
    lock(HERE/'audit')
    lock(HERE/'closest_node_audit')
    r, c = read(HERE/'audit/results.json'), read(HERE/'closest_node_audit/results.json')
    assert r['complete'] and c['complete'] and r['events']==1920 and r['applied_plans_audited']==1916
    assert c['exact_lipschitz_checks_passed']==48
    claim_paths = ['research/condensed_capture_reference_v1/condense.py', 'research/condensed_capture_reference_v1/solver.py']
    write(HERE/'claim_source_lock.json', {key:digest(ROOT/key) for key in claim_paths})
    files = [p for name in (*OLDER, HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT/'src'))),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    tests = subprocess.run([sys.executable, '-m', 'pytest', *map(str, files), '--import-mode=importlib',
        '-q', '-W', 'error', '--junitxml', str(HERE/'pytest_results.xml')], cwd=ROOT, env=env,
        capture_output=True, text=True, encoding='utf-8', errors='replace')
    (HERE/'pytest_output.log').write_text(tests.stdout+tests.stderr, encoding='utf-8')
    assert tests.returncode==0, tests.stdout+tests.stderr
    suites = list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count = sum(int(s.attrib['tests']) for s in suites)
    assert count==279
    assert not any(int(s.attrib.get(k, 0)) for s in suites for k in ('failures', 'errors', 'skipped'))
    report(r, c, count)
    path = ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(path, HERE/'prior_continuation_status.json')
    freeze(HERE, dict(original_theory=False, objective_achieved=False, tests_total=4,
        combined_regression_tests=count, native_rollouts=0, new_controller=False, events_audited=r['events'],
        plans_audited=r['applied_plans_audited'], full_tail_wall_motion_teams=c['teams_with_any_tail_wall_motion'],
        pair_minimum_teams=c['teams_with_pair_minimum'], worst_same_node=c['smallest_native_gap_case'],
        maximum_native_position_residual_m=r['vector_norm_summaries']['native_position_residual']['quantiles']['max'],
        causal_attribution_proven=False, legacy_sources_unchanged=len(legacy),
        primary_sources_unchanged=len(primary['source_sha256']), frozen_actors_unchanged=len(primary['actors'])))
    status = read(path)
    status.update(goal_status='active', goal_achieved=False, this_goal_turn_classification='progress',
                  previous_goal_turn_classification='progress', required_exec_sessions_running=False)
    status['active_execution'] = dict(state='full native capture attribution audit terminal',
        required_sessions_running=False, new_native_rollouts=0, events_audited=1920)
    status['native_prediction_attribution_checkpoint'] = dict(root=str(HERE), report='STAGE_REPORT_zh.md',
        events_audited=1920, full_tail_wall_motion_teams=c['teams_with_any_tail_wall_motion'],
        pair_minimum_teams=c['teams_with_pair_minimum'], worst_same_node=c['smallest_native_gap_case'],
        original_theory=False, objective_achieved=False, combined_regression_tests=count)
    status['current_candidate']['next_candidate_gate'] = str(HERE/'NEXT_GATE_zh.md')
    status['next_actions'] = [
        'Latest native_prediction_attribution_v1: all1920 channel reconstructions exact; all48 capture tails have STATIC walls; all48 actual minimum gaps are robot pairs',
        'Worst actual gap1.0583mm versus saved nominal same-node1.0173mm: no demonstrated uncertainty-induced erosion at that node; nominal objective permits1mm margin',
        'Do NOT explain this capture cohort by dynamic-wall prediction omissions or unknown native contact forces; no new novelty gap established',
        'Next prespecify standard max-min-clearance reference with sameH40 terminal, causal inputs and retained queue; first full48 offline witnesses, then any matched native controller assessment; do_not_generate remains binding']+status.get('next_actions', [])
    write(path, status)
    verify_old()
    verify()
    for key, expected in read(HERE/'stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==expected, key
    print(dict(complete=True, tests=count, wall_motion_teams=c['teams_with_any_tail_wall_motion'],
               pair_minimum_teams=c['teams_with_pair_minimum'], goal_status='active', original_theory=False), flush=True)


if __name__=='__main__':
    main()
