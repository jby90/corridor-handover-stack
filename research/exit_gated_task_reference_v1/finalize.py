"""Verify and freeze both predeclared arms without promoting a theory claim."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report(result, verified):
    rows = [('raw_full', result['raw'])] + list(result['arms'].items())
    lines = [
        '# 几何出口门控：两种普通任务恢复代价的完整配对结果', '',
        '## 问题与方法边界', '',
        '此前未门控的任务终端代价在原48场景上更慢，并增加接触。本轮只检验一个普通的解释：',
        '把精确任务模板的终端代价推迟到全部机器人当前几何上出通道之后，是否能改善任务恢复。',
        '两种损失形式在运行前固定，权重不调参；原actor、MPPI、执行故障、墙体和验收条件不变。',
        '开关每帧重算，不锁存；这是几何谓词，不是安全或活性证书。', '',
        '## 完整结果', '',
        '| 方法 | 完成 | native接触帧/场景 | literal重叠帧 | 平均完成帧 | B中心达标但形状未达标帧 |',
        '|---|---:|---:|---:|---:|---:|'
    ]
    for name, cell in rows:
        m = cell['metrics']
        lines.append(f"| {name} | {m['completed']}/48 | "
            f"{m['native_contact_frames']}/{m['native_contact_episodes']} | "
            f"{m['literal_overlap_frames']} | {m['mean_first_arrival_capped_frames']:.6f} | "
            f"{cell['stages']['by_stage']['1']['goal_ready_shape_not']} |")
    lines += ['', '未完成任务按600帧计，不丢弃失败。下表差值为新方法减原强参照，负值表示更快。', '',
        '| 方法 | 平均差/帧 | 中位差/帧 | 更快/相同/更慢 | 去掉任一场景后平均差范围 |',
        '|---|---:|---:|---:|---:|']
    for name, d in result['paired_arrival_deltas'].items():
        loo = d['leave_one_out_mean']
        lines.append(f"| {name} | {d['mean']:.6f} | {d['median']:.3f} | "
            f"{d['faster']}/{d['same']}/{d['slower']} | [{min(loo):.6f}, {max(loo):.6f}] |")
    lines += ['', '## 阶段与触发范围', '',
        '| 方法 | A平均帧 | B平均帧 | C平均帧 |',
        '|---|---:|---:|---:|']
    for name, cell in rows:
        duration = [cell['stages']['by_stage'][str(s)]['frames'] / 48 for s in range(3)]
        lines.append('| ' + name + ' | ' + ' | '.join(f'{v:.6f}' for v in duration) + ' |')
    for name, gate in result['gate_info'].items():
        lines += ['', f"{name}：任务活跃期共{gate['active_open_scene_frames']}个开关开放帧，"
            f"{gate['active_openings']}次开启、{gate['active_closings']}次关闭。"
            '48场景首次开启之前的原生轨迹、动作、参考优化记录均逐字节一致；'
            '开启之后即使重新关闭，也不要求回到旧轨迹。']
    lines += ['', '## 证据能支持什么', '',
        '这是同一批已用于探索的48场景上的两项预先声明的普通机制对照，不能作为独立确认。',
        '即使平均更快，也不能单凭这次结果认定有理论创新、稳定超越、泛化优势或硬安全保证。',
        '若只改善B等待但总体变慢，说明局部指标改善不足以证明完整任务改进；',
        '若门控仍增加接触，只能否定这两个具体实现，不能否定所有任务感知控制器。',
        '并发进程共享CPU，运行时间只描述本次计算开销，不作匹配时延的优越性比较。', '',
        '## 核验与下一步', '',
        '两张RTX4090分别完成600次控制器根调用，共1200次；两个版本共享同48配对场景，',
        '不是96个独立试验。验收事件已独立重建，物理故障序列和实际墙体完全配对，',
        '开关由保存的当前几何独立重建；禁用开关和混合行的CUDA逐字节身份测试已通过。',
        f'最终11项独立测试通过，{verified}个既有冻结文件哈希复核未变。',
        '完整逐场景变化、开关帧、前缀核验和运行时间见evaluation.json，原始数据不删除。',
        '后续保留原任务，重新研究不可逆通过顺序与下游恢复的决策结构；必须先排查已有',
        '最短时间指派、调度、协调空间与鲁棒MPC，不把排序或增加一个代价项称为理论原创。',
        '研究目标仍未完成。'
    ]
    return '\n'.join(lines) + '\n'


def main():
    if (HERE / 'inventory.json').exists():
        raise FileExistsError('Already frozen')
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8',
        PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT / 'src'), str(ROOT / 'third_party/VMAS'))))
    test = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'pytest', '-q',
        str(HERE / 'test_gate.py'), str(HERE / 'test_evaluation.py')], cwd=ROOT,
        env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    (HERE / 'pytest_final.log').write_text(test.stdout + test.stderr, encoding='utf-8')
    print(test.stdout + test.stderr, flush=True)
    if test.returncode:
        raise SystemExit(test.returncode)
    verified = 0
    for name in ('decision_regression_gate_v1', 'causal_model_mission_v1', 'causal_model_adapter_v1',
                 'native_theory_prior_audit_v1', 'contact_inverse_reference_gate_v1',
                 'native_decision_bottleneck_v1', 'passage_body_boundary_v1',
                 'task_terminal_reference_v1', 'passage_order_audit_v1'):
        hashes = json.loads((ROOT / 'research' / name / 'inventory.json').read_text(encoding='utf-8'))['hashes']
        for path, expected in hashes.items():
            assert sha(ROOT / path) == expected, path
        verified += len(hashes)
    for device in (0, 1):
        preflight = json.loads((HERE / f'preflight_gpu{device}.json').read_text(encoding='utf-8'))
        assert preflight['passed']
        for path, expected in preflight['own_source_sha256'].items():
            assert sha(ROOT / path) == expected, path
        assert sha(HERE / 'PROTOCOL.md') == preflight['protocol_sha256']
    result = json.loads((HERE / 'evaluation.json').read_text(encoding='utf-8'))
    assert result['complete'] and result['exact_exogenous_and_wall_pairing']
    assert not result['original_theory'] and not result['independent_confirmation']
    (HERE / 'STAGE_REPORT_zh.md').write_text(report(result, verified), encoding='utf-8')
    now = datetime.now(timezone.utc).isoformat()
    dump(HERE / 'stage_audit.json', dict(complete=True, ended=now, tests_passed=11,
        prior_frozen_files_verified=verified, original_theory=False,
        independent_superiority=False, goal_achieved=False))
    dump(HERE / 'inventory.json', dict(ended=now, hashes={p.relative_to(ROOT).as_posix(): sha(p)
        for p in sorted(HERE.rglob('*')) if p.is_file() and p.name not in
        ('inventory.json', 'continuation.json') and '__pycache__' not in p.parts}))
    checkpoint = dict(root=str(HERE), state='both_fixed_native_arms_evaluated_frozen',
        tool_session_id=None, agent_id=None, required_sessions_running=False,
        original_theory=False, independent_superiority=False, goal_achieved=False)
    dump(HERE / 'continuation.json', checkpoint)
    path = ROOT / 'research/intervention_opportunity_v1/continuation_status.json'
    state = json.loads(path.read_text(encoding='utf-8'))
    state.update(goal_status='active', goal_achieved=False, original_theory=False,
        previous_goal_turn_classification='progress', this_goal_turn_classification='progress',
        required_exec_sessions_running=False)
    state['exit_gated_task_reference_checkpoint'] = checkpoint
    state['active_execution'] = checkpoint
    state['next_actions'] = [
        'Read the frozen two-arm evaluation and stage report; do not promote ordinary gating to theory',
        'Retain original task and reconstruct theory/method, not residual tuning',
        'Continue new passage-order-recovery IdeaSpark run using its navigator and current actual handles',
        'Confront minimum-time assignment, scheduling, coordination-space and robust control before claiming a new structure',
        'Any candidate still needs an implementable separation and independent full-task superiority']
    dump(path, state)
    print(dict(frozen=True, tests=11, prior_frozen_files_verified=verified, goal_achieved=False))


if __name__ == '__main__':
    main()
