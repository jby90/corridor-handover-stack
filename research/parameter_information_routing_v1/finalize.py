import numpy as np
import torch

from research.parameter_information_routing_v1.common import HERE, JOBS, FACTORS, verify, verify_gate, read, write
from research.parameter_information_routing_v1.audit import routing_audit
from research.cold_start_parameter_information_v1.audit import original_acceptance, physical_law
from research.mission_clearance_reference_v1.metrics import evaluate
from research.strong_reference_seed_transfer_v1.analysis.evaluate import compare_tapes
from research.probabilistic_hold_reference_v1.run import load
from research.stopped_event_checkpoint_v1.seal import tests, seal


if __name__ == '__main__':
    torch.set_num_threads(1)
    verify()
    verify_gate()
    tests(HERE/'tests.xml', 10)
    arms, completed = {}, {}
    for name in JOBS:
        folder = HERE/'runs'/name
        run = read(folder/'result.json')
        if not run['complete']:
            arms[name] = dict(complete=False, worker_abort_NOT_observed600frame_task_failure=True, result=run)
            continue
        current = evaluate(folder/'native_run/strongest_arm')
        metrics, task, execution, walls = current
        original_acceptance(task)
        physical_law(task, execution, walls, load(folder/'native_run/strongest_arm/native_substeps.npz'))
        checked = routing_audit(folder, FACTORS[name], execution, load)
        phases = []
        for ep in range(6):
            arrivals = []
            for s in range(3):
                hit = np.flatnonzero(task['reached'][ep] & (task['stage_before'][ep] == s))
                arrivals.append(None if not len(hit) else int(hit[0]+1))
            phases.append(arrivals)
        arms[name] = dict(complete=True, metrics=metrics, first_A_B_C=phases,
            routing_audit=checked, original_task_and_physics_exact=True,
            conditional_CMR_branch_work=read(folder/'CMR_branch_work.json'), elapsed_seconds=run['elapsed_seconds'],
            privileged=name != 'neither', NOT_fair_method_comparison=True)
        completed[name] = current
    for name, data in completed.items():
        compare_tapes(data, completed['neither'])
    contrasts = {}
    if len(completed) == 4:
        values = {name: np.array([r['first_arrival_capped_frames'] for r in data[0]['per_episode']])
                  for name, data in completed.items()}
        deltas = dict(upstream_at_estimated_predictor=values['upstream']-values['neither'],
            predictor_at_estimated_upstream=values['predictor']-values['neither'],
            upstream_at_informed_predictor=values['both']-values['predictor'],
            predictor_at_informed_upstream=values['both']-values['upstream'],
            interaction=values['both']-values['upstream']-values['predictor']+values['neither'],
            combined=values['both']-values['neither'])
        contrasts = {k: dict(per_scene=v.tolist(), mean=float(v.mean()), lower_count=int((v < 0).sum()),
                             tied_count=int((v == 0).sum()), higher_count=int((v > 0).sum())) for k, v in deltas.items()}
    result = dict(complete=len(completed) == 4, arms=arms, contrasts=contrasts,
        actual_scene_clusters=6, all_consumed_development=True, new_training=0,
        root_core_MPC_calls_if_all_complete=2400, completed_full_task_reruns=6*len(completed),
        new_independent_full_missions=0, intervention_information_NOT_fair_superiority=True,
        original_theory=False, independent_superiority=False, goal_achieved=False, goal_status='active',
        previous_goal_turn_classification='progress', this_goal_turn_classification='progress',
        required_exec_sessions_running=False, required_agents_running=False)
    write(HERE/'evaluation.json', result)
    lines = []
    for name, value in arms.items():
        if not value['complete']:
            lines.append(f'| {name} | aborted | n/a | n/a | n/a |')
            continue
        m = value['metrics']
        lines.append(f"| {name} | {m['mean_first_arrival_capped_frames']:.6f} | {m['native_contact_free_completions']}/6 | {m['native_contact_frames']} | {m['minimum_padded_gap_m']:.9f} |")
    effects = '\n'.join(f"- {k}: {v['per_scene']}, mean={v['mean']:.6f} frames" for k, v in contrasts.items())
    report = '''# 上游与执行预测的完整任务信息分解

原任务、actor、物理、噪声、求解预算和600帧范围均保留。先精确复现旧估计
组与旧全程知情组的实际控制/模型/物理结果，再放行两个混合组。上游参数
读取与外层Mppi读取分开标记，外层入口总是原估计；只有M因素在共享预测
更新后获得当前真实参数，阻止上游知情暗中流入预测器。10项测试通过。

U包括上游当前增益/延迟及延迟管参数可用性；M包括MPC/Cpreview/最终QP
当前增益/延迟及角色对应的保持概率/噪声尺度。是联合信息因素，不是单个
参数的效应。假想CMR沿用原估计逻辑，缓存与未来扰动/墙体不提供给控制器。

| 组别 | 平均首次C帧数 | 无原生接触完成 | 原生接触帧 | 最小padded gap/m |
|---|---:|---:|---:|---:|
'''+ '\n'.join(lines)+'''

## 配对因素对比

'''+effects+'''

负值表示更少帧，但必须同时看完成、碰撞和间隙。只有6个已使用场景簇，
不做显著性/总体优势推断。除neither外均存在额外当前参数信息，不能称作
公平方法超越、最优上界或公开信息可实现的策略。根核心预算相同也不等于
总工作量相同，全部条件查询和失败都保留。

复现both时有意改变进入共享更新前的原始g/d上下文，以阻止因素泄漏；
对应调试字段和未应用的admission记录变化已预先声明。没有豁免实际模型、
计划/提议/指令、轨迹、任务事件或接触的差异。各完整组均按原源类精确
复算任务事件、实际墙体原生接触和执行力，路由/撤权及可用性恢复均核验。

本轮只定位信息在既有控制器中的作用，不是新理论。仍需非平凡原创构造
和独立、同信息/执行/总工作量下的最强参照优势；研究目标仍未完成。
'''
    (HERE/'REPORT_zh.md').write_text(report, encoding='utf-8')
    verify()
    verify_gate()
    print(dict(complete=result['complete'], metrics={k: v.get('metrics') for k, v in arms.items()},
               contrasts=contrasts), flush=True)
    print(seal(HERE), flush=True)
