"""Audit all fixed jobs and preserve a descriptive, non-novelty stage report."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest
from research.mppi_execution_reference_v1.preflight import history
from research.mppi_execution_reference_v1.revision import RUNS,PREFLIGHT,SOURCE_LOCK,EVALUATION
from research.temporal_enclosure_reference_v1.finalize import freeze


def archived_lock(lock,archive=None):
    for key,expected in read(lock).items():
        source=ROOT/key
        if archive is not None and source.parent==HERE:
            candidate=archive/source.name
            if candidate.exists():source=candidate
        assert digest(source)==expected,(str(lock),key)


def main():
    assert not (HERE/'stage_audit.json').exists()
    history()
    archived_lock(SOURCE_LOCK)
    archived_lock(HERE/'source_lock_retry2.json',HERE/'second_launch_sources')
    archived_lock(HERE/'source_lock_retry3.json',HERE/'preflight_retry3_sources')
    archived_lock(HERE/'source_lock.json',HERE/'first_launch_sources')
    archived_lock(HERE/'pre_review_sources/source_lock.json',HERE/'pre_review_sources')
    assert read(PREFLIGHT/'results.json')['passed']
    evaluation=read(EVALUATION/'results.json')
    assert evaluation['complete'],evaluation['failures']
    geometry_audit=read(HERE/'geometry_audit.json')
    assert geometry_audit['complete']
    observer_audit=read(HERE/'observer_audit.json')
    assert observer_audit['complete']
    assert evaluation['identity_all_old_npz_keys_bitwise']
    assert evaluation['exact_exogenous_pairing']
    assert all(r['terminal'] and r['successful'] for r in read(RUNS/'results.json')['records'])
    initial=read(HERE/'runs/results.json')
    assert all(r['terminal'] and not r['successful'] for r in initial['records'])
    assert len(initial['records'])==2
    retry2=read(HERE/'runs_retry2/results.json')
    assert retry2['complete'] and retry2['records'][0]['successful'] and not retry2['records'][1]['successful']
    partial=read(HERE/'runs_retry2/mppi/native_run/failure.json')
    assert partial['root_calls']==592 and not partial['complete']
    result=dict(complete=True,original_theory=False,goal_achieved=False,
        independent_confirmation=False,development_only=True,
        tests=read(PREFLIGHT/'results.json')['tests'],
        initial_failed_initialization_jobs=len(initial['records']),
        retained_incomplete_native_jobs=1,retained_incomplete_root_frames=592,
        identity_all_old_npz_keys_bitwise=True,exact_exogenous_pairing=True,
        effective_episodes_per_arm=48,actor_training_seeds=1,arms={},paired={})
    result['posthoc_geometry_audit']=geometry_audit
    result['posthoc_observer_audit']=observer_audit
    result['whole_job_elapsed_seconds']={r['arm']:r['elapsed_seconds'] for r in read(RUNS/'results.json')['records']}
    result['CMR_finite_horizon_audit']={arm:read(RUNS/arm/'cmr_horizon_caps.json') for arm in ('identity','mppi')}
    assert all(r['all_branch_ends_within_task'] for r in result['CMR_finite_horizon_audit'].values())
    for arm in ('identity','mppi'):
        record=evaluation['arms'][arm]
        mission=record['mission']
        rows=mission['per_episode']
        result['arms'][arm]={key:value for key,value in mission.items() if key!='per_episode'}
        for key in ('mean_reference_error','issued_command_square_sum','delivered_force_square_sum',
                    'issued_command_change_square_sum'):
            result['arms'][arm][key]=float(np.mean([r[key] for r in rows]))
        result['arms'][arm]['combined_wrapper_runtime']=record['model_runtime']
    for key in ('first_arrival_capped_frames','native_contact_frames','mean_reference_error',
                'issued_command_square_sum','delivered_force_square_sum','issued_command_change_square_sum'):
        a=np.array([r[key] for r in evaluation['arms']['identity']['mission']['per_episode']],float)
        b=np.array([r[key] for r in evaluation['arms']['mppi']['mission']['per_episode']],float)
        d=b-a
        result['paired'][key]=dict(mppi_minus_identity_mean=float(d.mean()),
            mppi_lower=int((d<0).sum()),equal=int((d==0).sum()),mppi_higher=int((d>0).sum()),
            note='descriptive only; not a held-out test or independent training-seed inference')
    write(HERE/'SUMMARY.json',result)
    lines=['# GPU-MPPI 完整任务开发参照','',
        '本阶段属于标准开源数值基线验证，不是原创理论，原目标尚未达成。','',
        '## 固定实验与完整性','',
        '同一冻结 actor22、48 个既有开发场景，从重置开始各运行 600 帧。恒等与 MPPI 两组均关闭 DASR，保留相同 CMR、共享安全过滤、补偿与最终 8mm 软恢复 QP。',
        '恒等组全部旧 NPZ 的键、形状、类型及字节逐项一致；两组场景、外生故障与初始策略动作配对检查通过。',
        '首次两组在 make_world 初始化阶段失败，没有执行物理动作；失败源码与日志保留，retry2 仅修正生命周期接入，没有按结果调整控制器。',
        'retry2 的恒等组完成并逐字节复现历史；MPPI 在592帧后因 CMR 分支越过600帧真实故障表而中断，不计为完整性能结果。retry3 将两组 CMR 分支统一截断到任务剩余帧数，没有延长故障表或调整 MPPI 参数；两组从重置重新跑完。',
        '本表采用 retry3 最终完整配对结果；retry2 的重复恒等组与不完整 MPPI 不作为额外独立样本。所有失败、旧版本源码与输出均保留。',
        f"严格回归 {result['tests']} 项通过；当前运行时可见 1 张 RTX4090。未运行新 Gazebo、实机或策略训练。",'',
        '## 主要结果','',
        '|指标|原流程恒等组|MPPI 提议 + 相同最终 QP|','|---|---:|---:|']
    labels=[('completed','任务完成数 /48'),('native_contact_free_completions','无接触完成数 /48'),
        ('native_contact_frames','原生接触帧'),('literal_overlap_frames','几何重叠帧'),
        ('mean_first_arrival_capped_frames','平均截断到达帧数（上限600）'),
        ('mean_reference_error','平均参考队形误差（各回合等权）'),
        ('issued_command_square_sum','平均发送命令平方和'),
        ('issued_command_change_square_sum','平均发送命令变化平方和')]
    for key,label in labels:
        a=result['arms']['identity'][key];b=result['arms']['mppi'][key]
        lines.append(f'|{label}|{a:.6g}|{b:.6g}|')
    lines+=['','## 额外离线一致性检查','',
        '几何代价检查在两组各288个记录快照上，与独立原生几何函数比较；只用于验证代价实现，不是预测轨迹或安全证明。']
    for row in geometry_audit['results']:
        lines.append(f"- {row['arm']}：最大代价差 {row['maximum_cost_error']:.6g}。")
    lines+=['','下列观察器检查覆盖全部600帧，活动期漏覆盖另外报告；真实记录仅在任务终止后的独立审计进程读取。']
    for row in observer_audit['results']:
        lines.append(f"- {row['arm']}：缓存区间漏覆盖 {row['cache_box_misses']} / {row['robot_frames']}，活动期 {row['active_cache_box_misses']}；错误健康识别 {row['false_known_healthy_robot_frames']}，活动期 {row['active_false_known_healthy_robot_frames']}。")
    lines+=['','## 运行时间','',
        '下表为每次 48 场景批调用的观测处理、提议、最终 QP 和通道包装总延迟，不是优化器单独耗时，也不是单机器人耗时。重复写入48列的同一批耗时只计一次。','',
        '|组别|中位数 /秒|95%分位 /秒|最大值 /秒|超过100ms的批调用 /600|','|---|---:|---:|---:|---:|']
    for arm in ('identity','mppi'):
        timing=result['arms'][arm]['combined_wrapper_runtime'];q=timing['quantiles_seconds']
        lines.append(f"|{arm}|{q[0]:.6g}|{q[1]:.6g}|{q[2]:.6g}|{timing['calls_over_100ms']}|")
    lines+=['',f"整个固定任务进程用时：identity {result['whole_job_elapsed_seconds']['identity']:.3f} 秒，MPPI {result['whole_job_elapsed_seconds']['mppi']:.3f} 秒。包含 CMR 分支规划及其他原流程，不能归因于优化器单独耗时。"]
    lines+=['','## 证据边界','',
        'MPPI 更新核心直接复用固定提交的 UM-ARM-Lab/pytorch_mppi，源码未改；MIT 许可证、源码与依赖指纹已保存。模型适配、代价和当前机器人任务不是该开源库作者的原任务复现。',
        '预测使用因果点估计、运动反演缓存区间中点和声明的故障族先验，不是真实参数或精确后验。有限 Monte Carlo 平均代价不是碰撞概率证书。',
        'MPPI 仅在实际根环境调用；CMR 假设分支仍使用原流程投影。这是明确保留的规划接口近似，不是新控制器的精确闭环分支模型。',
        '本批仅一个训练种子和已用过的开发场景。失败、变慢、任务退化都保留；不能挑单个场景宣称超过强基线，也不能由本次 MPPI 表现推断整个 MPC 方法族无效。',
        '任务完成采用原实验首次完成口径；碰撞与控制代价统计截至首次完成，未完成回合计满600帧。这不等于完成后永久驻留或全600帧无碰撞保证。',
        '标准 MPPI 的数值表现不解决原创性准入：仍需一个未被现有完整方法包含的、影响实际决策的理论结论及公平整任务验证。',
        '详细逐回合结果和配对差值见 SUMMARY.json、evaluation_retry3/results.json；该阶段没有改变已冻结的历史成果。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    history();archived_lock(SOURCE_LOCK)
    freeze(HERE,dict(original_theory=False,objective_achieved=False,
        combined_regression_tests=result['tests'],new_effective_native_jobs=2,
        root_controller_only=True,initial_failed_initialization_jobs=2,
        retained_incomplete_native_jobs=1,retained_incomplete_root_frames=592,
        independent_confirmation=False,all_required_sessions_terminal=True))
    audit=read(HERE/'stage_audit.json')
    for folder in ('upstream','upstream_retry2','.deps'):
        for path in (HERE/folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix!='.pyc':
                audit['hashes'][str(path.relative_to(ROOT))]=digest(path)
    write(HERE/'stage_audit.json',audit)
    for key,expected in audit['hashes'].items():assert digest(ROOT/key)==expected,key
    status_path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    status=read(status_path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress')
    status['mppi_execution_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        state='complete_fixed_development_reference_not_goal_achievement',goal_achieved=False,
        original_theory=False,combined_regression_tests=result['tests'],
        new_native_trials_completed=144,final_paired_evaluations=96,initial_failed_initialization_jobs=2,
        retained_incomplete_native_jobs=1,retained_incomplete_root_frames=592,
        required_exec_sessions_running=False,all_subagents_closed=True,
        identity_all_old_npz_keys_bitwise=True,exact_exogenous_pairing=True,
        scope='native_2D_development_cohort_not_Gazebo_or_hardware',metrics=result['arms'])
    write(status_path,status)
    print(result,flush=True)


if __name__=='__main__':main()
