from datetime import datetime, timezone
import json
import math
import numpy as np
from research.multi_frame_risk_reference_v1.screen import ROOT, write, read, digest
from research.coarsened_likelihood_reference_v1.screen import HERE, COHORTS
from research.stopped_event_checkpoint_v1.seal import verify_inventory, verify_lock, seal, tests
from research.mission_clearance_reference_v1.metrics import active_mask


def main():
    assert not (HERE/'inventory.json').exists()
    previous = verify_inventory(ROOT/'research/innovation_feedback_reference_v1')
    tests(HERE/'combined_tests.xml', 10)
    for name in ('channel_input_lock.json', 'screen_input_lock.json', 'hazard_input_lock.json'):
        verify_lock(HERE/name)
    channel, screen, hazard = [read(HERE/name) for name in ('channel_results.json', 'screen_qualified.json', 'hazard_results.json')]
    assert channel['adaptive_channel_trajectories'] == 192 and channel['false_exclusion_trajectories'] == 0
    assert screen['qualification']['source_sha256'] == digest(HERE/'screen_results.json')
    assert len(screen['qualification']['corrected_fields']) == 8
    json.dumps(screen, allow_nan=False)
    for cohort in screen['cohorts'].values():
        counts = cohort['counts']
        for key, value in counts.items():
            if key != 'precontact_roots':
                assert value == 0, (key, value)
    for root in COHORTS.values():
        arm = root/'native_run/strongest_arm'
        with np.load(next(arm.glob('task_preserving*.npz'))) as z:
            eligible = active_mask(z['complete'])[2]
        assert not np.any(eligible[:, 1:] & ~eligible[:, :-1])
    for row in hazard['summary'][:2]:
        assert row['likelihood']['lead_frames'] == row['noise_event']['lead_frames'] == 0
    assert hazard['summary'][2]['likelihood']['first_lower_above_0049'] is None
    assert all(r['returncode'] == 0 for r in read(HERE/'primary_retrieval.json')['results'])
    # Zero observed exclusions cannot statistically verify a .001 failure rate.
    observed_zero_upper95 = float(1-.05**(1/channel['adaptive_channel_trajectories']))
    lines = ['# 区间观测似然参考：更窄的参数包络未带来更早报警', '',
             '## 本轮判定', '',
             '完成了可运行的普通统计参考与条件推导，但没有形成已确认原创的理论，也没有新增完整任务性能优势。',
             '上一轮反馈方案仍不提升为主方法。当前目标active，未完成。', '',
             '## 方法做了什么', '',
             '对每个未知增益/延迟假设累计时序似然比；预测替代模型只用过去信息。',
             '显式处理保持上一次向量力的原子、截断边界概率质量、公开观测区间及连续增益单元。',
             '输出所有保留单元的区间包络，不以网格点代替连续参数覆盖。关闭后的任务不得重新激活；资格包装器强制检查。',
             '已跑通的消费者均使用连续有效前缀和首次完成锁存，未发生重新激活。',
             '条件依据是已有似然比鞅、保守下包络和Ville不等式；具体证明与限制见DERIVATION.md。',
             '本轮不得宣称这些统计原理是新发明，原始文献正文已取得并比对。', '',
             '## 旧任务历史上的参数宽度', '',
             '| 数据组/公开根帧 | 有效任务数 | 旧增益区间平均宽度 | 新增益包络平均宽度 |',
             '| --- | ---: | ---: | ---: |']
    for label, cohort in screen['cohorts'].items():
        for row in cohort['fixed_roots']:
            if row['valid_precontact_episodes']:
                lines.append(f"| {label}/{row['root']} | {row['valid_precontact_episodes']} | "
                             f"{row['old_mean_true_delay_gain_width']:.5f} | {row['new_mean_true_delay_gain_hull_width']:.5f} |")
    lines += ['', '所有96条旧任务都进入历史评估；统计只解释首次接触和首次完成之前的有效前缀，不将接触后的逆动力学伪装成有效测量。',
              '反馈组第150/200帧的45条有效任务不是性能评估的失败剔除：其余3条接触失败保留在上一轮全部48条任务的主结果中。',
              '第599帧已没有未完成任务，原脚本产生空均值NaN警告；保留原文件，screen_qualified.json将8个空统计明确写成null，未改非空数据。',
              '两组累计有效前缀根数为29163，未发现实际缓存超出观测框或输出参数包络排除真值。',
              '这些排除检查针对对外使用的区间包络，未单独审计所有内部单元的保留事件。',
              '新方法不是各方面均更强：第10帧保留的延迟候选平均比旧方法更多；第100帧两者均已只保留真实延迟。', '',
              '## 新通道检验', '',
              '使用原HeterogeneousActuationChannel，192条600帧自适应指令轨迹，原噪声0.04、保持概率0.15、两台故障机器人增益0.4/延迟3。',
              '未观测到输出包络排除真值。观测误差为声明范围内的合成误差，不是真机传感器验证，也不是192条机器人任务。',
              f"192次零排除对应的单侧95%二项上界约为{observed_zero_upper95:.5f}，因此单凭这批样本不能验证0.001的覆盖错误率。",
              '0.001是每条任务的条件理论水平，不是96条历史或192次检验联合的99.9%覆盖声明。',
              '新参考要求已知精确的新鲜噪声分布；不能直接推广到未标定的真机/Gazebo误差。', '',
              '## 更窄参数是否解决了晚报警', '',
              '| 失败任务 | 首次接触帧 | 旧下界越过0.049帧 | 新下界越过0.049帧 |',
              '| --- | ---: | ---: | ---: |']
    for row in hazard['summary']:
        old, new = row['noise_event']['first_lower_above_0049'], row['likelihood']['first_lower_above_0049']
        lines.append(f"| {row['episode']} | {row['first_contact']} | {old if old is not None else '无见证'} | {new if new is not None else '无见证'} |")
    lines += ['', '两条墙面失败均未获得提前量；第三条没有合格墙面见证。这个事后同状态比较没有改变任何实际命令。',
              '因此，“只需收紧参数集合，必要风险下界就能成为有效提前报警器”的当前实现假设未得到支持。',
              '下界变大、参数更窄，都不等价于存在可行安全延续，更不等价于完整任务超越基线。', '',
              '## 下一步硬门槛', '',
              '不再把参数估计器单独作为理论创新主线，也不立即重跑96条改中点参数的任务来制造新结果。',
              '下一控制构造必须给出动作到未来实际力的因果作用、明确的安全充分条件、可执行后续策略，以及约束不可行时的行为。',
              '必须同时覆盖机器人间和墙面事件；不能把仅有墙面下界或零命令当作全任务安全后备。',
              '普通风险预算、MPC、CBF或鞅组合不自动构成新理论。只有非平凡可证明差异和独立完整原任务优势同时建立，才能完成目标。']
    (HERE/'REPORT_zh.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    state = dict(complete=True, goal_status='active', goal_achieved=False, original_theory=False,
                 independent_superiority=False, previous_goal_turn_classification='progress',
                 this_goal_turn_classification='progress', previous_checkpoint=previous,
                 state='ordinary_coarsened_likelihood_producer_qualified_parameter_tightening_did_not_advance_hazard_alarm',
                 unit_tests_passed=10, adaptive_channel_component_trajectories=192,
                 reused_full_task_histories=96, precontact_roots=29163, new_native_worlds=0, new_full_missions=0,
                 output_hull_coverage_checks_not_internal_cell_coverage_audit=True,
                 original_empty_statistics_warnings_retained=True, stopped_consumer_prefixes_verified=True,
                 interval_arithmetic_certificate=False, native_force_box_model_premise_not_proved=True,
                 required_exec_sessions_running=False, updated_utc=datetime.now(timezone.utc).isoformat())
    write(HERE/'stage_audit.json', state)
    inventory = seal(HERE)
    print(dict(sealed=True, inventory=inventory, tests=10, channel_trajectories=192,
               old_histories=96, new_full_missions=0, original_theory=False, goal_achieved=False), flush=True)


if __name__ == '__main__':
    main()
