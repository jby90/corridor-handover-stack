from time import perf_counter
import numpy as np
import torch
from research.B_native_restoration_baseline_v1.common import HERE, ROOT, MODES, native, verify, gate, read, write, tests
from tcfm_mappo.safety import _build_cbf_constraints
from research.B_upstream_projection_audit_v1.convex import system
from research.B_ordinary_restoration_audit_v1.restoration import TIE_BAND
from research.cold_start_parameter_information_v1.audit import original_acceptance, physical_law
from research.mission_clearance_reference_v1.metrics import evaluate
from research.strong_reference_seed_transfer_v1.analysis.evaluate import compare_tapes
from research.stopped_event_checkpoint_v1.seal import seal


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def verify_projection(task, run):
    data = load(HERE / 'restoration/projector.npz')
    np.testing.assert_array_equal(data['frame'], np.repeat(np.arange(600)[:, None], 6, 1))
    for field, target in [('positions', 'positions'), ('corridor_center', 'corridor_center_trace'),
                          ('corridor_direction', 'corridor_direction_trace'), ('corridor_width', 'corridor_width')]:
        np.testing.assert_array_equal(data[field].swapaxes(0, 1), task[target][:, :600])
    velocity = load(run / 'native_run/native_velocity.npz')['after']
    expected_v = np.concatenate((np.zeros_like(velocity[:, :1]), velocity[:, :-1]), 1)
    np.testing.assert_array_equal(data['velocities'].swapaxes(0, 1), expected_v)
    for field, target in [('nominal', 'requested_force'), ('mean_intervention', 'safety_intervention'),
                          ('max_residual', 'safety_residual')]:
        np.testing.assert_array_equal(data[field].swapaxes(0, 1), task[target])
    mpc = load(run / 'mpc_records.npz')
    np.testing.assert_array_equal(data['cast_controls'], mpc['nominal'])
    assert not read(HERE / 'restoration/projector_failures.json')
    worst_lp, worst_qp, worst_gap = 0., 0., 0.
    for frame in range(600):
        t = lambda key: torch.as_tensor(data[key][frame])
        kwargs = {key: t(key) for key in ('corridor_center_velocity', 'corridor_angular_velocity', 'corridor_width_velocity')}
        kwargs.update({key: float(data[key][frame, 0]) for key in ('pair_margin', 'wall_margin', 'lookahead', 'k0', 'k1')})
        kwargs['funnel_slope'] = t('funnel_slope')
        aa, bb, active = _build_cbf_constraints(t('positions'), t('velocities'), t('corridor_center'),
            t('corridor_direction'), t('corridor_width'), 1.2, .07,
            t('masses')[0].reshape(1, 5, 1), **kwargs)
        np.testing.assert_array_equal(aa.numpy().reshape(6, 20, 10), data['normals'][frame])
        np.testing.assert_array_equal(bb.numpy(), data['bounds'][frame])
        np.testing.assert_array_equal(active.numpy(), data['active'][frame])
        for scene in range(6):
            a, b, _, _ = system(data['normals'][frame, scene], data['bounds'][frame, scene], data['active'][frame, scene])
            slack = float(data['minimum_slack'][frame, scene])
            lp_x = np.r_[data['lp_point'][frame, scene], slack]
            lp_y = data['lp_dual'][frame, scene]
            matrix = np.c_[-a, -np.ones(20)]
            mi, ml, mu = lp_y[:20], lp_y[20:31], lp_y[31:]
            lo = np.r_[-np.ones(10), 0.]
            lp_primal = max(0., np.max(matrix@lp_x+b), np.max(lo-lp_x), np.max(lp_x[:10]-1))
            lp_stationarity = np.abs(np.r_[np.zeros(10), 1.]-matrix.T@mi-ml-mu).max()
            lp_gap = abs(slack-(-b@mi+lo@ml+mu[:10].sum()))
            assert mi.max() <= 1e-8 and ml.min() >= -1e-8 and mu.max() <= 1e-8
            worst_lp = max(worst_lp, lp_primal, lp_stationarity, lp_gap)
            _, _, c, d = system(a, b-(slack+TIE_BAND), data['active'][frame, scene])
            x, dual = data['checked_double'][frame, scene].reshape(10), data['qp_dual'][frame, scene]
            nominal = data['nominal'][frame, scene].astype(np.float64).reshape(10)
            primal = np.maximum(c@x-d, 0).max()
            stationarity = np.abs(x-nominal+c.T@dual).max()
            comp = np.abs(dual*(c@x-d)).max()
            gap = abs(.5*np.square(x-nominal).sum()+.5*np.square(nominal-c.T@dual).sum()
                      -.5*np.square(nominal).sum()+d@dual)
            assert primal < 1e-7 and stationarity < 1e-6 and comp < 1e-6 and gap < 1e-6 and dual.min() >= -1e-7
            worst_qp, worst_gap = max(worst_qp, primal, stationarity, comp), max(worst_gap, gap)
    assert worst_lp < 1e-7
    assert np.max(np.abs(data['cast_controls'])) <= 1
    return dict(checked_states=3600, source_rows_exact=True, actual_public_inputs_bound_to_native=True,
        actual_emitted_float32_diagnostics_rechecked=True, maximum_LP_checks=float(worst_lp),
        maximum_QP_checks=float(worst_qp), maximum_QP_gap=float(worst_gap),
        maximum_cast_difference=float(data['cast_maximum_difference'].max()),
        maximum_cast_slack_excess=float(data['cast_slack_excess'].max()),
        positive_slack_states=int((data['minimum_slack'] > 1e-7).sum()),
        primary_QP_numerical_failures=int(data['primary_QP_failed'].sum()),
        successful_alternate_solves=int(data['primary_QP_failed'].sum()),
        LP_seconds=float(data['lp_seconds'].sum()), primary_QP_seconds=float(data['primary_QP_seconds'].sum()),
        alternate_QP_seconds=float(data['alternate_QP_seconds'].sum()),
        projection_inclusive_batch_seconds=float(data['projection_batch_seconds'][:, 0].sum()),
        component_times_are_inside_inclusive_projection_time=True,
        relaxed_constraints_not_original_hard_safety_certificate=True)


def main():
    assert not (HERE / 'inventory.json').exists()
    started = perf_counter()
    verify(); tests(HERE / 'tests.xml', 9)
    statuses = {mode: read(HERE / mode / 'scope_result.json') if (HERE / mode / 'scope_result.json').exists()
                else dict(complete=False, not_run=True) for mode in MODES}
    if not all(value['complete'] for value in statuses.values()):
        write(HERE / 'evaluation.json', dict(complete=True, all_native_runs_successful=False, statuses=statuses,
            failed_or_partial_data_retained=True, original_theory=False, independent_superiority=False,
            goal_achieved=False, goal_status='active', this_goal_turn_classification='progress'))
        (HERE / 'REPORT_zh.md').write_text('# 普通恢复对照未完成完整配对运行\n\n保留失败和部分数据，不补造完成时间，不改变配置绕过失败。目标仍active。\n', encoding='utf-8')
        print(dict(sealed=seal(HERE), successful=False), flush=True)
        return
    gate(); torch.set_num_threads(1)
    values, reports = [], {}
    projection = None
    for mode in MODES:
        run = native(mode)
        value = evaluate(run / 'native_run/strongest_arm')
        metrics, task, execution, walls = value
        original_acceptance(task)
        physical_law(task, execution, walls, load(run / 'native_run/strongest_arm/native_substeps.npz'))
        scope, mpc = load(HERE / mode / 'scope.npz'), load(run / 'mpc_records.npz')
        np.testing.assert_array_equal(scope['frame'], np.repeat(np.arange(600)[:, None], 6, 1))
        assert scope['alias_restored'].all() and (scope['replaced'] == (mode == 'restoration')).all()
        np.testing.assert_array_equal(scope['before'].swapaxes(0, 1), task['requested_force'])
        np.testing.assert_array_equal(scope['after'], mpc['nominal'])
        np.testing.assert_array_equal(mpc['final'].swapaxes(0, 1), execution['intended'])
        assert not read(run / 'result.json')['private_parameter_reads']
        event_rows = []
        for scene in range(6):
            events = []
            for stage in range(3):
                hit = np.flatnonzero((task['stage_before'][scene] == stage) & task['reached'][scene])
                events.append(int(hit[0])+1 if len(hit) else None)
            event_rows.append(events)
        if mode == 'restoration':
            projection = verify_projection(task, run)
        reports[mode] = dict(metrics=metrics, first_A_B_C=event_rows, scope=statuses[mode],
            CMR_work=read(run / 'CMR_branch_work.json'), timing=read(run / 'timing.json'),
            root_filter_inclusive_seconds=float(scope['root_filter_seconds'][:, 0].sum()),
            native_run_elapsed_seconds=read(run / 'result.json')['elapsed_seconds'])
        values.append(value)
    compare_tapes(*values)
    a, b = [np.array([row['first_arrival_capped_frames'] for row in value[0]['per_episode']]) for value in values]
    delta = b-a
    result = dict(complete=True, all_native_runs_successful=True, reports=reports, projection=projection,
        C_frame_delta=delta.tolist(), mean_C_frame_delta=float(delta.mean()),
        original_acceptance_contact_law_and_tapes_rechecked=True,
        public_information_only=True, root_upstream_intervention_only=True,
        MPC_reference_and_seed_effects_not_separated=True,
        unique_consumed_clusters=6, new_full_task_development_reruns=12, unit_tests_passed=9,
        new_training=0, new_Gazebo_runs=0, new_hardware_runs=0,
        equal_core_samples_not_equal_total_work=True, matched_total_work_superiority_established=False,
        original_theory=False, independent_superiority=False, goal_achieved=False, goal_status='active',
        previous_goal_turn_classification='progress', this_goal_turn_classification='progress',
        analysis_elapsed_seconds=perf_counter()-started,
        required_exec_sessions_running=False, required_agents_running=False)
    write(HERE / 'evaluation.json', result)
    lines = ['# 普通最小违约恢复：完整任务配对对照', '',
        '先复现冻结公开信息参考，再仅替换实际根上的上游旧滤波。原actor、最终QP、任务与物理均保留；全部600帧的输入作用域和配对外生序列已核验。', '',
        '|组别|平均首次C/帧|完成|原生接触帧|最小padded gap/m|上游总耗时/s|', '|---|---:|---:|---:|---:|---:|']
    for mode in MODES:
        r, m = reports[mode], reports[mode]['metrics']
        lines.append(f"|{mode}|{m['mean_first_arrival_capped_frames']:.6f}|{m['completed']}/6|{m['native_contact_frames']}|{m['minimum_padded_gap_m']:.9f}|{r['root_filter_inclusive_seconds']:.6f}|")
    lines += ['', f'逐场景首次C差（恢复-参考）：{delta.tolist()}，均值{delta.mean():.6f}帧。',
        f"3600个恢复问题全部复核；主QP数值失败后通过备用求解{projection['successful_alternate_solves']}次。所有尝试开销已记录，不删除失败。",
        '原始不放松约束的残差仍如实计入；浮点发出动作与双精度候选的差异单列，不将放松后的有解误写成原约束安全保证。', '',
        '## 解释边界', '',
        '这是六个已用开发场景上的普通基线诊断。没有新的理论原创、独立确认、Gazebo或实机结果。',
        '两组核心样本数相同，但恢复组添加了LP/QP等工作；条件预览、分支、图初始化、实际控制及全部600帧耗时保留。尚未建立总工作量匹配下超越最强适用基线的结论。',
        '干预同时改变MPC的代价参考和搜索种子，也可能改变后续分支，不能单独归因于几何引导。',
        '研究目标仍active、未实现。']
    (HERE / 'REPORT_zh.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(dict(sealed=seal(HERE), delta=delta.tolist(), mean=float(delta.mean()),
        metrics={mode: {key: reports[mode]['metrics'][key] for key in
            ('mean_first_arrival_capped_frames', 'completed', 'native_contact_frames')} for mode in MODES}), flush=True)


if __name__ == '__main__':
    main()
