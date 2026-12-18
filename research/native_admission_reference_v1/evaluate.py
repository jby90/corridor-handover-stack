import numpy as np

from research.native_admission_reference_v1.common import HERE, JOBS, read, write, assert_lock
from research.mission_clearance_reference_v1.metrics import evaluate
from research.strong_reference_seed_transfer_v1.analysis.evaluate import compare_tapes
from research.held_prefix_counterfactual_v1.common import load, independent_forces
from research.stopped_event_checkpoint_v1.seal import tests, seal


if __name__ == '__main__':
    assert_lock()
    assert not (HERE / 'evaluation.json').exists()
    tests(HERE / 'tests.xml', 2)
    arms = {}
    payloads = {}
    for name in JOBS:
        folder = HERE / 'runs' / name / 'runs/raw'
        result = read(folder / 'result.json')
        assert result['complete'] and result['root_calls'] == 600
        current = evaluate(folder / 'native_run/strongest_arm')
        metrics, task, execution, walls = current
        if payloads:
            compare_tapes(current, payloads['unchanged'])
        payloads[name] = current
        np.testing.assert_array_equal(independent_forces(execution['intended'],
            {k:execution[k] for k in ('gains', 'delays', 'held', 'noise')}), execution['delivered'])
        signal, admission, qp = [load(folder / (key+'.npz'))
            for key in ('public_signals', 'admission', 'actual_qp_parameters')]
        for key in ('gains', 'delays'):
            np.testing.assert_array_equal(qp[key], signal[key])
            np.testing.assert_array_equal(admission[key], signal[key])
        assert (qp['parameter_reads'] > 0).all()
        assert not admission['changed'].any() if name == 'unchanged' else admission['admitted'][admission['changed']].all()
        mpc = load(folder / 'mpc_records.npz')
        arms[name] = dict(metrics=metrics, elapsed_seconds=result['elapsed_seconds'],
            all600_controller_elapsed_seconds=float(mpc['elapsed_seconds'][:,0].sum()),
            changed_robot_roots=int(admission['changed'].sum()),
            eligible_robot_roots=int(admission['eligible'].sum()),
            qp_parameter_reads=int(qp['parameter_reads'][:,0].sum()),
            MPC_selected_parameters_verified_roots=read(folder/'public_model_audit.json')['actual_MPC_inputs_verified'])
    old = arms['unchanged']['metrics']['per_episode']
    new = arms['admitted']['metrics']['per_episode']
    delta = [b['first_arrival_capped_frames']-a['first_arrival_capped_frames'] for a,b in zip(old,new)]
    output = dict(complete=True, arms=arms, paired_capped_frame_changes=delta,
        faster=sum(x < 0 for x in delta), ties=sum(x == 0 for x in delta), slower=sum(x > 0 for x in delta),
        paired_initial_task_and_fault_tapes_exact=True, independent_force_reconstruction_exact=True,
        all600_actual_MPC_and_QP_selected_parameters_verified=True,
        new_native_missions=12, tests=2, original_theory=False,
        independent_superiority=False, consumed_development_screen=True, goal_achieved=False,
        goal_status='active', required_exec_sessions_running=False, required_agents_running=False)
    write(HERE / 'evaluation.json', output)
    lines = ['# 普通约束参数选择：原生闭环筛选\n\n',
        '固定6个场景、同一actor与初始任务和执行噪声，配对执行完整ABC任务及全部600次控制。'
        '这是开发筛选，不是独立确认，不构成理论创新。\n\n',
        '|方案|完成|无原生接触完成|接触帧|重叠帧|平均首次C帧|模块耗时秒|\n|---|---:|---:|---:|---:|---:|---:|\n']
    for name, arm in arms.items():
        m = arm['metrics']
        lines.append(f"|{name}|{m['completed']}|{m['native_contact_free_completions']}|{m['native_contact_frames']}|"
            f"{m['literal_overlap_frames']}|{m['mean_first_arrival_capped_frames']:.3f}|{arm['elapsed_seconds']:.3f}|\n")
    lines.append(f'\n修正相对原对照的逐场景完成帧差：{delta}；负值表示更快。全部失败和完成后轨迹均保留。'
        '运行时包括模型和选择工作，不声称两种方法的总工作严格相等。模块耗时是同时使用两块GPU的本机测量，不是实时性证明。'
        '本轮不能取代已有更大队列，也不能将任何改善包装成理论创新。最终原创理论与独立超越基线目标仍未完成。\n')
    (HERE / 'REPORT_zh.md').write_text(''.join(lines), encoding='utf-8')
    print(dict(complete=True, delta=delta, metrics={k:v['metrics'] for k,v in arms.items()}), flush=True)
    print(seal(HERE), flush=True)
