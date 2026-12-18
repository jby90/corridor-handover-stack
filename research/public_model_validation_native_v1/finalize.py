import numpy as np

from research.public_model_validation_native_v1.common import HERE,JOBS,RAW,verify,read,write
from research.held_prefix_counterfactual_v1.common import load,independent_forces
from research.mission_clearance_reference_v1.metrics import evaluate,active_mask
from research.strong_reference_seed_transfer_v1.analysis.evaluate import compare_tapes
from research.strong_reference_seed_transfer_v1.analysis.profile import attribution
from research.fresh_scenario_control_reference_v1.controller import work
from research.stopped_event_checkpoint_v1.seal import tests,seal


if __name__ == '__main__':
    verify()
    tests(HERE/'tests.xml',2)
    assert not (HERE/'evaluation.json').exists()
    raw = evaluate(RAW/'native_run/strongest_arm')
    arms = dict(raw1024=dict(metrics=raw[0],new_native_missions=0,source='sealed Cpreview unchanged6'))
    for name in JOBS:
        folder = HERE/'runs'/name
        result = read(folder/'result.json')
        assert result['complete'] and result['root_calls']==600
        current = evaluate(folder/'native_run/strongest_arm')
        compare_tapes(current,raw)
        metrics,task,execution,walls = current
        np.testing.assert_array_equal(independent_forces(execution['intended'],
            {k:execution[k] for k in ('gains','delays','held','noise')}),execution['delivered'])
        _,first,active = active_mask(task['complete'])
        acceptance = attribution(task,execution,active)
        mpc,signal,qp,admission,validation = [load(folder/(k+'.npz')) for k in
            ('mpc_records','public_signals','actual_qp_parameters','admission','validation')]
        np.testing.assert_array_equal(mpc['final'].transpose(1,0,2,3),execution['intended'])
        assert not admission['changed'].any()
        for key in ('gains','delays'):
            np.testing.assert_array_equal(signal[key],qp[key])
        assert (qp['parameter_reads']>0).all()
        choices = validation['choice']
        if name=='plain992':
            assert not validation['evaluated'].any() and not choices.any()
        else:
            assert validation['evaluated'].all()
            means = validation['validation_means']
            selected = np.take_along_axis(means,choices[...,None],axis=-1)[...,0]
            assert np.all((choices==0)|(means[...,0]-selected>.01))
        timing = read(folder/'timing.json')
        arms[name] = dict(metrics=metrics,phase_attribution=acceptance,
            validation_choice_counts_all600=np.bincount(choices.ravel(),minlength=4).tolist(),
            validation_choice_counts_active=np.bincount(choices[active.T].ravel(),minlength=4).tolist(),
            elapsed_seconds=result['elapsed_seconds'],controller_seconds=sum(t['controller_seconds'] for t in timing),
            selection_seconds=sum(t['post_planning_seconds'] for t in timing),
            work_per_scene_root=work(992,name=='validated992'),new_native_missions=6)
    comparisons = {}
    for a,b in (('raw1024','plain992'),('raw1024','validated992'),('plain992','validated992')):
        delta = [y['first_arrival_capped_frames']-x['first_arrival_capped_frames']
            for x,y in zip(arms[a]['metrics']['per_episode'],arms[b]['metrics']['per_episode'])]
        comparisons[b+'_minus_'+a] = dict(per_scene=delta,mean=float(np.mean(delta)),
            faster=sum(x<0 for x in delta),same=sum(x==0 for x in delta),slower=sum(x>0 for x in delta))
    output = dict(complete=True,arms=arms,comparisons=comparisons,tests=2,
        previous_goal_turn_classification='progress',this_goal_turn_classification='progress',
        new_native_missions=12,new_training=0,consumed_development_screen=True,
        actor_initial_task_and_external_tapes_paired=True,all600_actual_MPC_and_QP_model_inputs_verified=True,
        original_acceptance_reconstructed=True,original_theory=False,independent_superiority=False,
        total_work_or_runtime_equality_not_claimed=True,goal_achieved=False,goal_status='active',
        required_exec_sessions_running=False,required_agents_running=False)
    write(HERE/'evaluation.json',output)
    lines = ['# 强公开模型上的普通独立样本验证\n\n',
        '固定6场景、原actor与原ABC任务。原1024采样结果复用冻结数据；新执行992无验证、992加32轨迹验证。'
        '没有启用此前未胜出的参数修正。两组新实验均保留全部600次控制，属于消耗后的开发队列，不是独立确认。\n\n',
        '|方案|完成|无原生接触完成|接触帧|重叠帧|平均首次C步数|本轮总耗时秒|\n|---|---:|---:|---:|---:|---:|---:|\n']
    for name,arm in arms.items():
        m = arm['metrics']
        runtime = f"{arm['elapsed_seconds']:.3f}" if 'elapsed_seconds' in arm else '冻结数据复用'
        lines.append(f"|{name}|{m['completed']}|{m['native_contact_free_completions']}|{m['native_contact_frames']}|"
            f"{m['literal_overlap_frames']}|{m['mean_first_arrival_capped_frames']:.3f}|{runtime}|\n")
    for name,row in comparisons.items():
        lines.append(f"\n{name}: 逐场景帧差{row['per_scene']}，均值{row['mean']:.3f}，"
            f"更快{row['faster']}、相同{row['same']}、更慢{row['slower']}。\n")
    lines.append('\n负值表示更快。采样加验证的前向核心计数一致不等于总计算相等。'
        '计时包含构图、额外验证、传输、控制/恢复/最终QP，全部未成功的尝试均保留。'
        '预验证优化记录不能当作最终验证计划的原4样本改善保证。无论结果如何，'
        '普通验证不能包装成原创理论，也不能用6场景取代独立actor/场景/故障下的完整任务验证。\n')
    (HERE/'REPORT_zh.md').write_text(''.join(lines),encoding='utf-8')
    print(dict(complete=True,metrics={n:{k:v['metrics'][k] for k in
        ('completed','native_contact_free_completions','native_contact_frames','mean_first_arrival_capped_frames')}
        for n,v in arms.items()},comparisons=comparisons),flush=True)
    print(seal(HERE),flush=True)
