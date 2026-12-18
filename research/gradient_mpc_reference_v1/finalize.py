from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.gradient_mpc_reference_v1.common import history,source_gate,read,write,digest
from research.temporal_enclosure_reference_v1.finalize import freeze


def main():
    assert not (HERE/'stage_audit.json').exists()
    history();passed,_=source_gate();report=read(HERE/'evaluation.json')
    assert len(report['statuses'])==2 and all(r['terminal'] for r in report['statuses'])
    summary=dict(complete=report['complete'],original_theory=False,goal_achieved=False,
        new_native_jobs=2,new_actor_training=False,independent_confirmation=False,
        metrics={name:value['metrics'] for name,value in report['arms'].items()},failures=report['failures'])
    lines=['# 标准梯度细化规划：原任务闭环对照','',
        '本阶段没有原创理论结论。它将原先只在固定快照上测试的代价改进，接入原生完整任务，以检验预测优化是否真正改善任务表现。',
        f"预检{read(passed)['tests']}项通过。冻结actor22、原48场景、每场600帧、原A/B/C验收、因果执行观察与8mm最终软QP均保持。",'',
        '## 固定方法','',
        '沿用校准MPPI的H12/K1024/M4/温度0.01。四个固定候选中逐场选择更低代价起点，固定8步盒投影Adam，保留最佳已评估计划；下一步用细化计划热启动。',
        'refine_J使用原预测代价，refine_prior另加0.125乘控制平方和。只复用当前决策的模型MC样本，不读取未来真实扰动。标准优化操作和控制先验不是新理论。',
        '每场独立保留/更新计划，梯度损失求和，不使用跨场共享的终止或裁剪。Python/NumPy/Torch随机数隔离经测试。',
        '这是标准混合采样/梯度优化参照，不是任何特定文献算法的精确复现；CMR分支仍使用旧投影，预测模型不含真实接触力。','',
        '## 原生结果','',
        '|方法|A/B/C到达数|完整任务|接触帧|接触场景|无接触完成|平均到达帧（失败截断600）|平均参考误差|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for arm,value in report['arms'].items():
        m=value['metrics'];w=m['waypoints_reached']
        lines.append(f"|{arm}|{w['A']}/{w['B']}/{w['C']}|{m['completed']}/48|{m['native_contact_frames']}|{m['native_contact_episodes']}|{m['native_contact_free_completions']}|{m['mean_first_arrival_capped_frames']:.3f}|{m['mean_reference_error']:.6f}|")
    lines+=['','identity和mppi行重用已冻结结果，不计为新独立试验；两个细化组各运行一次原48场景。所有原始失败、状态和日志保留，不按结果改参数。',
        '参考误差不是原任务的精确模板指派验收误差，不能替代完成率。接触与字面几何重叠分别保存。','',
        '## 预测代价与实际任务','']
    for arm in ('refine_J','refine_prior'):
        if arm in report['arms']:
            r=report['arms'][arm]
            lines.append(f"- {arm}：预测不升门槛通过{r['objective_guard_passes']}次场景决策；平均相对预测下降{r['mean_relative_forecast_reduction']:.3%}；改变首命令{r['command_changed_decisions']}次；任务完成{r['metrics']['completed']}/48。")
    lines+=['','预测代价不升不等于实际安全、实际任务改善、全局最优或递归可行性。两组计算量更大，未做等计算预算比较，不能据此宣称算法更快或公平超越强基线。',
        '该48场景已经反复用于开发，不能当独立确认集；没有新增Gazebo或真机数据。',
        '即使结果改善，也只说明标准参照被加强；尚需明确不被既有方法包含的数学命题、证明及独立完整任务验证，才能讨论原创理论与超越基线。',
        '若两组仍出现失败，应优先检验预测目标与原任务验收、规划时域/恢复预算、模型接口近似之间的对应，而非把标准优化器重新命名为创新架构。','']
    if report['failures']:
        lines+=['## 未完成事项','', '部分执行或评估失败，evaluation.json保留完整异常；失败不被填成0/48任务数据。','']
    write(HERE/'SUMMARY.json',summary)
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    history();source_gate()
    freeze(HERE,dict(original_theory=False,objective_achieved=False,combined_regression_tests=read(passed)['tests'],
        full_native_evaluation_complete=report['complete'],new_native_jobs=2))
    for key,expected in read(HERE/'stage_audit.json')['hashes'].items():assert digest(ROOT/key)==expected,key
    path=ROOT/'research/intervention_opportunity_v1/continuation_status.json';status=read(path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['gradient_mpc_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        state='complete_fixed_native_reference' if report['complete'] else 'terminal_with_failures',
        original_theory=False,goal_achieved=False,required_exec_sessions_running=False,summary=summary)
    status['active_execution']=dict(state='native jobs and evaluation terminal',required_sessions_running=False)
    status['next_actions']=['LATEST: gradient_mpc_reference_v1/STAGE_REPORT_zh.md; no originality established',
        'Assess native completion and task restoration alongside model-cost reduction; do not claim forecast guard is native guarantee',
        'Require non-subsumed original theory and independent fair full-task validation before goal achievement']+status.get('next_actions',[])
    write(path,status)
    print(dict(frozen=True,complete=report['complete'],goal_achieved=False,original_theory=False),flush=True)


if __name__=='__main__':main()
