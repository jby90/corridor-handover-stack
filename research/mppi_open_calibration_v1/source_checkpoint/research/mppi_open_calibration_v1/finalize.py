"""Freeze every calibration outcome, without a research-novelty claim."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest
from research.mppi_open_calibration_v1.preflight import history,source_gate
from research.temporal_enclosure_reference_v1.finalize import freeze


def main():
    assert not (HERE/'stage_audit.json').exists()
    history();source_gate()
    result=read(HERE/'results.json')
    assert result['complete'] and len(result['statuses'])==14 and all(r['terminal'] for r in result['statuses'])
    linear=read(HERE/'linear_results.json');assert linear['complete']
    approved=read(HERE/'approved_preflight.json');preflight=read(ROOT/approved['result'])
    lines=['# 标准MPPI的A区校准','',
        '本轮是上一轮全任务负结果之后的基线诊断，不是原创理论，也不是完整A/B/C强基线验证。旧成果与actor未修改。','',
        '## 固定范围','',
        '单个五机器人团队，原A目标和原验收容差，最多240帧。名义输入采用已冻结参数的PD，保留共享CBF、因果补偿和8mm最终QP，移除CMR以分离根控制。健康与双故障各7组，全部在结果前固定。',
        '健康校准公开声明无故障，其模型使用零保持/噪声先验；双故障组沿用原因果点估计与健康一致性推断。真实故障表只在运行结束后保存供审计。',
        f"预检{preflight['tests']}项通过；所有14个作业状态已终止，成功执行{sum(r['successful'] for r in result['statuses'])}个；失败作业不会删除。",'',
        '## 全部校准结果','',
        '|条件|配置|完成A|帧数（上限240）|带接触留量的几何接触帧|平均ESS|末距离|末参考误差|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    byid={r['id']:r for r in result['records']}
    for status in result['statuses']:
        row=byid.get(status['id'])
        if row is None:
            lines.append(f"|{status['job']['condition']}|{status['job']['arm']}|执行失败|NA|NA|NA|NA|NA|")
        else:
            ess='NA' if row['mean_sample_ESS'] is None else f"{row['mean_sample_ESS']:.3f}"
            lines.append(f"|{row['job']['condition']}|{row['job']['arm']}|{int(row['completed_A'])}|{row['capped_frames']}|{row['padded_geometry_contact_frames']}|{ess}|{row['final_distance']:.4f}|{row['final_reference_error']:.4f}|")
    lines+=['','## 标准数学核对','',
        '对未截断高斯、抽象线性二次平移子问题，平方配方法得到额外控制先验系数lambda/(2*variance)。原lambda1、variance0.04对应12.5，相比显式名义跟踪系数0.05为250倍。五机器人刚性标量平移对应五份控制代价。',
        '这是标准高斯积分/二次优化，不是新定理；截断采样、有限样本、随机执行和原生碰撞条件下不能直接套用精确等价。独立数值积分与线性映射检查通过。','',
        '|温度|带盒约束LQ首动作|12帧预测位移|','|---|---:|---:|']
    for row in linear['rows']:
        lines.append(f"|{row['temperature']}|{row['first_control']:.6f}|{row['horizon_displacement']:.6f}|")
    selected=result['selected']
    lines+=['','## 选择与边界','']
    if selected:
        lines.append(f"按事先约定的双条件完成且无几何接触标准，选择开发配置`{selected['arm']}`，两条件合计{selected['sum_capped_frames']}帧。它只通过本次A区校准，尚不是合格完整任务强基线。")
    else:
        lines.append('没有配置通过事先约定的双条件标准，因此不选择配置，不放宽容差或增加本轮预算。')
    lines+=['',
        '采样权重是通过原实现实际状态代价与重要性修正重建的，更新差异已记录；无/有观测日志的控制输出逐字节一致，CPU/CUDA随机数隔离经过测试。ESS是采样集中度诊断，不是任务成功或安全概率证书。',
        '本轮只检验温度与采样数，不能据此认定之前全任务失败只有一个原因；不能据A区成功宣称解决窄通道，更不能把标准参数校准计为理论原创性。',
        '名义输入是PD而非新训练actor；没有新Gazebo、硬件或策略训练。运行时间包含被动诊断，不用于证明实时性。只有一个校准场景/故障种子，不能作为统计确认或五训练种子证据。',
        '下一步由校准结果决定：合格配置还需冻结后回到原actor完整A/B/C任务，并用预先声明的独立材料验证；若未合格，继续检查标准优化器及任务接口，不凭弱基线宣称优势。',
        '原创理论目标仍未达成：尚需现有方法未包含、影响实际决策的理论结论及公平整任务证据。','',
        '方法来源：[官方开源实现与参数说明](https://github.com/UM-ARM-Lab/pytorch_mppi)、[Williams等信息论MPC论文](https://arxiv.org/abs/1707.02342)。当前源码使用上轮固定提交，不随线上master更新。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    history();source_gate()
    freeze(HERE,dict(objective_achieved=False,original_theory=False,
        combined_regression_tests=preflight['tests'],native_calibration_jobs=14,
        independent_confirmation=False,all_jobs_terminal=True))
    for key,expected in read(HERE/'stage_audit.json')['hashes'].items():assert digest(ROOT/key)==expected,key
    path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    status=read(path)
    status.update(goal_status='active',goal_achieved=False,previous_goal_turn_classification='progress',this_goal_turn_classification='progress')
    status['mppi_open_calibration_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        state='complete_calibration_not_original_theory',original_theory=False,goal_achieved=False,
        combined_regression_tests=preflight['tests'],selected=selected,required_exec_sessions_running=False,
        native_jobs_terminal=14,scope='single-team_A-only_not_full-mission_or_Gazebo')
    write(path,status)
    print(dict(complete=True,selected=selected,original_theory=False,goal_achieved=False),flush=True)


if __name__=='__main__':main()
