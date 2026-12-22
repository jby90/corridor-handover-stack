from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.gradient_mpc_reference_v1.common import history,read,write,load,digest,native_root
from research.mission_clearance_reference_v1.metrics import active_mask
from research.temporal_enclosure_reference_v1.finalize import freeze


def verified_history():
    history()
    for name in ('gradient_mpc_reference_v1','gradient_mpc_interpretation_v1'):
        for key,expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected,key


def decompose(data,mask):
    before=data['proposal_cost'].T.astype(float)
    initial=data['initial_best_cost'].T.astype(float)
    after=data['selected_cost'].T.astype(float)
    a,b,total=before-initial,initial-after,before-after
    tolerance=np.maximum(1e-6,np.abs(before)*1e-6)
    assert (a>=-tolerance).all() and (b>=-tolerance).all()
    np.testing.assert_allclose(a+b,total,rtol=1e-12,atol=1e-12)
    count=int(mask.sum());summed=float(total[mask].sum())
    if not count:return dict(decisions=0)
    return dict(decisions=count,selection_cost_reduction_sum=float(a[mask].sum()),
        gradient_cost_reduction_sum=float(b[mask].sum()),total_cost_reduction_sum=summed,
        selection_share_of_summed_reduction=float(a[mask].sum()/summed) if summed>1e-12 else None,
        gradient_share_of_summed_reduction=float(b[mask].sum()/summed) if summed>1e-12 else None,
        selection_improved_decisions=int(((a>tolerance)&mask).sum()),
        gradient_improved_decisions=int(((b>tolerance)&mask).sum()),
        mean_relative_selection_reduction=float(np.mean((a/np.maximum(np.abs(before),1e-12))[mask])),
        mean_relative_gradient_reduction=float(np.mean((b/np.maximum(np.abs(before),1e-12))[mask])),
        initial_choice_counts={name:int(((data['initial_choice'].T==i)&mask).sum())
            for i,name in enumerate(('returned_MPPI','shifted_plan','repeated_nominal','zero'))})


def main():
    assert not (HERE/'stage_audit.json').exists();verified_history()
    result=dict(complete=True,original_theory=False,goal_achieved=False,new_native_jobs=0,
        causal_component_effect_identified=False,warm_start_effect_identified=False,arms={})
    inputs=[]
    for arm in ('refine_J','refine_prior'):
        data_path=ROOT/'research/gradient_mpc_reference_v1/runs'/arm/'refinement.npz'
        task_path=next((native_root(arm)/'strongest_arm').glob('task_preserving*.npz'))
        data=load(data_path);task=load(task_path);inputs.extend((data_path,task_path))
        active=active_mask(task['complete'])[2]
        result['arms'][arm]={name:decompose(data,mask) for name,mask in
            [('all_active',active)]+[(name,active&(task['stage_before']==i)) for i,name in enumerate('ABC')]}
    write(HERE/'results.json',result)
    lines=['# 细化收益的算术分解','',
        '本轮只读冻结数据，没有新仿真、控制器、训练或原创理论。两条轨迹由组合方法产生，以下不是闭环消融的因果归因。','',
        '|方法|阶段|活动决策|候选择优占代价下降总量|梯度占代价下降总量|择优有改善的决策|梯度有改善的决策|',
        '|---|---|---:|---:|---:|---:|---:|']
    for arm,phases in result['arms'].items():
        for phase,r in phases.items():
            a=r.get('selection_share_of_summed_reduction');b=r.get('gradient_share_of_summed_reduction')
            sa='NA' if a is None else f'{a:.2%}';sb='NA' if b is None else f'{b:.2%}'
            lines.append(f"|{arm}|{phase}|{r['decisions']}|{sa}|{sb}|{r.get('selection_improved_decisions',0)}|{r.get('gradient_improved_decisions',0)}|")
    lines+=['','## 初始候选选择','',
        '|方法|阶段|MPPI返回|移位计划|重复名义命令|零命令|','|---|---|---:|---:|---:|---:|']
    for arm,phases in result['arms'].items():
        for phase,r in phases.items():
            c=r.get('initial_choice_counts',{})
            lines.append('|'+ '|'.join([arm,phase]+[str(c.get(k,0)) for k in ('returned_MPPI','shifted_plan','repeated_nominal','zero')])+'|')
    lines+=['','## 解释边界','',
        '同一时刻的总下降严格分为“原提议到最佳候选”和“最佳候选到最佳梯度迭代”两段；表中比例是成本下降总量之比，不是成功率贡献。',
        '候选频次也不是收益份额：选中一个候选的次数多，不代表它改变了多少任务结局。',
        '当前数据不能识别去掉梯度、只保留择优、或不回灌细化计划时的闭环完成率；热启动的因果作用也没有独立识别。',
        '不得把某段代价下降份额包装为任务成功的机制贡献，更不能把标准优化流程称为原创理论。',
        '下一项闭环机制实验应预先固定：只择优并回灌、只梯度并回灌、完整细化但不回灌；完整组和原MPPI可重用冻结开发结果。',
        '这些消融只是机制核验；原创候选生成仍须先通过正文级前提与非包含性核查。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    write(HERE/'source_lock.json',{str(p.relative_to(ROOT)):digest(p) for p in inputs+[Path(__file__),HERE/'PROTOCOL.md']})
    verified_history();freeze(HERE,dict(original_theory=False,objective_achieved=False,new_native_jobs=0))
    for key,expected in read(HERE/'stage_audit.json')['hashes'].items():assert digest(ROOT/key)==expected,key
    print(result,flush=True)


if __name__=='__main__':main()
