"""Freeze paired native behavior of an ordinary stronger MPC reference."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest
from research.temporal_enclosure_reference_v1.finalize import lock,freeze
from research.coherent_history_reference_v1.finalize import verify_old
from research.cost_margin_capture_reference_v1.finalize import OLDER

PREVIOUS = (*OLDER,'cost_margin_capture_reference_v1')


def verify():
    for name in PREVIOUS:
        for key,expected in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==expected,key


def report(r,run,count):
    labels=dict(minimum_literal_gap_m='最小字面间隙/m（越大越好）',
        terminal_max_target_error_m='末帧最大目标误差/m',terminal_max_speed_mps='末帧最大速度/(m/s)',
        terminal_pair_distance_rmse_m='末帧对间距RMSE/m',native_contact_frames='原生接触帧/组',
        literal_overlap_frames='字面重叠帧/组',issued_command_square_sum='实际发出指令平方和/组',
        delivered_force_square_sum='故障后执行力平方和/组',issued_command_change_square_sum='发出指令变化平方和/组')
    lines=['# 标准半裕量MPC与旧名义MPC的完整原生配对','',
        '本轮为冻结actor22/已消费开发场景上的VMAS原生非实时闭环，不是Gazebo或真机。',
        'theta.5在离线frontier之前已固定；没有按本轮结果选择最好theta。',
        '每组首次完成原访问任务后接管40帧，再恢复原actor/控制栈，不是整任务新控制器。','',
        '## 公平性与覆盖','',
        '48组介入前任务/执行/原生子步/速度前缀逐位相同，全部外生故障和墙逐位相同。',
        '首次到达时刻、固定原目标相同；不要求干预后瞬时complete标记逐帧相同。',
        '每帧重新算最大裕量LP和原代价QP，只读因果g/d、实测p/v、自己队列与当前墙。',
        '没有读保存最优解或真实故障参数，独立缓存未进入环境副本。',
        f"1920次尝试，标准半裕量应用{r['applied']}次、回退{r['fallbacks']}次；旧名义MPC应用{r['old_nominal_applied']}次、回退{r['old_nominal_fallbacks']}次。",
        f"回退分组：{r['fallback_reasons']}。全部具体帧和候选记录保留。",'',
        '## 四秒窗口：完整48组均值','',
        '|指标|旧名义MPC|标准半裕量MPC|新方案低/同/高的组数|','|---|---:|---:|---|']
    for key,label in labels.items():
        x=r['window_summary'][key]
        lines.append(f"|{label}|{x['identity_mean']:.7g}|{x['capture_mean']:.7g}|{x['capture_lower_count']}/{x['capture_equal_count']}/{x['capture_higher_count']}|")
    lines+=['','完整配对差、开发场景描述性bootstrap区间和逐组值见evaluation/results.json。',
        '指标方向不同：间隙越大越好，误差/速度/接触通常越小越好，指令代理量不是物理能耗。',
        '固定40帧包含发生回退的帧，没有只统计成功求解帧。','',
        '## 实时性与完整尾段','',
        f"100ms回调超时{r['deadline100ms_misses']}/1920，秒数分位{r['callback_seconds']}。",
        f"600帧总墙钟耗时{run['elapsed_seconds']:.3f}s；物理暂停等待优化，因此无可靠10Hz部署结论。",
        f"完整600帧的原生接触统计{r['full600_native_contact']}，不能用端点接触0代替子步统计。",
        '完整后完成尾段和退出控制后的尾段按协议记录至599，分母逐组保留。',
        '恢复actor后再次运动不是持续运行MPC的实验，更不是无限停车或不变性证明。','',
        '## 对研究目标的含义','',
        '此控制器是标准分层优化强参照，不是新方法。无论结果如何，均不直接建立原创性。',
        '若标准参照已能改善终点余量，应把它列入对比并收敛该子问题；若没有，则检查',
        '具体机制和更强鲁棒参照，不能把某个固定theta的局限包装为整个已有理论的失败。',
        '本轮结果解释与支线收敛决定见RESEARCH_DECISION_zh.md；定向原始文献补检见PRIMARY_LITERATURE_REFRESH.md。',
        '原生窗口最小间隙有6组下降，配对差中位数接近零，不能用均值增加宣称逐组改善。',
        '当前无新原任务性能超越、完整鲁棒PSF或原创定理，原目标保持active。',
        f'新增2项投入量/边界统计测试，累计{count}项通过；旧源码和三个actor哈希未变。','']
    (HERE/'STAGE_REPORT_zh.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    assert not (HERE/'stage_audit.json').exists()
    primary,legacy=verify_old()
    verify()
    lock(HERE/'native_run');lock(HERE/'evaluation')
    run,r=read(HERE/'native_run/results.json'),read(HERE/'evaluation/results.json')
    assert run['complete'] and r['complete'] and r['episodes']==48 and r['attempts']==1920
    assert r['all_preintervention_prefixes_exact'] and r['all_exogenous_faults_and_walls_exact'] and r['first_arrival_exact']
    files=[p for name in (*PREVIOUS,HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    proc=subprocess.run([sys.executable,'-m','pytest',*map(str,files),'--import-mode=importlib','-q','-W','error',
        '--junitxml',str(HERE/'pytest_results.xml')],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (HERE/'pytest_output.log').write_text(proc.stdout+proc.stderr,encoding='utf-8')
    assert proc.returncode==0,proc.stdout+proc.stderr
    suites=list(ET.parse(HERE/'pytest_results.xml').getroot().iter('testsuite'))
    count=sum(int(s.attrib['tests']) for s in suites)
    assert count==291
    assert not any(int(s.attrib.get(k,0)) for s in suites for k in ('errors','failures','skipped'))
    report(r,run,count)
    path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    shutil.copy2(path,HERE/'prior_continuation_status.json')
    freeze(HERE,dict(original_theory=False,objective_achieved=False,tests_total=2,combined_regression_tests=count,
        native_replayed_episodes=48,native_intervened_frames=1920,fixed_theta_before_frontier=.5,
        applied=r['applied'],fallbacks=r['fallbacks'],window_summary=r['window_summary'],
        deadline100ms_misses=r['deadline100ms_misses'],non_real_time=True,
        independent_efficacy_confirmation=False,new_full_mission_controller_evaluations=0,
        full600_native_contact=r['full600_native_contact'],legacy_sources_unchanged=len(legacy),
        primary_sources_unchanged=len(primary['source_sha256']),frozen_actors_unchanged=len(primary['actors'])))
    status=read(path)
    status.update(goal_status='active',goal_achieved=False,this_goal_turn_classification='progress',
        previous_goal_turn_classification='progress',required_exec_sessions_running=False)
    status['active_execution']=dict(state='standard half-margin native paired reference terminal',
        required_sessions_running=False,native_replayed_episodes=48,intervened_frames=1920)
    status['cost_margin_native_checkpoint']=dict(root=str(HERE),report='STAGE_REPORT_zh.md',
        window_summary=r['window_summary'],applied=r['applied'],fallbacks=r['fallbacks'],
        deadline100ms_misses=r['deadline100ms_misses'],non_real_time=True,
        original_theory=False,objective_achieved=False,combined_regression_tests=count)
    status['current_candidate']['next_candidate_gate']=str(HERE/'NEXT_GATE_zh.md')
    status['next_actions']=[
        'Latest cost_margin_native_reference_v1: full48 native paired ordinary nominal MPC vs standard half-margin cost MPC; read actual per-team gaps/stopping/command proxies and all failures',
        'Theta.5 fixed before offline frontier, online causal tier1 recomputed every frame; all original prefixes/exogenous faults/walls and first arrivals paired exactly',
        'NON_REAL_TIME VMAS not Gazebo; no new whole-mission superiority, robust PSF or original theory; standard hierarchical optimization is a reference not an innovation',
        'Follow NEXT_GATE_zh.md: converge the ordinary terminal-margin subproblem if the strong reference suffices; do_not_generate remains until a genuine original-task obstruction and non-subsumed theorem emerge']+status.get('next_actions',[])
    write(path,status)
    verify_old();verify()
    for key,expected in read(HERE/'stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==expected,key
    print(dict(complete=True,tests=count,applied=r['applied'],fallbacks=r['fallbacks'],
        original_theory=False,goal_status='active'),flush=True)


if __name__=='__main__':
    main()
