"""Fixed support/model checks and causal native-shaped queries; no efficacy run."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest
from research.source_native_semantics_v1.finalize import OLDER as PRIOR,verify_old
from research.uncapped_projection_reference_v1.kernel import support,fixed_gain
from research.uncapped_projection_reference_v1.milp_reference import solve
from research.hold_memory_support_v1.support import memory_support,rectangular_support
from research.causal_age_state_reference_v1.filter import AgeState,Config
from tcfm_mappo.joint_queue_projection import affine_free_motion


OLDER=(*PRIOR,'source_native_semantics_v1')


def history():
    verify_old()
    for name in OLDER:
        for key,value in read(ROOT/'research'/name/'stage_audit.json')['hashes'].items():
            assert digest(ROOT/key)==value,key


def dp_values(q,b,cl,ch,n,beta,g,allow_hold=True):
    low,high=np.clip(g*q-b,-1,1),np.clip(g*q+b,-1,1)
    args=((low+high)/2,(high-low)/2,(cl+ch)/2,(ch-cl)/2,beta[:,None]*n,
          len(q) if allow_hold else 0)
    return memory_support(*args).value,rectangular_support(*args).value


def fixed_gain_checks():
    rng=np.random.default_rng(917302)
    rows=[]
    for case in range(128):
        h=1+case%8;q=rng.uniform(-1,1,(h,2));b=rng.uniform(0,.4,(h,2))
        cl=rng.uniform(-.8,.2,2);ch=cl+rng.uniform(0,.5,2)
        n=rng.normal(size=2);n/=np.linalg.norm(n);beta=rng.uniform(0,1,h);g=rng.uniform(.2,1)
        r=fixed_gain(q,b,cl,ch,n,beta,g)
        memory,rectangle=dp_values(q,b,cl,ch,n,beta,g)
        rows.append(dict(case=case,horizon=h,record_min=r.value,memory=memory,rectangle=rectangle,
                         maximum_error=max(abs(r.value-memory),abs(r.value-rectangle))))
    return rows


def milp_checks():
    rng=np.random.default_rng(917301)
    rows=[]
    for case in range(16):
        h=1+case%4;q=rng.uniform(-1,1,(h,2));b=rng.uniform(0,.35,(h,2))
        cl=rng.uniform(-.7,.1,2);ch=cl+rng.uniform(0,.4,2)
        n=rng.normal(size=2);n/=np.linalg.norm(n);beta=rng.uniform(.01,1,h)
        gains=(float(rng.uniform(.2,.5)),float(rng.uniform(.7,1)))
        args=dict(commands=q.tolist(),radii=b.tolist(),cache_lower=cl.tolist(),cache_upper=ch.tolist(),
                  normal=n.tolist(),beta=beta.tolist(),gain_interval=list(gains))
        started=time.perf_counter();fast=support(**args);seconds=time.perf_counter()-started
        try:
            reference=solve(q,b,cl,ch,beta[:,None]*n,gains)
            error=None if reference['value'] is None else abs(fast.value-reference['value'])
            rows.append(dict(case=case,inputs=args,fast_value=fast.value,fast_gain=fast.gain,
                             fast_sources=fast.sources.tolist(),gain_knots=fast.gains_tested.tolist(),
                             fast_seconds=seconds,MILP=reference,absolute_error=error,
                             passed=bool(reference['accepted'] and error<=2e-6)))
        except Exception:
            rows.append(dict(case=case,inputs=args,passed=False,error=traceback.format_exc()))
    return rows


def native_queries(out):
    base=ROOT/'research/mission_external_reference_v1/runs/actor_seed22_off/native_run'
    with np.load(base/'hook_commands.npz',allow_pickle=False) as a:
        p,v,issued=[a[k].copy() for k in ('position','velocity','after')]
    with np.load(base/'strongest_arm/joint_command_trace.npz',allow_pickle=False) as a:
        requested=a['before'].copy()
    with np.load(ROOT/'research/execution_guarantee_contract_v1/audit/actor_seed22_off/causal_state.npz',allow_pickle=False) as a:
        fields=('gain_lower','gain_upper','cache_lower','cache_upper','queue','known_healthy','available_frame')
        belief={k:a[k].copy() for k in fields}
    initial=AgeState(1,5).snapshot(np.zeros((1,5),bool))
    _,jac,_,_=affine_free_motion(np.zeros((1,2)),np.zeros((1,2)),[],np.ones(1),np.zeros(1,int),
                                  np.ones(1),np.full(1,.25),dt=.1,substeps=3,horizon=8)
    beta=jac[-1,0,0,::2]
    assert len(beta)==8 and (beta>=0).all()
    rows=[];mode_checks=0;started=time.perf_counter()
    for t in (0,8,120,160):
        for ep in range(48):
            state={key:(initial[key][0] if t==0 else belief[key][ep,t-1]) for key in fields if key!='available_frame'}
            assert t==0 or int(belief['available_frame'][t-1])==t
            if t:
                for index in range(3):
                    source=t-3+index
                    np.testing.assert_array_equal(state['queue'][:,index],issued[ep,source] if source>=0 else np.zeros((5,2)))
            for first in range(5):
                for second in range(first+1,5):
                    delta=p[ep,t,first].astype(float)-p[ep,t,second]
                    direction=delta/np.linalg.norm(delta)
                    for robot,n in ((first,direction),(second,-direction)):
                        unique={}
                        for d,age in np.argwhere(state['gain_lower'][robot]<=state['gain_upper'][robot]):
                            cl,ch=state['cache_lower'][robot,d,age],state['cache_upper'][robot,d,age]
                            lo,hi=state['gain_lower'][robot,d,age],state['gain_upper'][robot,d,age]
                            key=(int(d),float(lo),float(hi),*map(float,cl),*map(float,ch))
                            unique.setdefault(key,int(age))
                        details=[]
                        healthy=bool(state['known_healthy'][robot])
                        noise=0. if healthy else Config().noise_bound+Config().actuator_pad
                        for key,age in unique.items():
                            d,lo,hi,*cache=key;cl=np.array(cache[:2]);ch=np.array(cache[2:])
                            q=np.stack([issued[ep,t+s-d,robot] if 0<=t+s-d<t else
                                        np.zeros(2) if t+s-d<0 else requested[ep,t,robot] for s in range(8)]).astype(float)
                            b=np.full_like(q,noise)
                            result=support(q,b,cl,ch,n,beta,(lo,hi),allow_hold=not healthy)
                            endpoints=min(fixed_gain(q,b,cl,ch,n,beta,g,allow_hold=not healthy).value for g in set((lo,hi)))
                            memory,rectangle=dp_values(q,b,cl,ch,n,beta,result.gain,allow_hold=not healthy)
                            details.append(dict(delay=d,representative_past_age=age,gain_interval=[lo,hi],
                                cache_lower=cl.tolist(),cache_upper=ch.tolist(),support=result.value,
                                worst_gain=result.gain,knots=len(result.gains_tested),endpoint_only=endpoints,
                                DP_error=abs(memory-result.value),memory_rectangle_gap=memory-rectangle))
                            mode_checks+=1
                        assert details
                        best=min(details,key=lambda x:x['support'])
                        endpoint=min(x['endpoint_only'] for x in details)
                        rows.append(dict(episode=ep,decision=t,pair=[first,second],robot=robot,
                            known_healthy=healthy,mode_count=len(details),minimum_support=best['support'],
                            endpoint_only_support=endpoint,endpoint_overstatement=endpoint-best['support'],
                            maximum_DP_error=max(x['DP_error'] for x in details),
                            maximum_memory_rectangle_gap=max(x['memory_rectangle_gap'] for x in details),
                            modes=details))
        print(dict(native_query_decision_complete=t,rows=len(rows),mode_checks=mode_checks),flush=True)
    assert len(rows)==48*4*10*2
    result=dict(complete=True,rows=rows,row_count=len(rows),mode_checks=mode_checks,
        maximum_DP_error=max(r['maximum_DP_error'] for r in rows),
        maximum_memory_rectangle_gap=max(r['maximum_memory_rectangle_gap'] for r in rows),
        endpoint_overstatement_rows=sum(r['endpoint_overstatement']>2e-10 for r in rows),
        maximum_endpoint_overstatement=max(r['endpoint_overstatement'] for r in rows),
        elapsed_seconds=time.perf_counter()-started,beta=beta.tolist(),hypothetical_constant_future_plan=True,
        old_causal_mode_coverage_still_conditional=True,no_archived_execution_truth_opened=True,
        new_native_trials=0,closed_loop_safety_or_task_effect_verified=False)
    write(out/'native_queries.json',result)
    return {k:value for k,value in result.items() if k!='rows'}


if __name__=='__main__':
    history();out=HERE/'audit';out.mkdir(exist_ok=False)
    base=ROOT/'research/mission_external_reference_v1/runs/actor_seed22_off/native_run'
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.md'))+[
        ROOT/'research/hold_memory_support_v1/support.py',ROOT/'research/hold_memory_support_v1/physical_projection.py',
        ROOT/'research/hold_memory_support_v1/filter.py',ROOT/'research/causal_age_state_reference_v1/filter.py',
        ROOT/'src/tcfm_mappo/joint_queue_projection.py',base/'hook_commands.npz',
        base/'strongest_arm/joint_command_trace.npz',
        ROOT/'research/execution_guarantee_contract_v1/audit/actor_seed22_off/causal_state.npz']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths};write(out/'source_lock.json',hashes)
    try:
        fixed=fixed_gain_checks();write(out/'fixed_gain.json',fixed)
        oracle=milp_checks();write(out/'milp_checks.json',oracle)
        legacy=subprocess.run([sys.executable,str(HERE/'legacy_witness.py')],cwd=ROOT,
                              capture_output=True,text=True,encoding='utf-8',errors='replace')
        (out/'legacy_stdout.log').write_text(legacy.stdout,encoding='utf-8')
        (out/'legacy_stderr.log').write_text(legacy.stderr,encoding='utf-8')
        assert legacy.returncode==0,legacy.stderr
        import json
        witness=json.loads(legacy.stdout);write(out/'legacy_witness.json',witness)
        assert witness['endpoint_lower_bound_exceeds_admissible_value']
        native=native_queries(out)
        result=dict(complete=all(x['maximum_error']<2e-10 for x in fixed) and all(x['passed'] for x in oracle)
                    and native['maximum_DP_error']<2e-10 and native['maximum_memory_rectangle_gap']<2e-10,
                    fixed_gain_cases=len(fixed),MILP_cases=len(oracle),MILP_passes=sum(x['passed'] for x in oracle),
                    maximum_fixed_gain_error=max(x['maximum_error'] for x in fixed),native=native,
                    frozen_reference_counterexample_verified=True,original_theory=False,goal_achieved=False,
                    new_native_trials=0)
        assert hashes=={str(p.relative_to(ROOT)):digest(p) for p in paths}
        write(out/'results.json',result);history();print(result,flush=True)
    except Exception:
        write(out/'failure.json',dict(complete=False,traceback=traceback.format_exc()))
        raise
