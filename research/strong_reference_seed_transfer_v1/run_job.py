"""New job binding, unchanged controller and native mission runner."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'third_party/VMAS')]
from research.strong_reference_seed_transfer_v1.common import JOBS,read,write,own_hashes,actor_record,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('job',choices=tuple(JOBS));args=p.parse_args()
    job=dict(JOBS[args.job]);gpu=job['physical_gpu']
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(gpu)
    admission=read(HERE/f'preflight_gpu{gpu}.json')
    assert admission['passed'] and admission['own_source_sha256']==own_hashes()
    from research.gradient_mpc_reference_v1.common import history,source_gate
    from research.gradient_mpc_reference_v1.controller import Controller
    from research.mppi_execution_reference_v1.adapter import MppiProposal
    from research.mppi_transfer_reference_v1.common import selected_config
    from research.mppi_execution_reference_v1.finite_horizon import cap_branch
    from research.mission_external_reference_v1 import run_job as external
    history();source_gate();actor=actor_record(job['actor'])
    primary=read(ROOT/'results/c3mr_contact_mitigation_final_protocol_v1/protocol.json')
    external.parent.base.run_pilot.verify_protocol(primary)
    out=HERE/'runs'/args.job;out.mkdir(parents=True,exist_ok=False)
    (out/'preflight').mkdir();write(out/'preflight/results.json',admission)
    write(out/'job.json',dict(job=job,actor=actor,reference='unchanged raw full-refine_J',
        source_sha256=own_hashes(),original_theory=False,independent_confirmation=False))
    parent=external.parent;original=parent.BufferedScenario
    instance=parent.base.run_pilot.instance;original_branch=instance.branch_rollout_by_code
    wrappers=[];branches=[]

    class RawProposal(MppiProposal):
        def __init__(self,scenario,delegate,world):
            super().__init__(scenario,delegate,False,world)
            self.enabled=True
            self.controller=Controller(self.E,selected_config(),known_healthy=False)

    class ProposalScenario(original):
        def make_world(self,*a,**kw):
            world=super().make_world(*a,**kw)
            wrapper=RawProposal(self,self.joint_adapter,world)
            self.heterogeneous_channel.apply=wrapper;wrappers.append(wrapper)
            return world

    result=dict(complete=False,job=job,original_theory=False,
        independent_superiority=False,goal_achieved=False,failures=[])
    began=time.perf_counter()
    try:
        parent.BufferedScenario=ProposalScenario
        instance.branch_rollout_by_code=cap_branch(original_branch,branches,600)
        with external.installed(parent,out,external.project_with_restoration,job) as (policies,specs,delegate):
            parent.main()
            assert len(policies)==len(specs)==len(wrappers)==1
            assert all(specs[0][k]==job[k] for k in ('actor','scene_seed','fault_seed','episodes','horizon'))
            policy=policies[0];assert type(policy.delegate) is delegate
            assert len(policy.rows)==policy.delegate.calls==600
            task=next((out/'native_run/strongest_arm').glob('task_preserving*.npz'))
            returns=np.stack([r['action'] for r in policy.rows],axis=1)
            with np.load(task) as z:np.testing.assert_array_equal(returns,z['actor_action'])
            np.savez_compressed(out/'native_run/policy_returns.npz',actions=returns)
            write(out/'native_run/policy_audit.json',dict(complete=True,job=job,
                actual_specification=specs[0],root_delegate_calls=600,extra_network_calls=0,
                policy_return_log_exact=True,actor_sha256=actor['actor_sha256']))
            assert wrappers[0].calls==len(wrappers[0].records)==len(wrappers[0].controller.refinements)==600
        result.update(complete=True,root_calls=600,GPU=torch.cuda.get_device_name(0))
    except Exception:
        result['failures'].append(traceback.format_exc())
    finally:
        parent.BufferedScenario=original;instance.branch_rollout_by_code=original_branch
        for wrapper in wrappers:
            for name,rows in [('mpc_records',wrapper.records),('refinement',wrapper.controller.refinements)]:
                if rows:np.savez_compressed(out/(name+'.npz'),**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
            result['observed_root_calls']=wrapper.calls
        write(out/'cmr_horizon_caps.json',dict(calls=len(branches),
            all_branch_ends_within_task=all(r['current_step']+r['used_steps']<=600 for r in branches)))
        result['elapsed_seconds']=time.perf_counter()-began;write(out/'result.json',result)
    history();source_gate();actor_record(job['actor'])
    assert admission['own_source_sha256']==own_hashes()
    print(result,flush=True)
    if not result['complete']:raise RuntimeError('Failure retained; no automatic retry')


if __name__=='__main__':main()
