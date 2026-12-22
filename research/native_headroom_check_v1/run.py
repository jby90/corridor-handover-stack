import argparse
import os
from unittest.mock import patch


def raw_or_gated(item):
    from dataclasses import asdict
    from time import perf_counter
    import traceback
    import numpy as np
    import torch
    from research.native_headroom_check_v1.common import HERE,ROOT,verify,write,read
    from research.gradient_mpc_reference_v1.common import history,source_gate
    from research.gradient_mpc_reference_v1.controller import Controller
    from research.mppi_execution_reference_v1.adapter import MppiProposal
    from research.mppi_transfer_reference_v1.common import selected_config
    from research.mppi_execution_reference_v1.finite_horizon import cap_branch
    from research.mission_external_reference_v1 import run_job as external
    from research.strong_reference_seed_transfer_v1.common import actor_record
    from research.exit_gated_task_reference_v1 import adapter as gated
    from vmas.simulator.core import World
    history()
    source_gate()
    actor=actor_record('actor_seed22')
    output=HERE/'runs'/item['name']
    output.mkdir(parents=True,exist_ok=False)
    (output/'preflight').mkdir()
    write(output/'preflight/results.json',read(HERE/f'preflight_gpu{item["gpu"]}.json'))
    specification=dict(id=item['name'],actor='actor_seed22',scene_seed=item['scene_seed'],
        fault_seed=item['fault_seed'],episodes=6,horizon=600,DASR_enabled=False,
        prediction_horizon=12,physical_gpu=item['gpu'])
    write(output/'job.json',dict(job=item,specification=specification,actor=actor))
    parent=external.parent
    original=parent.BufferedScenario
    instance=parent.base.run_pilot.instance
    old_branch=instance.branch_rollout_by_code
    old_step=World.step
    wrappers,branches=[],[]
    work=dict(attempt_calls=0,completed_calls=0,attempted_world_frames=0,completed_world_frames=0,step_seconds=0.)
    began=perf_counter()

    class Raw(MppiProposal):
        def __init__(self,scenario,delegate,enabled,world):
            super().__init__(scenario,delegate,False,world)
            assert enabled
            self.enabled=True
            self.controller=Controller(self.E,selected_config(),known_healthy=False)

    base_class=Raw if item['mode']=='raw' else gated.Proposal

    class Traced(base_class):
        def __call__(self,intended):
            answer=super().__call__(intended)
            write(output/'progress.json',dict(frame=self.calls,elapsed_seconds=perf_counter()-began))
            if self.calls%50==0:
                print(dict(job=item['name'],frame=self.calls,elapsed_seconds=perf_counter()-began),flush=True)
            return answer

    class Scenario(original):
        def make_world(self,*args,**kwargs):
            world=super().make_world(*args,**kwargs)
            wrapper=Traced(self,self.joint_adapter,True,world)
            self.heterogeneous_channel.apply=wrapper
            wrappers.append(wrapper)
            return world

    def charged(world):
        start=perf_counter()
        work['attempt_calls']+=1
        work['attempted_world_frames']+=world.batch_dim
        try:
            answer=old_step(world)
            work['completed_calls']+=1
            work['completed_world_frames']+=world.batch_dim
            return answer
        finally:
            work['step_seconds']+=perf_counter()-start

    result=dict(complete=False,job=item,specification=specification,from_reset=True,
        original_theory=False,independent_superiority=False,goal_achieved=False)
    try:
        with patch.object(parent,'BufferedScenario',Scenario),patch.object(gated,'ARM',item['mode']),\
             patch.object(instance,'branch_rollout_by_code',cap_branch(old_branch,branches,600)),\
             patch.object(World,'step',charged):
            with external.installed(parent,output,external.project_with_restoration,specification) as state:
                policies,specs,delegate=state
                parent.main()
                assert len(policies)==len(specs)==len(wrappers)==1
                assert all(specs[0][k]==specification[k] for k in ('actor','scene_seed','fault_seed','episodes','horizon'))
                policy=policies[0]
                assert type(policy.delegate) is delegate
                assert len(policy.rows)==policy.delegate.calls==600
                task=next((output/'native_run/strongest_arm').glob('task_preserving*.npz'))
                with np.load(task) as z:
                    np.testing.assert_array_equal(np.stack([r['action'] for r in policy.rows],1),z['actor_action'])
                wrapper=wrappers[0]
                assert wrapper.calls==len(wrapper.records)==len(wrapper.controller.refinements)==600
                with np.load(output/'native_run/strongest_arm/execution.npz') as z:
                    np.testing.assert_array_equal(np.stack([r['final'] for r in wrapper.records],1),z['intended'])
                result.update(complete=True,actual_specification=specs[0],root_calls=600,
                    actor_sha256=actor['actor_sha256'],policy_returns_and_issued_commands_exact=True,
                    actual_controller=asdict(wrapper.controller.config),GPU=torch.cuda.get_device_name(0))
        verify()
        history()
        source_gate()
    except BaseException:
        result['failure']=traceback.format_exc()
        raise
    finally:
        for wrapper in wrappers:
            for name,rows in [('mpc_records',wrapper.records),('refinement',wrapper.controller.refinements),
                ('public_task_context',getattr(wrapper,'task_rows',[]))]:
                if rows:
                    np.savez_compressed(output/(name+'.npz'),**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
            write(output/'sampling_diagnostics.json',dict(rows=wrapper.controller.diagnostics,passive=True))
            result['observed_root_calls']=wrapper.calls
        result.update(elapsed_seconds=perf_counter()-began,physical_work=work,
            CMR_branch_calls=len(branches),CMR_ends_capped600=all(r['current_step']+r['used_steps']<=600 for r in branches))
        write(output/'result.json',result)
        print({k:v for k,v in result.items() if k!='failure'},flush=True)


def main(args):
    from research.native_headroom_check_v1 import common
    common.verify()
    import torch
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==1
    item=next(x for x in common.jobs() if x['index']==args.index and x['mode']==args.mode)
    assert item['gpu']==args.gpu
    assert common.read(common.HERE/f'preflight_gpu{args.gpu}.json')['passed']
    if args.mode!='CVaR':
        raw_or_gated(item)
        return
    from research.cvar_new_scene_check_v1 import common as old
    from research.cvar_new_scene_check_v1.run import main as inherited
    with patch.object(old,'HERE',common.HERE),patch.object(old,'jobs',common.jobs),\
         patch.object(old,'verify',common.verify),patch.object(old,'hashes',common.hashes):
        inherited(args)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--index',type=int,choices=range(4),required=True)
    parser.add_argument('--mode',choices=('raw','gated_hinge','gated_exact','CVaR'),required=True)
    parser.add_argument('--gpu',type=int,choices=(0,1),required=True)
    args=parser.parse_args()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key]='1'
    setter=type(os.environ).__setitem__
    def enforce(environ,key,value):
        return setter(environ,key,str(args.gpu) if key=='CUDA_VISIBLE_DEVICES' else value)
    with patch.object(type(os.environ),'__setitem__',enforce):
        os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)
        main(args)
