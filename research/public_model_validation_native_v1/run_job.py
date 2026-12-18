import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import sys
import traceback
from time import perf_counter
from unittest.mock import patch
import numpy as np

from research.public_model_validation_native_v1.common import HERE,JOBS,hashes,verify,read,write
from research.public_model_validation_native_v1 import controller
from research.native_admission_reference_v1 import controller as native_factory
from research.native_admission_reference_v1.integration import native_runner
from research.mission_external_reference_v1 import run_job as external
from research.mppi_execution_reference_v1.finite_horizon import cap_branch


if __name__ == '__main__':
    name = sys.argv[1]
    assert name in JOBS and os.environ['CUDA_VISIBLE_DEVICES']==str(JOBS[name]['physical_gpu'])
    verify()
    for gpu in (0,1):
        gate = read(HERE/f'preflight_gpu{gpu}.json')
        assert gate['passed'] and gate['files']==hashes()
    output = HERE/'runs'/name
    output.mkdir(parents=True,exist_ok=False)
    (output/'preflight').mkdir()
    write(output/'preflight/results.json',dict(passed=True,both_GPU_gates_qualified=True))
    write(output/'job.json',dict(job=JOBS[name],files=hashes(),new_theory=False))
    controller.MODE = name
    parent = external.parent
    original = parent.BufferedScenario
    instance = parent.base.run_pilot.instance
    old_branch = instance.branch_rollout_by_code
    branches = []

    class Scenario(original):
        def make_world(self,*args,**kwargs):
            world = super().make_world(*args,**kwargs)
            wrapper = controller.Proposal(self,self.joint_adapter,True,world)
            self.heterogeneous_channel.apply = wrapper
            return world

    started = perf_counter()
    result = dict(complete=False,name=name,ordinary_reference=True,original_theory=False,
        independent_superiority=False,new_training=0)
    try:
        with patch.object(native_factory,'ADMISSION_ENABLED',False),patch.object(native_runner,'JOBS',JOBS),\
             patch.object(parent,'BufferedScenario',Scenario),\
             patch.object(instance,'branch_rollout_by_code',cap_branch(old_branch,branches,600)):
            with external.installed(parent,output,external.project_with_restoration,JOBS[name]) as (policies,specs,delegate):
                native_runner.run(name)
                assert len(policies)==len(specs)==len(controller.CREATED)==1
                assert policies[0].delegate.calls==len(policies[0].rows)==600
        wrapper = controller.CREATED[0]
        assert wrapper.calls==len(wrapper.records)==wrapper.controller.model_inputs_verified==600
        assert len(wrapper.controller.refinements)==len(wrapper.controller.validation_rows)==600
        result.update(complete=True,root_calls=600,actual_public_MPC_inputs_verified=600,
            QP_shares_selected_gain_delay=True,parameter_admission_disabled=True)
        verify()
    except Exception:
        result['failure'] = traceback.format_exc()
        raise
    finally:
        for wrapper in controller.CREATED:
            entries = [('mpc_records',wrapper.records),('public_signals',wrapper.signal.records),
                ('admission',wrapper.signal.admission_records),('actual_qp_parameters',wrapper.delegate.rows),
                ('refinement',wrapper.controller.refinements),('validation',wrapper.controller.validation_rows),
                ('capture_bridge_trace',wrapper.bridge.rows)]
            for key,rows in entries:
                if rows:
                    np.savez_compressed(output/(key+'.npz'),**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
            if wrapper.controller.validation_rng_rows:
                np.savez_compressed(output/'validation_rng.npz',states=np.stack(wrapper.controller.validation_rng_rows))
            write(output/'timing.json',wrapper.controller.timing_rows)
            write(output/'capture_events.json',wrapper.bridge.events)
            plans = output/'capture_plans'
            plans.mkdir(exist_ok=True)
            for item in wrapper.bridge.plans:
                np.savez_compressed(plans/f"scene{item['episode']:02d}_root{item['root']:03d}.npz",
                    commands=item['commands'],horizon=item['horizon'],**item['context'])
        result['elapsed_seconds'] = perf_counter()-started
        write(output/'result.json',result)
        print(result,flush=True)
