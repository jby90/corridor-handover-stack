import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
from dataclasses import replace
import numpy as np
import torch

from research.public_model_validation_native_v1.common import HERE,ROOT,RAW,hashes,verify,write
from research.held_prefix_counterfactual_v1.common import load
from research.gradient_mpc_reference_v1.controller import Controller as Eager
from research.fresh_scenario_control_reference_v1.controller import Controller as Fresh,candidates,selected_plans
from research.inner_scenario_generalization_v1.model import shocks,evaluate
from research.mppi_transfer_reference_v1.common import selected_config
from research.stopped_event_checkpoint_v1.seal import tests


if __name__ == '__main__':
    gpu = int(os.environ['CUDA_VISIBLE_DEVICES'])
    path = HERE/f'preflight_gpu{gpu}.json'
    assert not path.exists()
    verify()
    tests(HERE/'tests.xml',2)
    data = load(ROOT/'research/admission_solver_state_v1/playback/unchanged/public_contexts.npz')
    archived = load(RAW/'capture_bridge_trace.npz')['mpc_proposed']
    for samples in (1024,992):
        eager = Eager(6,replace(selected_config(),samples=samples),known_healthy=False)
        graph = Fresh(6,samples=samples,validation=False)
        for t in (0,1):
            context = {k:v[t].copy() for k,v in data.items()}
            a,_ = eager.command(context)
            b,_ = graph.command(context)
            np.testing.assert_array_equal(a,b)
            assert torch.equal(eager.optimizer.U,graph.optimizer.U) and torch.equal(eager.rng,graph.rng)
            for key,value in eager.refinements[-1].items():
                np.testing.assert_array_equal(value,graph.refinements[-1][key])
            if samples==1024:
                np.testing.assert_array_equal(b,archived[t])
    validated = Fresh(6,samples=992,validation=True)
    for t in (0,1):
        context = {k:v[t].copy() for k,v in data.items()}
        if validated.started:
            before = validated.optimizer.U.detach().clone()
        else:
            before = torch.as_tensor(context['nominal'],device='cuda:0').reshape(6,10).repeat_interleave(4,0)[:,None].repeat(1,12,1)
        shifted = torch.roll(before,-1,dims=1)
        shifted[:,-1] = validated.optimizer.u_init
        shifted = shifted.reshape(6,4,12,5,2)[:,0].clamp(-1,1).cpu().numpy()
        answer,_ = validated.command(context)
        row = validated.validation_rows[-1]
        generator = torch.Generator(device='cuda:0')
        generator.set_state(torch.as_tensor(validated.validation_rng_rows[-1],dtype=torch.uint8))
        plans = candidates(row['pre_validation_plan'],shifted,context['nominal'])
        held,noise = shocks(context,32,12,generator,validated.device)
        values = evaluate(context,plans,held,noise,validated.device)
        expected,choice = selected_plans(plans,values)
        np.testing.assert_array_equal(values.astype(np.float64).mean(1),row['validation_means'])
        np.testing.assert_array_equal(choice,row['choice'])
        np.testing.assert_array_equal(expected,row['final_plan'])
        np.testing.assert_array_equal(answer,expected[:,0])
        assert torch.equal(validated.optimizer.U,torch.as_tensor(expected,device='cuda:0').reshape(6,12,10).repeat_interleave(4,0))
    assert torch.equal(validated.rng,graph.rng)
    verify()
    write(path,dict(passed=True,physical_gpu=gpu,GPU=torch.cuda.get_device_name(0),files=hashes(),
        actual_six_scene_contexts=2,raw1024_matches_eager_and_archived=True,
        plain992_matches_eager=True,full_plan_refinement_source_rng_exact=True,
        validated_own_fresh_tapes_means_choices_and_commit_exact=True,source_rng_independent_of_validation=True,
        new_native_worlds=0,tests=2,original_theory=False))
    print(dict(passed=True,physical_gpu=gpu),flush=True)
