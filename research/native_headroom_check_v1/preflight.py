import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import numpy as np
import torch
from research.native_headroom_check_v1.common import HERE,ROOT,write,verify


def main(gpu):
    assert not (HERE/f'preflight_gpu{gpu}.json').exists()
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(gpu)
    assert torch.cuda.device_count()==1
    torch.set_num_threads(1)
    verify()
    from research.gradient_mpc_reference_v1.controller import Controller as Raw
    from research.exit_gated_task_reference_v1.controller import Controller as Gated
    from research.exit_gated_task_reference_v1.test_gate import same
    from research.mppi_transfer_reference_v1.common import selected_config
    with np.load(ROOT/'research/projection_cost_contract_v1/model_payloads.npz') as z:
        fields=('positions','velocities','queue','cache','gains','delays','target','slots',
            'nominal','hold_probability','sigma','wall_centers','wall_angles')
        contexts=[{k:z[k][t].copy() for k in fields} for t in (0,1)]
        expected=z['selected_plan'][:2].copy()
    for deadzone in (0.,1.):
        raw=Raw(48,selected_config(),known_healthy=False)
        gated=Gated(48,selected_config(),known_healthy=False)
        for t,context in enumerate(contexts):
            enriched=dict(context,task_template=np.zeros((48,5,2),np.float32),
                task_gate=np.zeros(48,bool),task_deadzone=np.full(48,deadzone,np.float32))
            same(raw.command(context)[0],gated.command(enriched)[0])
            same(raw.optimizer.U.reshape(48,4,12,5,2)[:,0],expected[t])
            same(raw.optimizer.U,gated.optimizer.U)
            same(raw.rng,gated.rng)
            for key in raw.refinements[-1]:
                same(raw.refinements[-1][key],gated.refinements[-1][key])
    verify()
    write(HERE/f'preflight_gpu{gpu}.json',dict(passed=True,physical_gpu=gpu,
        GPU=torch.cuda.get_device_name(0),raw_full48_two_plans_exact=True,
        gated_off_both_losses_commands_plans_rng_refinements_exact=True))
    print(dict(gpu=gpu,preflight_passed=True),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',type=int,choices=(0,1),required=True)
    args=parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)
    main(args.gpu)
