import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'third_party/VMAS')]
from research.strong_reference_seed_transfer_v1.common import write,own_hashes,JOBS,actor_record


def exact(a,b):
    if torch.is_tensor(a):a=a.detach().cpu().numpy()
    if torch.is_tensor(b):b=b.detach().cpu().numpy()
    assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


def main():
    p=argparse.ArgumentParser();p.add_argument('--physical-gpu',type=int,required=True)
    args=p.parse_args();out=HERE/f'preflight_gpu{args.physical_gpu}.json'
    assert not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES']==str(args.physical_gpu)
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    from research.gradient_mpc_reference_v1.common import history,source_gate
    from research.gradient_mpc_reference_v1.controller import Controller
    from research.mppi_transfer_reference_v1.common import selected_config
    history();source_gate()
    for label in JOBS:actor_record(label)
    keys=('positions','velocities','queue','cache','gains','delays','target','slots',
        'nominal','hold_probability','sigma','wall_centers','wall_angles')
    with np.load(ROOT/'research/projection_cost_contract_v1/model_payloads.npz') as z:
        contexts=[{k:z[k][t].copy() for k in keys} for t in (0,1)]
        expected=z['selected_plan'][:2].copy()
    c=Controller(48,selected_config(),known_healthy=False)
    for t,context in enumerate(contexts):
        answer,spread=c.command(context)
        plan=c.optimizer.U.reshape(48,4,12,5,2)[:,0]
        exact(plan,expected[t]);exact(answer,expected[t,:,0])
        assert spread==0.
    write(out,dict(passed=True,physical_gpu=args.physical_gpu,
        visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],device=torch.cuda.get_device_name(0),
        actual48_two_archived_plans_byte_exact=True,own_source_sha256=own_hashes(),
        original_theory=False,goal_achieved=False))
    print(dict(preflight_passed=True,physical_gpu=args.physical_gpu),flush=True)


if __name__=='__main__':main()
