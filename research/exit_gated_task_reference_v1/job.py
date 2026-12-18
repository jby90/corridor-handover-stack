"""One isolated original-task arm, with no shared mutable cross-job state."""
from pathlib import Path
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
import shutil
import sys
import time
import traceback
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src'),str(ROOT/'third_party/VMAS')]
from research.gradient_mpc_reference_v1.common import history,source_gate,read,write


def main():
    p=argparse.ArgumentParser();p.add_argument('arm',choices=('gated_hinge','gated_exact'))
    p.add_argument('--physical-gpu',type=int,required=True);args=p.parse_args()
    admission=read(HERE/f'preflight_gpu{args.physical_gpu}.json')
    assert admission['passed'] and admission['visible_devices']==os.environ['CUDA_VISIBLE_DEVICES']
    for key,expected in admission['own_source_sha256'].items():
        assert hashlib.sha256((ROOT/key).read_bytes()).hexdigest()==expected,key
    assert hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()==admission['protocol_sha256']
    history();source_gate()
    folder=HERE/'runs'/args.arm;folder.mkdir(parents=True,exist_ok=False)
    shutil.copy2(HERE/'PROTOCOL.md',folder/'PROTOCOL.md')
    from research.mppi_transfer_reference_v1 import job as frozen
    from research.mppi_transfer_reference_v1 import adapter as factory
    from research.exit_gated_task_reference_v1 import adapter
    saved=frozen.HERE,frozen.source_gate,frozen.history,factory.CalibratedProposal,adapter.ARM,sys.argv
    frozen.HERE=folder;frozen.source_gate=source_gate;frozen.history=history
    factory.CalibratedProposal=adapter.Proposal;adapter.ARM=args.arm
    sys.argv=[str(__file__),'mppi']
    result=dict(complete=False,arm=args.arm,physical_gpu=args.physical_gpu,
        visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],original_theory=False,
        independent_superiority=False,goal_achieved=False,failures=[])
    began=time.perf_counter()
    try:
        frozen.main()
        assert len(factory.CREATED)==1
        wrapper=factory.CREATED[0]
        assert wrapper.calls==len(wrapper.task_rows)==len(wrapper.controller.refinements)==600
        result.update(complete=True,root_calls=600,GPU=torch.cuda.get_device_name(0))
    except Exception:
        result['failures'].append(traceback.format_exc())
    finally:
        frozen.HERE,frozen.source_gate,frozen.history,factory.CalibratedProposal,adapter.ARM,sys.argv=saved
        if factory.CREATED:
            wrapper=factory.CREATED[0]
            for name,rows in [('refinement',wrapper.controller.refinements),('public_task_context',wrapper.task_rows)]:
                if rows:
                    np.savez_compressed(folder/(name+'.npz'),**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
            result['observed_root_calls']=wrapper.calls
        result['elapsed_seconds']=time.perf_counter()-began
        write(folder/'result.json',result)
    history();source_gate()
    print(json.dumps(result,indent=2),flush=True)
    if not result['complete']:raise RuntimeError('Retain failed run; no automatic overwrite or retuning')


if __name__=='__main__':main()
