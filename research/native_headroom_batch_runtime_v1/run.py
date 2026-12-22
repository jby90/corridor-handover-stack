import argparse
import os
from unittest.mock import patch


def main(args):
    from research.native_headroom_batch_runtime_v1 import common
    common.verify()
    import torch
    torch.set_num_threads(1)
    from research.native_headroom_check_v1 import common as old
    from research.native_headroom_check_v1.run import main as inherited
    item=next(j for j in common.jobs() if j['index']==args.index and j['mode']==args.mode)
    assert not common.linked(item),'Completed CVaR job must not be re-executed'
    with patch.object(old,'HERE',common.HERE),patch.object(old,'jobs',common.jobs),\
         patch.object(old,'verify',common.verify),patch.object(old,'hashes',common.hashes):
        if args.mode=='CVaR':
            inherited(args)
        else:
            from research.mission_external_reference_v1 import run_job as external
            from research.native_headroom_batch_runtime_v1.recording import compile_main
            fixed,counts=compile_main(external.parent,6)
            proof=common.HERE/'logs'/(item['name']+'_recording_repair.json')
            common.write(proof,dict(changes=counts,source_sha256=common.digest(
                common.ROOT/'research/mission_clearance_reference_v1/run.py'),
                physical_or_controller_changes=False))
            with patch.object(external.parent,'main',fixed):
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
