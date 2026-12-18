"""Two fixed independent processes on distinct GPUs; wait for both terminals."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ARMS=[('gated_hinge',0),('gated_exact',1)]


def main():
    if (HERE/'pair_results.json').exists():raise FileExistsError('Pair already launched')
    for arm,gpu in ARMS:
        admission=json.loads((HERE/f'preflight_gpu{gpu}.json').read_text(encoding='utf-8'))
        assert admission['passed']
        if (HERE/f'{arm}.stdout.log').exists():raise FileExistsError(arm)
    processes=[];records=[]
    began=time.perf_counter()
    try:
        for arm,gpu in ARMS:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUTF8='1',PYTHONIOENCODING='utf-8',
                PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'),str(ROOT/'third_party/VMAS'))),
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            log=(HERE/f'{arm}.stdout.log').open('w',encoding='utf-8')
            p=subprocess.Popen([sys.executable,'-X','utf8','-u',str(HERE/'job.py'),arm,
                                '--physical-gpu',str(gpu)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            processes.append((arm,gpu,p,log))
            print(dict(arm=arm,physical_gpu=gpu,pid=p.pid),flush=True)
        (HERE/'live_processes.json').write_text(json.dumps([dict(arm=a,gpu=g,pid=p.pid)
            for a,g,p,_ in processes],indent=2),encoding='utf-8')
        for arm,gpu,p,log in processes:
            code=p.wait();log.close()
            records.append(dict(arm=arm,physical_gpu=gpu,exit_code=code,terminal=True))
            (HERE/'pair_results.json').write_text(json.dumps(dict(complete=len(records)==2,
                records=records,elapsed_seconds=time.perf_counter()-began,
                concurrent_CPU_use_not_a_matched_latency_experiment=True,
                original_theory=False,goal_achieved=False),indent=2),encoding='utf-8')
            print(records[-1],flush=True)
    finally:
        # A normal completion drains both children; do not abandon one on failure.
        for _,_,p,log in processes:
            if p.poll() is None:p.wait()
            if not log.closed:log.close()
    if any(r['exit_code'] for r in records):raise SystemExit(1)


if __name__=='__main__':main()
