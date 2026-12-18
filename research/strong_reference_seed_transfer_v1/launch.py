"""Qualify sequentially, then run one fixed native job on each GPU."""
import os
from pathlib import Path
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.strong_reference_seed_transfer_v1.common import JOBS,write


def main():
    assert not (HERE/'launch_results.json').exists()
    assert not (HERE/'live_processes.json').exists()
    env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    test=subprocess.run([sys.executable,'-X','utf8','-m','pytest',str(HERE/'test_stage.py'),
        '--import-mode=importlib','-q'],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8')
    (HERE/'tests.log').write_text(test.stdout+test.stderr,encoding='utf-8')
    assert test.returncode==0,test.stdout+test.stderr
    for gpu in (0,1):
        current=dict(env,CUDA_VISIBLE_DEVICES=str(gpu))
        with (HERE/f'preflight_gpu{gpu}.log').open('w',encoding='utf-8') as log:
            code=subprocess.call([sys.executable,'-X','utf8',str(HERE/'preflight.py'),
                '--physical-gpu',str(gpu)],cwd=ROOT,env=current,stdout=log,stderr=subprocess.STDOUT)
        assert code==0,f'Preflight GPU{gpu} failed; no jobs launched'
    running=[]
    try:
        for label,job in JOBS.items():
            log=(HERE/(label+'.stdout.log')).open('w',encoding='utf-8')
            process=subprocess.Popen([sys.executable,'-X','utf8',str(HERE/'run_job.py'),label],
                cwd=ROOT,env=dict(env,CUDA_VISIBLE_DEVICES=str(job['physical_gpu'])),
                stdout=log,stderr=subprocess.STDOUT)
            running.append((label,process,log))
        write(HERE/'live_processes.json',{label:p.pid for label,p,_ in running})
        while any(p.poll() is None for _,p,_ in running):time.sleep(5)
        records=[dict(job=label,pid=p.pid,returncode=p.wait(),terminal=True) for label,p,_ in running]
        write(HERE/'launch_results.json',dict(complete=True,records=records,
            successful=all(r['returncode']==0 for r in records)))
        print(records,flush=True)
        assert all(r['returncode']==0 for r in records),'Failed runs retained'
    finally:
        for _,process,log in running:
            if process.poll() is None:process.wait()
            log.close()


if __name__=='__main__':main()
