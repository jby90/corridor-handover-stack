"""Run both predeclared native arms sequentially and retain every terminal status."""
from pathlib import Path
import os
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.gradient_mpc_reference_v1.common import ARMS,history,source_gate,read,write


if __name__=='__main__':
    history();source_gate();runs=HERE/'runs';runs.mkdir(exist_ok=False)
    status_path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    status=read(status_path)
    status['gradient_mpc_checkpoint']=dict(root=str(HERE),state='running_fixed_full_mission_reference',
        original_theory=False,goal_achieved=False,required_exec_sessions_running=True)
    status['active_execution']=dict(state='two fixed native gradient-refinement arms',required_sessions_running=True)
    write(status_path,status)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),PYTHONUTF8='1',
        PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    rows=[]
    for arm in ARMS:
        start=time.time();print(dict(starting=arm),flush=True)
        with (runs/f'{arm}.stdout.log').open('w',encoding='utf-8') as log:
            process=subprocess.run([sys.executable,'-X','utf8','-u',str(HERE/'job.py'),arm],
                cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        rows.append(dict(arm=arm,terminal=True,successful=process.returncode==0,
            returncode=process.returncode,elapsed_seconds=time.time()-start))
        write(runs/'results.json',dict(complete=len(rows)==len(ARMS),records=rows))
        print(rows[-1],flush=True)
    status=read(status_path)
    status['active_execution']=dict(state='both native jobs terminal; evaluation pending',required_sessions_running=False)
    status['gradient_mpc_checkpoint'].update(state='native_jobs_terminal',required_exec_sessions_running=False)
    write(status_path,status)
    history();source_gate()
