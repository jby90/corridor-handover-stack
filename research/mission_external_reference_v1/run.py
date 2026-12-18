"""Run every preregistered job, retain failures, defer aggregate analysis."""
from pathlib import Path
import os
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest


def main():
    assert read(HERE/'preflight/results.json')['passed']
    for key,h in read(HERE/'source_lock.json').items():assert digest(ROOT/key)==h,key
    out=HERE/'runs';out.mkdir(exist_ok=False)
    manifest=read(HERE/'manifest.json');records=[];started=time.perf_counter()
    path=ROOT/'research/intervention_opportunity_v1/continuation_status.json'
    status=read(path);write(HERE/'prior_continuation_status.json',status)
    status.update(goal_status='active',goal_achieved=False,required_exec_sessions_running=True,
        this_goal_turn_classification='progress',previous_goal_turn_classification='progress')
    status['active_execution']=dict(state='fixed six-job external diagnostic running',required_sessions_running=True,
        manifest=str(HERE/'manifest.json'),pid=os.getpid())
    write(path,status)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    for index,job in enumerate(manifest['jobs']):
        log=out/f"{job['id']}.log";begin=time.perf_counter()
        print(dict(job_started=index+1,of=6,job_id=job['id']),flush=True)
        with log.open('w',encoding='utf-8') as stream:
            child=subprocess.Popen([sys.executable,str(HERE/'run_job.py'),job['id']],cwd=ROOT,env=env,
                stdout=stream,stderr=subprocess.STDOUT)
            while child.poll() is None:
                time.sleep(20.)
                print(dict(job_running=index+1,of=6,job_id=job['id'],worker_pid=child.pid,
                    job_wall_seconds=round(time.perf_counter()-begin,1)),flush=True)
        records.append(dict(job=job,returncode=child.returncode,log=str(log.relative_to(ROOT)),
            elapsed_seconds=time.perf_counter()-begin))
        write(out/'progress.json',dict(completed_jobs=len(records),planned_jobs=6,records=records,
            aggregate_evaluation_deferred=True))
        print(dict(job_terminal=index+1,of=6,returncode=child.returncode),flush=True)
    result=dict(complete=True,all_six_jobs_attempted=True,all_jobs_successful=all(r['returncode']==0 for r in records),
        records=records,elapsed_seconds=time.perf_counter()-started,aggregate_evaluation_deferred=True)
    write(out/'results.json',result)
    status=read(path);status['required_exec_sessions_running']=False
    status['active_execution']=dict(state='six-job external native batch terminal, evaluation pending',required_sessions_running=False)
    write(path,status)
    print(dict(batch_terminal=True,jobs=6,all_successful=result['all_jobs_successful']),flush=True)


if __name__=='__main__':main()
