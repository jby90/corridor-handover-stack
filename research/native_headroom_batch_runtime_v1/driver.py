import os
import subprocess
import sys
import time
from research.native_headroom_batch_runtime_v1.common import HERE,ROOT,jobs,read,write,verify,pair_inputs,linked,output


def main():
    verify()
    assert not (HERE/'driver_status.json').exists()
    (HERE/'runs').mkdir(exist_ok=False)
    (HERE/'logs').mkdir(exist_ok=False)
    kept=next(j for j in jobs() if linked(j))
    assert read(output(kept)/'result.json')['complete']
    pending=[j for j in jobs() if not linked(j)]
    active=[]
    finished=[dict(**kept,exit_code=0,complete=True,result_available=True,linked_not_reexecuted=True)]
    not_run=[]
    smoke=False
    began=time.perf_counter()
    while pending or active:
        if not smoke and sum(x['index']==0 for x in finished)==4:
            if any(x['index']==0 and not x['complete'] for x in finished):
                not_run,pending=pending,[]
            else:
                try:
                    pair_inputs([x for x in jobs() if x['index']==0])
                    smoke=True
                except BaseException as exc:
                    write(HERE/'smoke_failure.json',dict(error=repr(exc)))
                    not_run,pending=pending,[]
        while pending and len(active)<4:
            item=pending[0]
            if item['index']!=0 and not smoke:
                break
            if sum(x['item']['gpu']==item['gpu'] for x in active)>=2:
                break
            pending.pop(0)
            log=(HERE/'logs'/(item['name']+'.log')).open('w',encoding='utf-8')
            process=subprocess.Popen([sys.executable,'-m','research.native_headroom_batch_runtime_v1.run',
                '--index',str(item['index']),'--mode',item['mode'],'--gpu',str(item['gpu'])],
                cwd=ROOT,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            active.append(dict(item=item,process=process,log=log))
            print(dict(started=item,pid=process.pid),flush=True)
        for record in list(active):
            code=record['process'].poll()
            if code is None:
                continue
            record['log'].close()
            path=output(record['item'])/'result.json'
            result=read(path) if path.exists() else {}
            finished.append(dict(**record['item'],exit_code=code,complete=code==0 and bool(result.get('complete')),result_available=path.exists()))
            active.remove(record)
            print(dict(terminal=finished[-1],elapsed_seconds=time.perf_counter()-began),flush=True)
        write(HERE/'driver_status.json',dict(terminal=not pending and not active,
            smoke_pair_inputs_exact=smoke,pending=pending,
            active=[dict(**x['item'],pid=x['process'].pid) for x in active],finished=finished,
            not_run=not_run,elapsed_seconds=time.perf_counter()-began,
            linked_job_not_reexecuted=kept['name'],liveness_basis='Popen.poll; no algorithm retries'))
        time.sleep(2)
    verify()
    assert len(finished)+len(not_run)==16


if __name__=='__main__':
    main()
