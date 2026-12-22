import os
import subprocess
import sys
import time
from research.native_headroom_check_v1.common import HERE,ROOT,jobs,read,write,verify,pair_inputs


def main():
    verify()
    assert not (HERE/'driver_status.json').exists()
    assert all(read(HERE/f'preflight_gpu{g}.json')['passed'] for g in (0,1))
    (HERE/'runs').mkdir(exist_ok=False)
    (HERE/'logs').mkdir(exist_ok=False)
    pending,active,finished=jobs(),[],[]
    began=time.perf_counter()
    smoke=False
    not_run=[]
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
            process=subprocess.Popen([sys.executable,'-m','research.native_headroom_check_v1.run',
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
            path=HERE/'runs'/record['item']['name']/'result.json'
            result=read(path) if path.exists() else {}
            finished.append(dict(**record['item'],exit_code=code,complete=code==0 and bool(result.get('complete')),result_available=path.exists()))
            active.remove(record)
            print(dict(terminal=finished[-1],elapsed_seconds=time.perf_counter()-began),flush=True)
        write(HERE/'driver_status.json',dict(terminal=not pending and not active,smoke_pair_inputs_exact=smoke,
            pending=pending,active=[dict(**x['item'],pid=x['process'].pid) for x in active],
            finished=finished,not_run=not_run,elapsed_seconds=time.perf_counter()-began,
            liveness_basis='Popen.poll; no retries'))
        time.sleep(2)
    verify()
    assert len(finished)+len(not_run)==16


if __name__=='__main__':
    main()
