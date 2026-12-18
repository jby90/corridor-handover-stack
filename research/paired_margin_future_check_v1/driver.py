"""Bounded scheduler; retain failures, never automatically restart a job."""
import os
import subprocess
import sys
import time
from research.paired_margin_future_check_v1.common import HERE, ROOT, jobs, read, write, verify


def main():
    verify()
    assert not (HERE/'driver_status.json').exists()
    (HERE/'runs').mkdir(exist_ok=False)
    (HERE/'logs').mkdir(exist_ok=False)
    pending, active, finished = jobs(), [], []
    started = time.perf_counter()
    failure = False
    while pending or active:
        while pending and len(active) < 4 and not failure:
            item = pending[0]
            if sum(v['item']['gpu'] == item['gpu'] for v in active) >= 2:
                break
            pending.pop(0)
            log = (HERE/'logs'/(item['name']+'.log')).open('w', encoding='utf-8')
            command = [sys.executable, '-m', 'research.paired_margin_future_check_v1.run',
                       '--sample', str(item['sample']), '--mm', str(item['mm']),
                       '--gpu', str(item['gpu'])]
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                env=os.environ.copy(), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            active.append(dict(item=item, process=process, log=log))
            print(dict(started=item, pid=process.pid), flush=True)
        for record in list(active):
            code = record['process'].poll()
            if code is None:
                continue
            record['log'].close()
            item = record['item']
            path = HERE/'runs'/item['name']/'binding.json'
            valid = code == 0 and path.exists() and read(path)['complete']
            failure |= not valid
            finished.append(dict(**item, exit_code=code, valid=valid))
            active.remove(record)
            print(dict(terminal=finished[-1], elapsed_seconds=time.perf_counter()-started), flush=True)
        write(HERE/'driver_status.json', dict(complete=not pending and not active and not failure,
            failed=failure, pending=pending, active=[dict(**r['item'], pid=r['process'].pid) for r in active],
            finished=finished, elapsed_seconds=time.perf_counter()-started,
            live_status_basis='Popen.poll in this driver, not stale input locks'))
        if failure and not active:
            break
        time.sleep(2)
    verify()
    if failure:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
