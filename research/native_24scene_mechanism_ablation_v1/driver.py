import os
import subprocess
import sys
import time
from research.native_24scene_mechanism_ablation_v1.common import (
    HERE,
    ROOT,
    jobs,
    new_jobs,
    linked,
    output,
    read,
    write,
    verify,
    pair_inputs,
)


def main():
    verify()
    assert not (HERE / 'driver_status.json').exists()
    (HERE / 'runs').mkdir(exist_ok=False)
    (HERE / 'logs').mkdir(exist_ok=False)
    linked_items = [j for j in jobs() if linked(j)]
    assert len(linked_items) == 16
    finished = []
    for item in linked_items:
        assert read(output(item) / 'result.json')['complete'], item['name']
        finished.append(
            dict(
                **item,
                exit_code=0,
                complete=True,
                result_available=True,
                linked_not_reexecuted=True,
            )
        )
    pending = list(new_jobs())
    assert len(pending) == 8
    active = []
    not_run = []
    smoke = False
    began = time.perf_counter()

    while pending or active:
        if any(not x['complete'] for x in finished):
            if pending:
                not_run.extend(pending)
                pending = []
        elif not smoke and sum(x['index'] == 0 for x in finished) == 6:
            try:
                pair_inputs([x for x in jobs() if x['index'] == 0])
                smoke = True
            except BaseException as exc:
                write(HERE / 'smoke_failure.json', dict(error=repr(exc)))
                not_run.extend(pending)
                pending = []

        while pending and len(active) < 2:
            item = pending[0]
            if item['index'] != 0 and not smoke:
                break
            if any(x['item']['gpu'] == item['gpu'] for x in active):
                # Check if the next pending item in the same batch can use the idle GPU
                alt_idx = next(
                    (
                        idx
                        for idx, cand in enumerate(pending)
                        if (cand['index'] == 0 or smoke)
                        and not any(x['item']['gpu'] == cand['gpu'] for x in active)
                    ),
                    None,
                )
                if alt_idx is None:
                    break
                item = pending.pop(alt_idx)
            else:
                pending.pop(0)
            log = (HERE / 'logs' / (item['name'] + '.log')).open('w', encoding='utf-8')
            process = subprocess.Popen(
                [
                    sys.executable,
                    '-m',
                    'research.native_24scene_mechanism_ablation_v1.run',
                    '--index',
                    str(item['index']),
                    '--mode',
                    item['mode'],
                    '--gpu',
                    str(item['gpu']),
                ],
                cwd=ROOT,
                env=os.environ.copy(),
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            active.append(dict(item=item, process=process, log=log))
            print(dict(started=item, pid=process.pid), flush=True)

        for record in list(active):
            code = record['process'].poll()
            if code is None:
                continue
            record['log'].close()
            path = output(record['item']) / 'result.json'
            result = read(path) if path.exists() else {}
            finished.append(
                dict(
                    **record['item'],
                    exit_code=code,
                    complete=(code == 0 and bool(result.get('complete'))),
                    result_available=path.exists(),
                    linked_not_reexecuted=False,
                )
            )
            active.remove(record)
            print(dict(terminal=finished[-1], elapsed_seconds=time.perf_counter() - began), flush=True)

        write(
            HERE / 'driver_status.json',
            dict(
                terminal=(not pending and not active),
                smoke_pair_inputs_exact=smoke,
                pending=pending,
                active=[dict(**x['item'], pid=x['process'].pid) for x in active],
                finished=finished,
                not_run=not_run,
                elapsed_seconds=time.perf_counter() - began,
                linked_jobs_not_reexecuted=[j['name'] for j in linked_items],
                max_jobs_per_gpu=1,
                liveness_basis='Popen.poll; no algorithm retries',
            ),
        )
        time.sleep(2)

    verify()
    assert len(finished) + len(not_run) == 24


if __name__ == '__main__':
    main()
