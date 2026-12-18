import os
import sys
import subprocess
from research.handoff_preview_reference_v1.common import HERE, ROOT, JOBS, hashes, write, actor_record, assert_lock
from research.stopped_event_checkpoint_v1.seal import tests, verify_inventory


if __name__ == '__main__':
    assert not (HERE / 'input_lock.json').exists()
    tests(HERE / 'tests.xml', 8)
    verify_inventory(ROOT / 'research/capture_full_mission_reference_v1')
    write(HERE / 'input_lock.json', dict(jobs=JOBS, files=hashes(), actor=actor_record('actor_seed22')))
    assert_lock()
    env = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for gpu in (0, 1):
        with (HERE / f'preflight_gpu{gpu}.log').open('w', encoding='utf-8') as log:
            code = subprocess.call([sys.executable, '-m', 'research.handoff_preview_reference_v1.preflight'],
                cwd=ROOT, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log, stderr=subprocess.STDOUT)
        print(dict(preflight_gpu=gpu, exit_code=code), flush=True)
        assert code == 0, 'No full jobs after preflight failure'
    children = []
    for name, job in JOBS.items():
        log = (HERE / (name+'.log')).open('w', encoding='utf-8')
        p = subprocess.Popen([sys.executable, '-m', 'research.handoff_preview_reference_v1.run_job', name],
            cwd=ROOT, env=dict(env, CUDA_VISIBLE_DEVICES=str(job['physical_gpu'])), stdout=log, stderr=subprocess.STDOUT)
        children.append((name, p, log))
    write(HERE / 'live_processes.json', {name: p.pid for name, p, _ in children})
    results = {}
    for name, p, log in children:
        results[name] = p.wait()
        log.close()
        print(dict(job=name, exit_code=results[name]), flush=True)
    write(HERE / 'live_processes.json', {})
    write(HERE / 'launch_results.json', dict(complete=True, exit_codes=results,
        successful=all(c == 0 for c in results.values())))
    assert_lock()
    if any(results.values()):
        raise RuntimeError('Failure preserved; no automatic retry or outcome tuning')
