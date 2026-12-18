"""Explicit opt-in sequential launch; aggregate only after both terminal."""
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.probabilistic_hold_reference_v1.run import write
from research.mppi_execution_reference_v1.revision import RUNS


def main():
    runs = RUNS
    runs.mkdir(exist_ok=False)
    records = []
    for arm in ('identity', 'mppi'):
        started = time.time()
        record = dict(arm=arm, terminal=False)
        print(dict(starting=arm), flush=True)
        try:
            with (runs/f'{arm}.stdout.log').open('w', encoding='utf-8') as log:
                result = subprocess.run([str(ROOT/'.venv/Scripts/python.exe'), '-u',
                    str(HERE/'run_job.py'), arm], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            record.update(returncode=result.returncode, successful=result.returncode == 0)
        except Exception:
            record.update(successful=False, traceback=traceback.format_exc())
        record.update(terminal=True, elapsed_seconds=time.time()-started)
        records.append(record)
        write(runs/'progress.json', dict(complete=False, records=records))
        print(record, flush=True)
    write(runs/'results.json', dict(complete=True, records=records,
          all_jobs_successful=all(r['successful'] for r in records)))
    subprocess.run([str(ROOT/'.venv/Scripts/python.exe'), str(HERE/'evaluate.py')], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
