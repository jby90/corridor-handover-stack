"""Qualify each visible GPU in a separate process before any native experiment."""
from pathlib import Path
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
for gpu in (0,1):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUTF8='1',PYTHONIOENCODING='utf-8',
        PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'),str(ROOT/'third_party/VMAS'))),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    r=subprocess.run([sys.executable,'-X','utf8',str(HERE/'preflight.py'),'--physical-gpu',str(gpu)],cwd=ROOT,env=env)
    if r.returncode:raise SystemExit(r.returncode)
