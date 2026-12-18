import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import sys
import runpy

from research.native_admission_reference_v1.integration.common import verify
from research.native_admission_reference_v1.integration.native_runner import run
from research.mission_clearance_reference_v1 import run as inherited


if __name__ == '__main__':
    verify()
    name = sys.argv[1]
    previous = inherited.main
    inherited.main = lambda: run(name)
    try:
        runpy.run_module('research.native_admission_reference_v1.run_job', run_name='__main__')
    finally:
        inherited.main = previous
    verify()
