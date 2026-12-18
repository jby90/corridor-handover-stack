"""Strict leaf tests and frozen-parent hashes before native integration."""
from pathlib import Path
import os
import subprocess
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import write,digest,read
from research.mission_no_dasr_reference_v1.finalize import verify,verify_old

if __name__=='__main__':
    verify_old();verify()
    for key,h in read(ROOT/'research/mission_no_dasr_reference_v1/stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==h,key
    # Existing native runner expects this path; no earlier failed attempt exists here.
    out=HERE/'preflight_retry2';out.mkdir(exist_ok=False)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    p=subprocess.run([sys.executable,'-m','pytest',str(HERE/'test_solver.py'),'-q','-W','error',
        '--junitxml',str(out/'pytest.xml')],cwd=ROOT,env=env,capture_output=True,text=True)
    (out/'pytest.log').write_text(p.stdout+p.stderr,encoding='utf-8')
    write(out/'results.json',dict(passed=p.returncode==0,returncode=p.returncode,
        legacy_path_name_only=True,prior_failure_in_this_stage=False))
    assert p.returncode==0,p.stdout+p.stderr
    print(dict(passed=True),flush=True)
