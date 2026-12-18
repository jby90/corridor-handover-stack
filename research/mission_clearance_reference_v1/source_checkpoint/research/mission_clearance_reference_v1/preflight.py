"""Check the parameter-only change before native replay."""
from pathlib import Path
import os
import subprocess
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import write


def main():
    out=HERE/'preflight'
    out.mkdir(exist_ok=False)
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))))
    p=subprocess.run([sys.executable,'-m','pytest',str(HERE/'test_configuration.py'),'--import-mode=importlib','-q','-W','error'],
        cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (out/'pytest.log').write_text(p.stdout+p.stderr,encoding='utf-8')
    write(out/'results.json',dict(passed=p.returncode==0))
    print(p.stdout+p.stderr,flush=True)
    assert p.returncode==0


if __name__=='__main__':
    main()
