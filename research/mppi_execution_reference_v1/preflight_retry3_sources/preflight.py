"""Strict model/RNG/source gates before fixed whole-mission development jobs."""
from pathlib import Path
import hashlib
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest
from research.uncapped_projection_reference_v1.run import OLDER as PRIOR
from research.uncapped_projection_reference_v1.finalize import verify
from research.mppi_execution_reference_v1.revision import PREFLIGHT,SOURCE_LOCK
OLDER=(*PRIOR,'uncapped_projection_reference_v1')


def history():
    verify()
    for key,value in read(ROOT/'research/uncapped_projection_reference_v1/stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==value,key


if __name__=='__main__':
    history();out=PREFLIGHT;out.mkdir(exist_ok=False)
    manifest=read(HERE/'upstream_manifest.json')
    for row in manifest['records']:
        assert digest(HERE/manifest['directory']/row['path'])==row['sha256']
    tests=[p for name in (*OLDER,HERE.name) for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    p=subprocess.run([sys.executable,'-m','pytest',*map(str,tests),'--import-mode=importlib','-q','-W','error',
                      '--junitxml',str(out/'pytest.xml')],cwd=ROOT,env=env,capture_output=True,text=True,
                     encoding='utf-8',errors='replace')
    (out/'pytest.log').write_text(p.stdout+p.stderr,encoding='utf-8')
    suites=list(ET.parse(out/'pytest.xml').getroot().iter('testsuite'))
    count=sum(int(x.attrib['tests']) for x in suites)
    passed=p.returncode==0 and count==369 and not any(int(x.attrib.get(k,0)) for x in suites for k in ('errors','failures','skipped'))
    write(out/'results.json',dict(passed=passed,tests=count,returncode=p.returncode,
        original_theory=False,new_efficacy_runs_so_far=0))
    assert passed,p.stdout+p.stderr
    import torch
    write(out/'runtime.json',dict(python=sys.version,torch=torch.__version__,GPU_count=torch.cuda.device_count(),
        GPU_name=torch.cuda.get_device_name(0),actual_MPPI_core='unchanged pinned upstream MPPI_Batched',
        compiler_used=False,no_frozen_environment_dependency_install=True))
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.md'))+[HERE/'upstream_manifest.json',out/'results.json']
    paths += [p for folder in ('upstream_retry2','.deps') for p in (HERE/folder).rglob('*')
              if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.txt','.toml')]
    write(SOURCE_LOCK,{str(p.relative_to(ROOT)):digest(p) for p in paths})
    history()
    print(dict(passed=True,tests=count,upstream_commit=manifest['commit'],GPU=torch.cuda.get_device_name(0)),flush=True)
