"""Preserve old freezes and lock tested calibration sources before any grid."""
from pathlib import Path
import argparse
import os
import subprocess
import sys
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest
from research.mppi_execution_reference_v1.preflight import history as older_history,OLDER


def history():
    older_history()
    old=ROOT/'research/mppi_execution_reference_v1'
    for key,expected in read(old/'stage_audit.json')['hashes'].items():assert digest(ROOT/key)==expected,key


def source_gate():
    approved=read(HERE/'approved_preflight.json')
    assert read(ROOT/approved['result'])['passed']
    assert digest(ROOT/approved['result'])==approved['result_sha256']
    for key,expected in read(ROOT/approved['source_lock']).items():assert digest(ROOT/key)==expected,key


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--label',default='preflight');args=parser.parse_args()
    assert args.label.replace('_','').isalnum()
    history();out=HERE/args.label;out.mkdir(exist_ok=False)
    stages=(*OLDER,'mppi_execution_reference_v1',HERE.name)
    tests=[p for name in stages for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),PYTHONUTF8='1',PYTHONIOENCODING='utf-8',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    result=subprocess.run([sys.executable,'-X','utf8','-m','pytest',*map(str,tests),'--import-mode=importlib','-q','-W','error',
        '--junitxml',str(out/'pytest.xml')],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (out/'pytest.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    suites=list(ET.parse(out/'pytest.xml').getroot().iter('testsuite'))
    count=sum(int(r.attrib['tests']) for r in suites)
    passed=result.returncode==0 and count==376 and not any(int(r.attrib.get(k,0)) for r in suites for k in ('errors','failures','skipped'))
    write(out/'results.json',dict(passed=passed,tests=count,returncode=result.returncode,original_theory=False))
    assert passed,result.stdout+result.stderr
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.md'))+[out/'results.json']
    lock=out/'source_lock.json';write(lock,{str(p.relative_to(ROOT)):digest(p) for p in paths})
    history()
    write(HERE/'approved_preflight.json',dict(result=str((out/'results.json').relative_to(ROOT)),
        result_sha256=digest(out/'results.json'),source_lock=str(lock.relative_to(ROOT))))
    print(dict(passed=True,tests=count),flush=True)
