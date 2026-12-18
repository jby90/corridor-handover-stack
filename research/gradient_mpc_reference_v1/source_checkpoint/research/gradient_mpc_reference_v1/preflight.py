from pathlib import Path
import argparse
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.gradient_mpc_reference_v1.common import history,read,write,digest
from research.mppi_execution_reference_v1.preflight import OLDER


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--label',default='preflight');args=parser.parse_args()
    assert args.label.replace('_','').isalnum()
    history();out=HERE/args.label;out.mkdir(exist_ok=False)
    names=(*OLDER,'mppi_execution_reference_v1','mppi_open_calibration_v1',
        'mppi_transfer_reference_v1','mppi_solver_diagnostic_v1',HERE.name)
    tests=[p for name in names for p in sorted((ROOT/'research'/name).glob('test_*.py'))]
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),PYTHONUTF8='1',
        PYTHONIOENCODING='utf-8',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    result=subprocess.run([sys.executable,'-X','utf8','-m','pytest',*map(str,tests),
        '--import-mode=importlib','-q','-W','error','--junitxml',str(out/'pytest.xml')],
        cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (out/'pytest.log').write_text(result.stdout+result.stderr,encoding='utf-8')
    suites=list(ET.parse(out/'pytest.xml').getroot().iter('testsuite'))
    count=sum(int(r.attrib['tests']) for r in suites)
    passed=result.returncode==0 and count==388 and not any(int(r.attrib.get(k,0))
        for r in suites for k in ('errors','failures','skipped'))
    write(out/'results.json',dict(passed=passed,tests=count,returncode=result.returncode,original_theory=False))
    assert passed,result.stdout+result.stderr
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.md'))+[out/'results.json']
    lock=out/'source_lock.json';write(lock,{str(p.relative_to(ROOT)):digest(p) for p in paths})
    history();write(HERE/'approved_preflight.json',dict(result=str((out/'results.json').relative_to(ROOT)),
        result_sha256=digest(out/'results.json'),source_lock=str(lock.relative_to(ROOT))))
    print(dict(passed=True,tests=count),flush=True)
