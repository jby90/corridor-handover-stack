from pathlib import Path
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
HERE=Path(__file__).resolve().parent.parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.strong_reference_seed_transfer_v1.common import read,write,digest


def verify_inventory(folder):
    files=read(folder/'inventory.json')['files']
    for name,h in files.items():assert digest(folder/name)==h,name
    return len(files)


def main():
    assert not (HERE/'inventory.json').exists()
    launch=read(HERE/'launch_results.json');assert launch['successful']
    assert all(r['terminal'] and r['returncode']==0 for r in launch['records'])
    report=read(HERE/'evaluation.json');assert report['complete']
    from research.formation_witness_quantifier_diagnostic_v1.seal import check_frozen
    older=check_frozen()
    counts=dict(latest_numerical=verify_inventory(ROOT/'research/formation_witness_quantifier_diagnostic_v1'),
        latest_negative_intake=verify_inventory(ROOT/'ideaspark_run/issued-action-planning'),
        older_numerical=sum(older.values()))
    tests=[HERE/'test_stage.py',HERE/'analysis/test_profile.py',HERE/'analysis/test_results.py']
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    run=subprocess.run([sys.executable,'-X','utf8','-m','pytest',*map(str,tests),
        '--import-mode=importlib','-q','--junitxml',str(HERE/'tests_final.xml')],
        cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (HERE/'tests_final.log').write_text(run.stdout+run.stderr,encoding='utf-8')
    assert run.returncode==0,run.stdout+run.stderr
    suites=list(ET.parse(HERE/'tests_final.xml').getroot().iter('testsuite'))
    n=sum(int(s.attrib['tests']) for s in suites);assert n==11
    assert not any(int(s.attrib.get(k,0)) for s in suites for k in ('errors','failures','skipped'))
    for p,h in report['input_sha256'].items():assert digest(ROOT/p)==h
    write(HERE/'stage_audit.json',dict(complete=True,fixed_full_jobs=2,new_native_episodes=96,
        root_calls=1200,completed=96,native_contact_frames=0,literal_overlap_frames=0,
        independent_confirmation=False,original_theory=False,independent_superiority=False,
        goal_achieved=False,required_exec_sessions_running=False,focused_tests=n,
        frozen_payload_counts_verified=counts,submillimeter_scene_frames=5,
        submillimeter_events_are_outcome_selected_uncertified_soft_recovery=True))
    files={str(p.relative_to(HERE)):digest(p) for p in sorted(HERE.rglob('*'))
        if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts
        and p.name not in ('inventory.json','continuation.json','live_processes.json')}
    write(HERE/'inventory.json',dict(files=files,file_count=len(files),
        exclusions=['inventory.json','continuation.json','live_processes.json','__pycache__','.pytest_cache']))
    print(dict(sealed=True,files=len(files),tests=n,verified_old_payloads=counts,goal_achieved=False))


if __name__=='__main__':main()
