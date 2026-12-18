"""Preregister all jobs, audit bounded seed metadata and lock consumed code."""
from pathlib import Path
import json
import os
import subprocess
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,digest
from research.mission_factorial_reference_v1.finalize import verify,verify_old
from research.mission_external_reference_v1.design import jobs,seed_fields


def verify_history():
    verify_old();verify()
    for key,h in read(ROOT/'research/mission_factorial_reference_v1/stage_audit.json')['hashes'].items():
        assert digest(ROOT/key)==h,key


def registry():
    command=['rg','--files','research','results','--glob','*protocol*.json','--glob','*config*.json',
        '--glob','*spec*.json','--glob','!**/source_checkpoint/**']
    p=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    assert p.returncode==0,p.stderr
    candidates=[ROOT/line for line in p.stdout.splitlines() if line]
    desired={j[k] for j in jobs() for k in ('scene_seed','fault_seed')}
    parsed=0;fields=0;matches=[];skipped=[];hashed={}
    for path in candidates:
        if HERE in path.parents:continue
        if path.stat().st_size>2*1024**2:
            skipped.append(dict(path=str(path.relative_to(ROOT)),reason='metadata_size_above2MiB'));continue
        try:value=json.loads(path.read_text(encoding='utf-8-sig'))
        except (ValueError,UnicodeError) as e:
            skipped.append(dict(path=str(path.relative_to(ROOT)),reason=type(e).__name__));continue
        parsed+=1;hashed[str(path.relative_to(ROOT))]=digest(path)
        found=seed_fields(value);fields+=len(found)
        matches.extend(dict(path=str(path.relative_to(ROOT)),key='/'.join(key),value=v) for key,v in found if v in desired)
    return dict(complete=True,parsed_files=parsed,seed_fields_checked=fields,matches=matches,
        skipped=skipped,metadata_hashes=hashed,scope='protocol/config/spec filename JSON, <=2MiB, excluding checkpoints/current stage',
        universal_never_seen_configuration_proof=False)


if __name__=='__main__':
    verify_history()
    out=HERE/'preflight';out.mkdir(exist_ok=False)
    audit=registry();write(out/'seed_registry.json',audit)
    assert not audit['matches'],audit['matches']
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'src'))),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    p=subprocess.run([sys.executable,'-m','pytest',str(HERE/'test_design.py'),'-q','-W','error',
        '--junitxml',str(out/'pytest.xml')],cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (out/'pytest.log').write_text(p.stdout+p.stderr,encoding='utf-8')
    write(out/'results.json',dict(passed=p.returncode==0,returncode=p.returncode))
    assert p.returncode==0,p.stdout+p.stderr
    primary=read(ROOT/'results/c3mr_contact_mitigation_final_protocol_v1/protocol.json')
    write(HERE/'manifest.json',dict(kind='fixed_six_job_external_development_diagnostic',jobs=jobs(),
        actors=primary['actors'],reference_solver='research/mission_soft_restore_reference_v1/solver.py',
        fixed_jobs_before_outcomes=True,training_new=False,independent_confirmation=False))
    consumed=list(HERE.glob('*.py'))+list(HERE.glob('*.md'))+[HERE/'manifest.json',
        ROOT/'research/mission_clearance_reference_v1/run.py',ROOT/'research/mission_soft_restore_reference_v1/solver.py',
        ROOT/'research/mission_no_dasr_reference_v1/policy.py',ROOT/'scripts/run_c3mr_contact_mitigation_prospective.py']
    write(HERE/'source_lock.json',{str(p.relative_to(ROOT)):digest(p) for p in consumed})
    print(dict(passed=True,planned_jobs=6,native_tasks=288,metadata_files=audit['parsed_files']),flush=True)
