"""Evaluate only after the entire fixed six-job batch has become terminal."""
from pathlib import Path
import sys
import hashlib
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.probabilistic_hold_reference_v1.run import read,write,load,digest
from research.mission_clearance_reference_v1.metrics import evaluate
from research.mission_soft_restore_reference_v1.evaluate import check_pairing
from research.mission_factorial_reference_v1.evaluate import diagnostic
from research.mission_external_reference_v1.paired_stats import paired,common_completed


def fingerprints(task):
    keys=('initial_positions','waypoint_positions','corridor_center','corridor_direction','corridor_width_batch',
        'dynamic_start_width','dynamic_min_width','dynamic_close_start','challenge_shift','challenge_angle')
    rows=[]
    for ep in range(48):
        h=hashlib.sha256()
        for key in keys:
            a=np.ascontiguousarray(task[key][ep])
            h.update(key.encode());h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
        rows.append(h.hexdigest())
    return rows


def main():
    batch=read(HERE/'runs/results.json');manifest=read(HERE/'manifest.json')
    assert batch['complete'] and batch['all_six_jobs_attempted'] and len(batch['records'])==6
    out=HERE/'evaluation';out.mkdir(exist_ok=False)
    if not batch['all_jobs_successful']:
        write(out/'incomplete_batch.json',dict(complete=False,all_jobs_attempted=True,records=batch['records'],
            missing_jobs_not_silently_dropped=True,objective_achieved=False))
        raise RuntimeError('Native runtime failures retained; no complete paired efficacy claim is possible')
    paths=[Path(__file__),HERE/'paired_stats.py',HERE/'PROTOCOL.md',HERE/'manifest.json',HERE/'runs/results.json']
    for job in manifest['jobs']:
        root=HERE/'runs'/job['id']
        paths+=list((root/'native_run').rglob('*.npz'))
        paths+=[root/'job.json',root/'native_run/results.json',root/'native_run/policy_audit.json',
            root/'native_run/strongest_arm/joint_projection.json']
    old=load(next((ROOT/'research/mission_clearance_reference_v1/native_run/strongest_arm').glob('task_preserving*.npz')))
    paths.append(next((ROOT/'research/mission_clearance_reference_v1/native_run/strongest_arm').glob('task_preserving*.npz')))
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths};write(out/'source_lock.json',hashes)
    old_fingerprints=set(fingerprints(old));actors=[];configuration=None
    rng=np.random.default_rng(106022)
    for actor in manifest['actors']:
        label=actor['label'];cells={};tasks={};folders={};sigs={}
        for arm,enabled in (('off',False),('on',True)):
            job=next(j for j in manifest['jobs'] if j['actor']==label and j['DASR_enabled']==enabled)
            root=HERE/'runs'/job['id'];folder=root/'native_run/strongest_arm'
            run=read(root/'native_run/results.json');audit=read(root/'native_run/policy_audit.json')
            assert run['complete'] and run['root_calls']==600
            assert audit['job']==job and audit['DASR_enabled']==enabled and audit['root_delegate_calls']==600
            assert audit['policy_return_log_exact'] and audit['actor_sha256']==actor['actor_sha256']
            assert audit['delegate_name']==('ResidualPolicyAction' if enabled else 'ActorOnlyPolicy')
            assert all(audit['actual_specification'][k]==job[k] for k in ('actor','scene_seed','fault_seed','episodes','horizon'))
            if configuration is None:configuration=run['configuration']
            assert run['configuration']==configuration
            cells[arm]=evaluate(folder);tasks[arm]=cells[arm][1];folders[arm]=folder
            returns=load(root/'native_run/policy_returns.npz')['actions']
            np.testing.assert_array_equal(returns,tasks[arm]['actor_action'])
            sigs[arm]=fingerprints(tasks[arm])
        check_pairing(tasks['off'],tasks['on'],cells['off'][2],cells['on'][2],cells['off'][3],cells['on'][3])
        assert sigs['off']==sigs['on']
        off,on=cells['off'][0],cells['on'][0]
        indices=rng.integers(0,48,(10000,48))
        actors.append(dict(actor=label,off=off,on=on,paired=paired(off['per_episode'],on['per_episode'],indices),
            common_completed=common_completed(off['per_episode'],on['per_episode']),
            exact_scene_fault_wall_pairing=True,configuration=configuration,scene_fingerprints=sigs['off'],
            duplicate_joint_scene_fingerprints_vs_previous48=sum(s in old_fingerprints for s in sigs['off']),
            diagnostics={arm:diagnostic(folders[arm],tasks[arm]) for arm in ('off','on')}))
    totals={}
    for arm in ('off','on'):
        totals[arm]={key:sum(a[arm][key] for a in actors) for key in ('episodes','completed','native_contact_frames',
            'native_contact_episodes','native_contact_free_completions','literal_overlap_frames','literal_overlap_episodes')}
        totals[arm]['mean_first_arrival_capped_frames']=float(np.mean([a[arm]['mean_first_arrival_capped_frames'] for a in actors]))
    result=dict(complete=True,all_six_native_jobs_complete=True,planned_native_tasks=288,paired_scenes=144,actor_count=3,
        actors=actors,totals=totals,scene_fault_wall_pairing_exact=True,configurations_exact=True,
        fresh_seed_metadata_audit='preflight/seed_registry.json',
        joint_scene_fingerprint_scope='ten recorded reset context fields vs previous48 only, not entire historical archive',
        bootstrap=dict(base_seed=106022,actual_seed='successive within-actor draws from the fixed106022 generator',resamples=10000,
            within_actor_scene_paired_only=True,training_seed_population_test=False),
        prospective_development_diagnostic=True,independent_confirmatory_trial=False,new_training=False,
        original_theory=False,objective_achieved=False,non_real_time=True,simulator='VMAS native, NOT Gazebo or hardware',
        complete_PC_BF_reproduction=False,universal_safety_guarantee=False)
    assert hashes=={str(p.relative_to(ROOT)):digest(p) for p in paths}
    write(out/'results.json',result)
    print(dict(complete=True,totals=totals),flush=True)
    print([dict(actor=a['actor'],off_completed=a['off']['completed'],on_completed=a['on']['completed'],
        off_contacts=a['off']['native_contact_frames'],on_contacts=a['on']['native_contact_frames'],
        off_mean_steps=a['off']['mean_first_arrival_capped_frames'],on_mean_steps=a['on']['mean_first_arrival_capped_frames'])
        for a in actors],flush=True)


if __name__=='__main__':main()
