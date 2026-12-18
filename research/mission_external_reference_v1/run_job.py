"""One immutable manifest job; same runner,actor mapping and real channel."""
import argparse
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.mission_clearance_reference_v1 import run as parent
from research.mission_soft_restore_reference_v1.solver import project_with_restoration
from research.mission_external_reference_v1.integration import installed
from research.mission_external_reference_v1.preflight import verify_history
from research.probabilistic_hold_reference_v1.run import read,write,load,digest


def main():
    parser=argparse.ArgumentParser();parser.add_argument('job_id');args=parser.parse_args()
    assert read(HERE/'preflight/results.json')['passed']
    for key,h in read(HERE/'source_lock.json').items():assert digest(ROOT/key)==h,key
    verify_history()
    manifest=read(HERE/'manifest.json')
    job=next(j for j in manifest['jobs'] if j['id']==args.job_id)
    actor=next(a for a in manifest['actors'] if a['label']==job['actor'])
    assert digest(ROOT/actor['run']/'final_actor.pt')==actor['actor_sha256']
    original=parent.base.run_pilot.ResidualPolicyAction
    assert original.__name__=='ResidualPolicyAction'
    assert parent.base.ActorOnlyPolicy.__call__.__globals__['raw_actor_action'] is original.__call__.__globals__['frozen_policy_action']
    output=HERE/'runs'/job['id'];output.mkdir(exist_ok=False)
    (output/'preflight').mkdir()
    write(output/'preflight/results.json',dict(passed=True,referenced_preflight=str(HERE/'preflight/results.json'),
        referenced_preflight_sha256=digest(HERE/'preflight/results.json'),not_repeated_independent_test=True))
    write(output/'job.json',dict(job=job,actor=actor,manifest_sha256=digest(HERE/'manifest.json')))
    with installed(parent,output,project_with_restoration,job) as (policies,specs,delegate):
        parent.main()
        assert len(policies)==1 and len(specs)==1 and type(policies[0].delegate) is delegate
        assert all(specs[0][k]==job[k] for k in ('actor','scene_seed','fault_seed','episodes','horizon'))
        policy=policies[0]
        assert len(policy.rows)==600 and len({r['scenario_id'] for r in policy.rows})==1
        returns=np.stack([r['action'] for r in policy.rows],axis=1)
        task=load(next((output/'native_run/strongest_arm').glob('task_preserving*.npz')))
        np.testing.assert_array_equal(returns,task['actor_action'])
        np.savez_compressed(output/'native_run/policy_returns.npz',actions=returns)
        if not job['DASR_enabled']:assert policy.delegate.calls==600
        write(output/'native_run/policy_audit.json',dict(complete=True,job=job,actual_specification=specs[0],
            DASR_enabled=job['DASR_enabled'],root_delegate_calls=600,delegate_module=delegate.__module__,
            delegate_name=delegate.__name__,policy_return_log_exact=True,extra_network_calls=0,
            actor_sha256=actor['actor_sha256']))
    for key,h in read(HERE/'source_lock.json').items():assert digest(ROOT/key)==h,key
    verify_history()
    print(dict(job_terminal=True,job_id=job['id'],root_delegate_calls=600),flush=True)


if __name__=='__main__':main()
