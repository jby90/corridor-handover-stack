from pathlib import Path
import sys
import json
import numpy as np
HERE=Path(__file__).resolve().parent.parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from research.strong_reference_seed_transfer_v1.common import JOBS,read,write,digest,own_hashes
from research.strong_reference_seed_transfer_v1.analysis.profile import attribution
from research.mission_clearance_reference_v1.metrics import evaluate,active_mask


def compare_tapes(a,b):
    # Actuation actions/cache differ; only fixed external inputs are paired.
    for k in ('gains','delays','held','noise'):
        np.testing.assert_array_equal(a[2][k],b[2][k])
    for k in ('centers','angles'):
        np.testing.assert_array_equal(a[3][k],b[3][k])
    for k in ('initial_positions','waypoint_positions','task_commands','initial_contacts'):
        np.testing.assert_array_equal(a[1][k],b[1][k])


def main():
    assert not (HERE/'evaluation.json').exists()
    launch=read(HERE/'launch_results.json')
    assert launch['complete'] and launch['successful']
    report=dict(complete=False,jobs={},failures=[],original_theory=False,
        independent_superiority=False,goal_achieved=False,new_method=False,
        fresh_confirmation_cohort=False,actor_and_scene_changes_are_confounded=True)
    inputs={}
    for label in JOBS:
        folder=HERE/'runs'/label
        assert read(folder/'result.json')['complete']
        assert read(folder/'job.json')['source_sha256']==own_hashes()
        native=folder/'native_run/strongest_arm'
        old=ROOT/'research/mission_external_reference_v1/runs'/(label+'_off')/'native_run/strongest_arm'
        current=evaluate(native);previous=evaluate(old)
        compare_tapes(current,previous)
        done,first,active=active_mask(current[1]['complete'])
        oldfirst=active_mask(previous[1]['complete'])[1]
        with np.load(folder/'mpc_records.npz') as z:
            assert z['frame'].shape==(600,48)
            np.testing.assert_array_equal(z['frame'],np.repeat(np.arange(600)[:,None],48,axis=1))
            assert np.all(z['policy']==1)
            runtime=z['elapsed_seconds'][:,0]
            np.testing.assert_array_equal(z['final'].transpose(1,0,2,3),current[2]['intended'])
        with np.load(folder/'refinement.npz') as z:
            assert len(z['selected_cost'])==600
            tolerance=np.maximum(1e-6,np.abs(z['proposal_cost'])*1e-6)
            assert np.all(z['selected_cost']<=z['proposal_cost']+tolerance)
        delta=first-oldfirst
        report['jobs'][label]=dict(canonical=current[0],
            weaker_same_job_reference=previous[0],
            capped_frame_delta_vs_weaker=dict(mean=float(delta.mean()),
                median=float(np.median(delta)),faster=int((delta<0).sum()),
                same=int((delta==0).sum()),slower=int((delta>0).sum()),per_episode=delta.tolist()),
            exogenous_tapes_and_initial_task_states_exact=True,
            profile=attribution(current[1],current[2],active),
            runtime=dict(median=float(np.median(runtime)),p95=float(np.quantile(runtime,.95)),
                total=float(runtime.sum()),concurrent_descriptive_only=True))
        for root in (native,old):
            for p in root.glob('*.npz'):inputs[str(p.relative_to(ROOT))]=digest(p)
    for p,expected in inputs.items():assert digest(ROOT/p)==expected
    report.update(complete=True,input_sha256=inputs)
    write(HERE/'evaluation.json',report)
    print(json.dumps({k:{'canonical':v['canonical']|{'per_episode':'retained in JSON'},
        'stages':v['profile']['stages'],'delta_vs_weaker':v['capped_frame_delta_vs_weaker']['mean']}
        for k,v in report['jobs'].items()},indent=2))


if __name__=='__main__':main()
