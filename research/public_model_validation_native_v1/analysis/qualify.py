import runpy
import numpy as np

from research.public_model_validation_native_v1.common import HERE,JOBS,verify,read,write,hashes
from research.held_prefix_counterfactual_v1.common import load
from research.fresh_scenario_control_reference_v1.controller import candidates
from research.stopped_event_checkpoint_v1.seal import tests


if __name__ == '__main__':
    verify()
    tests(HERE/'tests.xml',2)
    for gpu in (0,1):
        gate = read(HERE/f'preflight_gpu{gpu}.json')
        assert gate['passed'] and gate['files']==hashes()
    arms = {}
    for name in JOBS:
        folder = HERE/'runs'/name
        assert read(folder/'result.json')['complete']
        validation,mpc,bridge,refinement = [load(folder/(k+'.npz')) for k in
            ('validation','mpc_records','capture_bridge_trace','refinement')]
        assert validation['choice'].shape==(600,6)
        for key in ('pre_validation_plan','final_plan','validation_means'):
            assert np.isfinite(validation[key]).all(),(name,key)
        assert np.abs(validation['final_plan']).max()<=1
        np.testing.assert_array_equal(validation['final_plan'][:,:,0],bridge['mpc_proposed'])
        for t in range(600):
            before = validation['final_plan'][t-1] if t else np.repeat(mpc['nominal'][t,:,None],12,axis=1)
            shifted = np.roll(before,-1,axis=1).copy()
            shifted[:,-1] = 0
            plans = candidates(validation['pre_validation_plan'][t],shifted,mpc['nominal'][t])
            choice = validation['choice'][t]
            np.testing.assert_array_equal(plans[np.arange(6),choice],validation['final_plan'][t])
            if name=='validated992':
                means = validation['validation_means'][t]
                best = means.argmin(-1)
                expected = np.where(means[:,0]-means[np.arange(6),best]>.01,best,0)
                np.testing.assert_array_equal(choice,expected)
        assert np.all(refinement['selected_cost']<=refinement['proposal_cost']+
            np.maximum(1e-6,np.abs(refinement['proposal_cost'])*1e-6))
        if name=='validated992':
            assert load(folder/'validation_rng.npz')['states'].shape[0]==600
        assert len(read(folder/'timing.json'))==600
        arms[name] = dict(all600_candidate_choice_and_full_plan_commits_exact=True,
            all600_prevalidation_refinement_guards_valid=True,
            prevalidation_guard_not_a_claim_about_postvalidation_cost=True)
    write(HERE/'analysis/qualification_audit.json',dict(complete=True,arms=arms,
        actual_native_MPC_fields_checked=['gains','delays','cache','hold_probability','sigma'],
        other_public_context_fields_use_unchanged_source_adapter=True,
        fresh_score_recomputation_scope='two actual six-scene contexts per GPU; not all600 fresh model scores',
        all600_selected_full_plan_and_real_final_prefix_scope_verified=True,
        unique_unit_tests=2,required_exec_sessions_running=False,required_agents_running=False,
        original_theory=False,independent_superiority=False,goal_achieved=False))
    runpy.run_module('research.public_model_validation_native_v1.finalize',run_name='__main__')
