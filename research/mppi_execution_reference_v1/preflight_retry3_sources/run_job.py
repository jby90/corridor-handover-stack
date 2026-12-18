"""Fixed root-only proposal job; never invoked by import."""
import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECORD_KEYS = {'nominal', 'proposed', 'final', 'known_healthy', 'cache_lower',
               'cache_upper', 'gains', 'delays', 'elapsed_seconds',
               'meanMCplan_spread', 'frame', 'policy'}
sys.path[:0] = [str(ROOT), str(ROOT/'src')]
from research.mission_external_reference_v1 import run_job as external
from research.probabilistic_hold_reference_v1.run import read, write, load, digest
from research.mppi_execution_reference_v1.revision import RUNS,PREFLIGHT,SOURCE_LOCK
from research.mppi_execution_reference_v1.finite_horizon import cap_branch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('arm', choices=('identity', 'mppi'))
    arm = parser.parse_args().arm
    assert read(PREFLIGHT/'results.json')['passed']
    for key,expected in read(SOURCE_LOCK).items():
        assert digest(ROOT/key)==expected,key
    external.verify_history()
    for key, expected in read(external.HERE/'source_lock.json').items():
        assert digest(ROOT/key) == expected, key
    manifest = read(external.HERE/'manifest.json')
    actor = next(a for a in manifest['actors'] if a['label'] == 'actor_seed22')
    assert digest(ROOT/actor['run']/'final_actor.pt') == actor['actor_sha256']
    for key,expected in read(SOURCE_LOCK).items():
        assert digest(ROOT/key)==expected,key
    primary = read(ROOT/'results/c3mr_contact_mitigation_final_protocol_v1/protocol.json')
    external.parent.base.run_pilot.verify_protocol(primary)
    job = dict(id=arm, actor='actor_seed22', scene_seed=10429173,
               fault_seed=20429173, episodes=48, horizon=600, DASR_enabled=False)
    out = RUNS/arm
    out.mkdir(parents=True, exist_ok=False)
    (out/'preflight').mkdir()
    write(out/'preflight/results.json', dict(passed=True,
          referenced_preflight=str(PREFLIGHT/'results.json'),
          referenced_preflight_sha256=digest(PREFLIGHT/'results.json')))
    write(out/'job.json', dict(job=job, actor=actor, protocol_sha256=digest(HERE/'PROTOCOL.md')))
    from research.mppi_execution_reference_v1.adapter import MppiProposal
    parent = external.parent
    original = parent.BufferedScenario
    wrappers = []
    branch_records=[]
    instance=parent.base.run_pilot.instance
    original_branch=instance.branch_rollout_by_code

    class ProposalScenario(original):
        def make_world(self, *args, **kwargs):
            world = super().make_world(*args, **kwargs)
            wrapper = MppiProposal(self, self.joint_adapter, arm == 'mppi',world)
            self.heterogeneous_channel.apply = wrapper
            wrappers.append(wrapper)
            return world

    try:
        parent.BufferedScenario = ProposalScenario
        instance.branch_rollout_by_code=cap_branch(original_branch,branch_records,600)
        with external.installed(parent, out, external.project_with_restoration, job) as (policies, specs, delegate):
            parent.main()
            assert len(policies) == len(specs) == len(wrappers) == 1
            policy = policies[0]
            assert type(policy.delegate) is delegate
            assert all(specs[0][k] == job[k] for k in ('actor','scene_seed','fault_seed','episodes','horizon'))
            assert len(policy.rows) == 600 and len({r['scenario_id'] for r in policy.rows}) == 1
            assert policy.delegate.calls == 600
            returns = np.stack([r['action'] for r in policy.rows], axis=1)
            task = load(next((out/'native_run/strongest_arm').glob('task_preserving*.npz')))
            np.testing.assert_array_equal(returns, task['actor_action'])
            np.savez_compressed(out/'native_run/policy_returns.npz', actions=returns)
            write(out/'native_run/policy_audit.json', dict(complete=True, job=job,
                  actual_specification=specs[0], root_delegate_calls=600,
                  policy_return_log_exact=True, extra_network_calls=0, actor_sha256=actor['actor_sha256']))
            assert wrappers[0].calls == 600 and len(wrappers[0].records) == 600
    finally:
        parent.BufferedScenario = original
        instance.branch_rollout_by_code=original_branch
        write(out/'cmr_horizon_caps.json',dict(complete=True,
            calls=len(branch_records),capped_calls=sum(r['used_steps']<r['requested_steps'] for r in branch_records),
            capped_rows=[r for r in branch_records if r['used_steps']<r['requested_steps']],
            all_branch_ends_within_task=all(r['current_step']+r['used_steps']<=600 for r in branch_records)))
        for index, wrapper in enumerate(wrappers):
            rows = wrapper.records
            if rows:
                keys = set(rows[0])
                assert keys == RECORD_KEYS, keys
                assert all(set(row) == keys for row in rows)
                arrays = {key: np.stack([row[key] for row in rows]) for key in keys}
                assert all(a.dtype != object for a in arrays.values())
                np.savez_compressed(out/f'mpc_records_{index}.npz', **arrays)
            write(out/f'mpc_metadata_{index}.json', dict(calls=wrapper.calls, records=len(rows),
                  enabled=arm == 'mppi', root_controller_only=True,
                  upstream_commit='e04a569cd4215e705f9013145c496fc59cb25ed6',
                  upstream_core_unchanged=True, control_noise_shared_across_E_M=True,
                  per_world_weights_independent=True, model_shocks_independent_E_M=True,
                  role_source='healthy-consistency classifier; not true faults',
                  unknown_role_prior=dict(hold_probability=.15, sigma=.04),
                  record_fields=sorted(RECORD_KEYS),
                  CMR_forks_original_projection=True, approximate_planner_model_interface=True,
                  CMR_branch_horizon_capped_by_remaining_task_frames=True,
                  complete_PSF=False, original_theory=False, independent_confirmation=False))
    external.verify_history()
    for key, expected in read(external.HERE/'source_lock.json').items():
        assert digest(ROOT/key) == expected, key
    assert digest(ROOT/actor['run']/'final_actor.pt') == actor['actor_sha256']

    for key, expected in read(SOURCE_LOCK).items():
        assert digest(ROOT/key) == expected, key


if __name__ == '__main__':
    main()
