from types import SimpleNamespace
import pytest
from research.mppi_execution_reference_v1.finite_horizon import cap_branch


def env(step):
    return SimpleNamespace(scenario=SimpleNamespace(heterogeneous_channel=SimpleNamespace(step_index=step)))


def test_preserves_normal_steps_and_truncates_only_at_finite_boundary():
    def delegate(policy,env,codes,eligible,start_stage,fixed_target,steps,fallback_action):
        return {'steps':steps,'policy':policy}
    records=[];call=cap_branch(delegate,records)
    assert call('policy',env(10),None,None,None,None,12,None)=={'steps':12,'policy':'policy'}
    assert call('policy',env(592),None,None,None,None,12,None)['steps']==8
    assert call('policy',env(599),None,None,None,None,steps=12,fallback_action=None)['steps']==1
    assert all(r['current_step']+r['used_steps']<=600 for r in records)


def test_rejects_prediction_after_task_has_ended():
    def delegate(env,steps):raise AssertionError('Must not be called')
    with pytest.raises(RuntimeError,match='finite task end'):
        cap_branch(delegate,[])(env(600),steps=12)
