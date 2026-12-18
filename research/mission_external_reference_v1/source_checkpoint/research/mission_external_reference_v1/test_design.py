from types import SimpleNamespace
import numpy as np
import pytest
import torch
from research.mission_external_reference_v1.design import jobs,specification,seed_fields
from research.mission_external_reference_v1.integration import installed


def test_all_six_jobs_are_fixed_paired_and_actor_scene_distinct():
    js=jobs()
    assert len(js)==6 and len({j['id'] for j in js})==6
    for a,b in zip(js[::2],js[1::2]):
        assert not a['DASR_enabled'] and b['DASR_enabled']
        assert all(a[k]==b[k] for k in ('actor','scene_seed','fault_seed','episodes','horizon'))
    assert len({j['scene_seed'] for j in js})==3


def test_specification_changes_only_declared_fields_without_mutation():
    old=dict(actor='actor_seed22',scene_seed=8421004,fault_seed=9421004,episodes=48,horizon=600,
        gate=dict(horizon=8),planner=dict(maximum_rounds=6,soft_wall_seconds=20.))
    new=specification(old,jobs()[4])
    assert new['actor']=='actor_seed11' and old['scene_seed']==8421004
    assert new['gate']==old['gate'] and new['planner']==old['planner']
    new['gate']['horizon']=9
    assert old['gate']['horizon']==8


def test_seed_registry_reads_structured_keys_not_float_or_boolean_substrings():
    x=dict(scene_seed=10429173,other=0.10429173,child=[dict(fault_seed=20429173),dict(scene_seed=True)])
    assert seed_fields(x)==[(('scene_seed',),10429173),(('child','0','fault_seed'),20429173)]


def test_runtime_selection_calls_requested_delegate_once_and_forwards_actual_spec():
    action=torch.zeros((1,5,6));calls=[];runs=[]
    class On:
        def __init__(self,*a):pass
        def __call__(self,*a):calls.append('on');return action
    class Off(On):
        def __call__(self,*a):calls.append('off');return action
    def run(*args):runs.append(args);return 'ok'
    parent=SimpleNamespace(HERE='old',base=SimpleNamespace(project_substep_jump='hard',ActorOnlyPolicy=Off,
        run_pilot=SimpleNamespace(ResidualPolicyAction=On,run=run)))
    for job in jobs()[:2]:
        with installed(parent,'new','soft',job) as (policies,specs,delegate):
            p=parent.base.run_pilot.ResidualPolicyAction()
            assert p(None,None,object()) is action
            assert len(policies)==1 and len(p.rows)==1
            template=dict(actor='x',scene_seed=1,fault_seed=2,episodes=48,horizon=600)
            assert parent.base.run_pilot.run('legacy',template,None,None,'folder')=='ok'
            assert specs[0]['scene_seed']==job['scene_seed']
    assert calls==['off','on'] and len(runs)==2
    assert parent.HERE=='old' and parent.base.run_pilot.run is run


def test_runtime_bindings_restore_after_failure():
    token=object()
    p=SimpleNamespace(HERE='old',base=SimpleNamespace(project_substep_jump='hard',ActorOnlyPolicy=token,
        run_pilot=SimpleNamespace(ResidualPolicyAction=token,run=token)))
    with pytest.raises(RuntimeError):
        with installed(p,'new','soft',jobs()[0]):raise RuntimeError('test')
    assert p.HERE=='old' and p.base.run_pilot.ResidualPolicyAction is token
    assert p.base.run_pilot.run is token
