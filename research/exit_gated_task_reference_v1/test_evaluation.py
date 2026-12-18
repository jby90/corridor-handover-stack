from pathlib import Path
import json
import numpy as np
from research.exit_gated_task_reference_v1.evaluate import same,prefix_audit

HERE=Path(__file__).resolve().parent


def test_byte_check_detects_signed_zero_and_dtype_difference():
    assert not same(np.array([0.],np.float32),np.array([-0.],np.float32))
    assert not same(np.array([0.],np.float32),np.array([0.],np.float64))


def test_prefix_audit_does_not_require_same_postintervention_trajectory():
    old_task={k:np.zeros((48,600),np.float32) for k in ('actor_action','stage_before','reached','complete','distance','exact_error')}
    old_task['positions']=np.zeros((48,601,5,2),np.float32)
    new_task={k:v.copy() for k,v in old_task.items()}
    new_task['positions'][:,3:]=1
    for k in ('reached','complete','distance','exact_error'):new_task[k][:,2:]=1
    mpc={k:np.zeros((600,48),np.float32) for k in ('proposed','final','gains','delays','cache_lower','cache_upper')}
    ref=dict(cost=np.zeros((600,48),np.float32))
    gates=np.zeros((48,600),bool);gates[:,2:]=True
    rows=prefix_audit(old_task,new_task,mpc,mpc,ref,ref,gates)
    assert all(r['first_gate_frame']==2 for r in rows)


def test_real_full_pair_and_prefix_scope():
    z=json.loads((HERE/'evaluation.json').read_text(encoding='utf-8'))
    assert z['complete'] and z['exact_exogenous_and_wall_pairing']
    assert z['raw']['metrics']['completed']==48 and z['raw']['metrics']['native_contact_frames']==0
    for arm in ('gated_hinge','gated_exact'):
        assert len(z['prefixes'][arm])==48
        assert all(all(r['checks'].values()) for r in z['prefixes'][arm])
        assert len(z['paired_arrival_deltas'][arm]['per_scene'])==48
        assert sum(z['paired_arrival_deltas'][arm][k] for k in ('faster','same','slower'))==48
    assert z['consumed_development_cohort'] and not z['independent_confirmation']
    assert not z['original_theory'] and not z['goal_achieved']
