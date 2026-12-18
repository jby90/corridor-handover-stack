import numpy as np

from research.public_model_validation_native_v1.common import ROOT
from research.fresh_scenario_control_reference_v1.controller import candidates,selected_plans,work


def test_candidates_ties_and_material_guard():
    selected = np.ones((2,12,5,2),np.float32)
    shifted = selected*.5
    nominal = np.zeros((2,5,2),np.float32)
    plans = candidates(selected,shifted,nominal)
    values = np.ones((2,32,4))
    final,choice = selected_plans(plans,values)
    np.testing.assert_array_equal(choice,[0,0])
    np.testing.assert_array_equal(final,selected)
    values[0,:,1] = .98
    values[1,:,2] = .995
    final,choice = selected_plans(plans,values)
    np.testing.assert_array_equal(choice,[1,0])
    np.testing.assert_array_equal(final[0],shifted[0])


def test_sampling_core_count_not_total_work_claim():
    a,b = work(1024,False),work(992,True)
    assert a['sampling_plus_validation_rollouts']==b['sampling_plus_validation_rollouts']==4096
    assert a['refinement_gradient_rollouts']==b['refinement_gradient_rollouts']==32
    assert b['auxiliary_setup_and_bookkeeping_not_in_these_counts']
