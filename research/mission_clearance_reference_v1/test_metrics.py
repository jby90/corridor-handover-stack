import numpy as np
from research.mission_clearance_reference_v1.metrics import active_mask,command_proxies


def test_first_completion_scope_and_failure_cap_without_latching_log():
    done,first,active=active_mask(np.array([[False,True,False],[False,False,False]]))
    np.testing.assert_array_equal(done,[True,False])
    np.testing.assert_array_equal(first,[2,3])
    np.testing.assert_array_equal(active,[[True,True,False],[True,True,True]])


def test_command_proxies_include_zero_reset_boundary_and_no_postdone_frames():
    u=np.ones((1,3,5,2));u[:,2]=100.
    p=command_proxies(dict(intended=u,delivered=u*.5),np.array([[True,True,False]]))
    assert p['issued_command_square_sum'].tolist()==[20.]
    assert p['delivered_force_square_sum'].tolist()==[5.]
    assert p['issued_command_change_square_sum'].tolist()==[10.]
