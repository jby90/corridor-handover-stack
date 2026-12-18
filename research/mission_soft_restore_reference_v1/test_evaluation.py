import numpy as np
import pytest
from research.mission_soft_restore_reference_v1.evaluate import check_pairing


def test_pairing_rejects_fault_change_and_allows_closed_loop_state_change():
    keys=('initial_positions','waypoint_positions','task_commands','corridor_center','corridor_direction',
        'corridor_width_batch','observed_corridor_width','conservative_corridor_width','dynamic_start_width',
        'dynamic_min_width','dynamic_close_start','base_corridor_center','base_corridor_direction','challenge_shift','challenge_angle')
    a={k:np.zeros((1,2)) for k in keys}
    a['actor_action']=np.zeros((1,2,5,6));a['positions']=np.zeros((1,3,5,2))
    b={k:v.copy() for k,v in a.items()};b['actor_action'][:,1]=1.;b['positions'][:,1:]=1.
    e={k:np.zeros((1,2,5)) for k in ('gains','delays','held','noise')}
    f={k:v.copy() for k,v in e.items()}
    w={k:np.zeros((1,2,4)) for k in ('centers','angles')}
    check_pairing(a,b,e,f,w,w)
    f['held'][0,1,0]=1
    with pytest.raises(AssertionError):
        check_pairing(a,b,e,f,w,w)
