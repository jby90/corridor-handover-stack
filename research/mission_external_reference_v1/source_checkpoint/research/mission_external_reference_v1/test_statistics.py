import numpy as np
import pytest
from research.mission_external_reference_v1.paired_stats import paired,common_completed


def test_failed_completion_is_retained_in_capped_primary_and_separated_in_common_pairs():
    off=[dict(episode=0,completed=False,first_arrival_capped_frames=600,native_contact_frames=3),
        dict(episode=1,completed=True,first_arrival_capped_frames=300,native_contact_frames=0)]
    on=[dict(episode=0,completed=True,first_arrival_capped_frames=400,native_contact_frames=0),
        dict(episode=1,completed=True,first_arrival_capped_frames=320,native_contact_frames=0)]
    d=paired(off,on,np.array([[0,1],[1,0]]))
    assert d['first_arrival_capped_frames']['on_minus_off_mean']==-90.
    assert d['completed']['on_minus_off_mean']==.5
    assert common_completed(off,on)['episodes']==[1]


def test_paired_statistics_refuse_reordered_or_nonfinite_episodes():
    a=[dict(episode=0,completed=True,value=1.)]
    with pytest.raises(ValueError):paired(a,[dict(episode=1,completed=True,value=1.)],None)
    with pytest.raises(ValueError):paired(a,[dict(episode=0,completed=True,value=float('nan'))],None)
