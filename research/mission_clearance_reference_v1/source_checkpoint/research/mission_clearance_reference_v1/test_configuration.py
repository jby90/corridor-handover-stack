from dataclasses import asdict,replace
from tcfm_mappo.joint_queue_projection import JointQueueConfig
from research.mission_clearance_reference_v1.configuration import buffered_config


def test_only_clearance_changes_and_original_config_not_mutated():
    old=replace(JointQueueConfig(),command_trust=2.)
    new=buffered_config(old)
    expected=asdict(old);expected['clearance']=.008
    assert asdict(new)==expected
    assert old.clearance==.002 and new is not old
