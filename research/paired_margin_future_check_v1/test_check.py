from dataclasses import asdict
import numpy as np
import pytest
from tcfm_mappo.joint_queue_projection import JointQueueConfig
from research.paired_margin_future_check_v1.common import adjusted, jobs, SAMPLES
from research.paired_margin_future_check_v1.metrics import task_metrics
from research.current_policy_pair_pilot_v1.common import seed


@pytest.mark.parametrize('mm', [8, 18])
def test_config_only_clearance(mm):
    old = JointQueueConfig(clearance=.008)
    new = adjusted(old, mm)
    expected = asdict(old)
    expected['clearance'] = mm/1000
    assert asdict(new) == expected and old.clearance == .008


def test_unexpected_reference_rejected():
    with pytest.raises(AssertionError):
        adjusted(JointQueueConfig(), 18)


def test_manifest_balanced():
    items = jobs()
    assert len(items) == len({j['name'] for j in items}) == 16
    for sample in SAMPLES:
        assert {j['mm'] for j in items if j['sample'] == sample} == {8, 18}
    for gpu in (0, 1):
        assert sum(j['gpu'] == gpu and j['mm'] == 8 for j in items) == 4
        assert sum(j['gpu'] == gpu and j['mm'] == 18 for j in items) == 4


def test_new_future_seeds_are_disjoint():
    new = {seed(49, s) for s in SAMPLES}
    assert len(new) == 8 and not new.intersection(seed(49, s) for s in range(8))


@pytest.mark.parametrize('completed', [True, False])
def test_substep_contacts_acceptance_boundary_and_censoring(completed):
    task = dict(reached=np.array([[False, completed, False]]),
                stage_before=np.array([[2, 2, 2]]), contact=np.zeros((1, 3)))
    force = np.zeros((1, 3, 3, 1))
    force[0, 1, 2, 0] = .1
    force[0, 2, 0, 0] = .1
    metric, _ = task_metrics(task, dict(force_magnitude=force))
    assert metric['completed'] == [completed]
    assert metric['force_contact_frames'] == [1 if completed else 2]
    assert metric['endpoint_contact_frames'] == [0]
    assert metric['all_horizon_force_frames'] == [2]
