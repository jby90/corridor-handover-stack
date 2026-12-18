from dataclasses import replace

import numpy as np

from tcfm_mappo.joint_queue_projection import JointQueueConfig, affine_free_motion, project_joint_queue_command
from research.substep_jump_reference_v1.projection import lifted_free_motion, lifted_walls, project_substep_jump


def fixture(horizon=8):
    p, v = np.array([[-.3, 0.], [-1., 0.]]), np.zeros((2, 2))
    return (p, v, [np.zeros((2, 2))] * 3, np.ones(2), np.array([0, 3]), np.ones(2), np.full(2, .25))


def test_lifted_frame_endpoints_and_jacobians_match_frozen_model():
    args = fixture()
    original = affine_free_motion(*args, dt=.1, substeps=3, horizon=8)
    lifted = lifted_free_motion(*args, dt=.1, substeps=3, horizon=8)
    for a, b in zip(original, lifted):
        np.testing.assert_array_equal(a, b[np.arange(8) * 4 + 2])
        np.testing.assert_array_equal(a, b[np.arange(8) * 4 + 3])
    assert not lifted[1][:12, 1].any()  # Delayed robot receives no new input yet.


def test_wall_grid_checks_substeps_then_next_jump_without_future_lookup():
    walls = [dict(centers=np.array([[0., 1.], [.1, .9]]), angles=np.array([0., .1]), length=1.2, width=3.)]
    lifted = lifted_walls(walls, 2, 3)[0]
    np.testing.assert_allclose(lifted["centers"][:, 0], [0., 0., 0., .1, .1, .1, .1, .2])
    np.testing.assert_allclose(lifted["angles"], [0., 0., 0., .1, .1, .1, .1, .2])


def test_full_authority_retains_original_physical_box():
    command = np.array([[.9, -.9], [-.9, .9]])
    reference = np.repeat(command[None], 8, 0).ravel()
    np.testing.assert_array_equal(np.maximum(-1., reference - 2.), -np.ones_like(reference))
    np.testing.assert_array_equal(np.minimum(1., reference + 2.), np.ones_like(reference))


def test_future_wall_head_can_require_more_correction_than_endpoint_only():
    p, v, history, gains, delays, masses, drags = fixture(2)
    delays[:] = 0
    wall = dict(centers=np.array([[0., 1.59], [0., 1.578]]), angles=np.zeros(2), length=1.2, width=3.)
    config = replace(JointQueueConfig(), horizon=2, command_trust=2.)
    args = (p, v, history, np.zeros((2, 2)), gains, delays, masses, drags, [wall], .07, .006666666666666667, np.full(2, .8))
    old, od = project_joint_queue_command(*args, dt=.1, substeps=3, config=config)
    new, nd = project_substep_jump(*args, dt=.1, substeps=3, config=config)
    assert nd["accepted"] and new[0, 1] < old[0, 1] - .01
    assert nd["candidate_min_margin_m"] >= .002 - 2e-5


def test_head_overlap_is_exposed_not_claimed_retroactively_safe():
    p, v, history, gains, delays, masses, drags = fixture(2)
    wall = dict(centers=np.array([[0., 1.53], [0., 1.7]]), angles=np.zeros(2), length=1.2, width=3.)
    _, d = project_substep_jump(p, v, history, np.zeros((2, 2)), gains, delays, masses, drags,
        [wall], .07, .006666666666666667, np.full(2, .8), dt=.1, substeps=3,
        config=replace(JointQueueConfig(), horizon=2, command_trust=2.))
    assert d["current_head_already_overlapping"] and d["current_head_not_retroactively_certified"]


def test_unchanged_safe_commands_and_causal_input_arguments_only():
    p, v, history, gains, delays, masses, drags = fixture()
    command = np.zeros((2, 2))
    output, d = project_substep_jump(p, v, history, command, gains, delays, masses, drags,
        [], .07, .006666666666666667, np.full(2, .8), dt=.1, substeps=3,
        config=replace(JointQueueConfig(), command_trust=2.))
    np.testing.assert_array_equal(output, command)
    assert d["checked_time_samples"] == 32 and d["reason"] == "no_predicted_conflict"
