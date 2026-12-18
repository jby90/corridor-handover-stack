import numpy as np
import pytest
from research.capture_tracking_reference_v1.controller import Tracker, maps, feedback
from research.causal_capture_planning_reference_v1.test_planner import context
from research.nominal_dynamic_capture_reference_v1.model import rollout


def test_all_delays_map_matches_independent_queue_integrator():
    rng = np.random.default_rng(2026110308)
    for delay in range(4):
        a, b = maps(.4, delay)
        state = rng.normal(size=(5, 5, 2))*.1
        u = rng.uniform(-1, 1, (5, 2))
        ref = rollout(state[:, 0], state[:, 1], state[:, 2:], u[None], np.full(5, .4), np.full(5, delay))
        actual = np.einsum('ij,nja->nia', a, state)+b[:, 0][None, :, None]*u[:, None]
        expected = np.concatenate((ref['positions'][-1, :, None], ref['velocities'][-1, :, None], ref['final_queue']), axis=1)
        np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_nominal_dare_stability_for_each_delay_and_public_gain_range():
    for gain in (.2, .4, 1.):
        for delay in range(4):
            k, audit = feedback(gain, delay)
            assert k.shape == (5,) and audit['residual'] < 1e-8 and audit['spectral_radius'] < 1


def test_zero_feedback_and_owned_queue_are_exact():
    c, rng = context(), np.random.default_rng(2026110309)
    nominal = rng.uniform(-1, 1, (8, 5, 2))
    tracker = Tracker(c, nominal, enabled=False)
    for t in range(8):
        u = tracker.command(c['positions']+t, c['velocities']-.1*t)
        np.testing.assert_array_equal(u, nominal[t].astype(np.float32))
        np.testing.assert_array_equal(tracker.queue[:, -1], u)
    with pytest.raises(RuntimeError):
        tracker.command(c['positions'], c['velocities'])


def test_first_command_matches_and_measured_perturbation_changes_next_command():
    c = context()
    nominal = np.zeros((8, 5, 2))
    a, b = Tracker(c, nominal, enabled=True), Tracker(c, nominal, enabled=True)
    np.testing.assert_array_equal(a.command(c['positions'], c['velocities']), nominal[0])
    b.command(c['positions'], c['velocities'])
    perturbed = a.command(c['positions']+.01, c['velocities'])
    unperturbed = b.command(c['positions'], c['velocities'])
    assert np.linalg.norm(perturbed-unperturbed) > 0
    assert np.abs(perturbed).max() <= 1


def test_hidden_state_keys_rejected():
    with pytest.raises(ValueError):
        Tracker(dict(context(), true_cache=np.zeros((5, 2))), np.zeros((8, 5, 2)), enabled=True)
