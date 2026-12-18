import numpy as np
import pytest
from research.causal_capture_planning_reference_v1.planner import Config, HorizonProblem, validate, forecast, support_plane, plan_horizon
from research.nominal_dynamic_capture_reference_v1.model import rollout
from research.physical_clearance_audit_v1.geometry import sphere_box_gap, sphere_line_gap


def context():
    slots = np.stack((np.zeros(5), .18*(np.arange(5)-2)), -1)
    centers = np.array([[8., 8.], [-8., -8.], [0., 2.5], [0., -2.5]])
    angles = np.array([0., 0., 0., 0.])
    return dict(positions=slots*2, velocities=np.zeros((5, 2)), queue=np.zeros((5, 3, 2)),
        gains=np.ones(5), delays=np.zeros(5), slots=slots, target=np.zeros(2),
        wall_centers_history=np.stack((centers, centers)), wall_angles_history=np.stack((angles, angles)))


def test_public_interface_excludes_truth_and_extra_future_walls():
    c = context()
    validate(c)
    with pytest.raises(ValueError):
        validate(dict(c, true_gains=np.ones(5)))
    c['wall_centers_history'] = np.repeat(c['wall_centers_history'][:1], 3, axis=0)
    with pytest.raises(ValueError):
        validate(c)


def test_backward_difference_forecast_and_angle_wrap():
    c = context()
    c['wall_centers_history'][1] += np.array([.01, -.02])
    a = np.full((2, 4), np.pi-.01)
    a[1] = -np.pi+.01
    frames = np.array([0, 1, 4])
    p, theta = forecast(c['wall_centers_history'], a, frames)
    np.testing.assert_allclose(p, c['wall_centers_history'][1]+frames[:, None, None]*np.array([.01, -.02]))
    np.testing.assert_allclose(theta-a[1], frames[:, None]*np.full((1, 4), .02))


def test_supporting_planes_are_conservative_even_for_interior_guides():
    rng = np.random.default_rng(2026110401)
    for wall in range(4):
        for guide in (np.array([2., 2.]), np.zeros(2), np.array([.1, .1])):
            normal, support = support_plane(guide, np.zeros(2), .4, wall)
            tangent = np.array([-normal[1], normal[0]])
            points = (support+.07+.008)*normal+rng.uniform(-3, 3, (100, 1))*tangent
            function = sphere_box_gap if wall < 2 else sphere_line_gap
            assert function(points, np.zeros(2), .4).min() >= .008-1e-12


def test_lifted_predictions_match_independent_queue_rollout():
    c = context()
    rng = np.random.default_rng(2026110402)
    c.update(velocities=rng.normal(size=(5, 2))*.1, queue=rng.uniform(-1, 1, (5, 3, 2)),
             gains=np.array([.4, 1, .5, 1, .7]), delays=np.array([3, 0, 2, 0, 1]))
    h = 8
    model = HorizonProblem(c, h, Config())
    u = rng.uniform(-1, 1, (h, 5, 2))
    p, v = model.rollout(u)
    independent = rollout(c['positions'], c['velocities'], c['queue'], u, c['gains'], c['delays'])
    np.testing.assert_allclose(p[1:].reshape(h, 4, 5, 2)[:, :3], independent['subpositions'], atol=1e-14)
    np.testing.assert_allclose(v[1:].reshape(h, 4, 5, 2)[:, :3], independent['subvelocities'], atol=1e-14)


def test_fixed_nontrivial_safe_capture():
    c = context()
    assert np.linalg.norm(c['positions']-c['slots'], axis=-1).mean() > .16
    result, plan = plan_horizon(c, 12, config=Config(candidates=1))
    assert result['accepted'], result
    assert len(result['attempts']) == 8
    checked = HorizonProblem(c, 12, Config()).check(plan, c['slots'])
    assert checked['accepted']


def test_context_history_unchanged_by_poisoning_all_future_walls():
    from research.causal_capture_planning_reference_v1.screen import history_at
    rng = np.random.default_rng(2026110403)
    centers, angles = rng.normal(size=(40, 4, 2)), rng.normal(size=(40, 4))
    first = history_at(centers, angles, 10)
    centers[11:], angles[11:] = 1e6, -1e6
    second = history_at(centers, angles, 10)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
