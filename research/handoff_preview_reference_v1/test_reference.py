import numpy as np
import pytest
from research.causal_capture_planning_reference_v1.test_planner import context
from research.capture_full_mission_reference_v1.test_bridge import inputs as frozen_inputs
from research.nominal_dynamic_capture_reference_v1.model import rollout
from research.handoff_preview_reference_v1.planner import PreviewProblem, Config, plan_handoff, next_waypoint
from research.handoff_preview_reference_v1.bridge import Bridge


def inputs():
    c, task = frozen_inputs()
    task['next_target'] = np.array([[1., 0.]])
    return c, task


def warm(bridge, c, meta):
    base = np.zeros((bridge.e, 5, 2))
    bridge.modify(base, c, frame=0, **dict(meta, stage=np.zeros(bridge.e, int), previous_stage=np.zeros(bridge.e, int)))
    bridge.commit(base)


def test_public_schema_and_next_waypoint_validation():
    c = context()
    with pytest.raises(ValueError):
        PreviewProblem(dict(c, true_gains=np.ones(5)), 12, [1., 0.])
    for invalid in ([1.], [1., np.nan], np.ones((5, 2))):
        with pytest.raises(ValueError):
            next_waypoint(invalid)


def test_lifted_full_preview_matches_independent_queue_model():
    c = context()
    rng = np.random.default_rng(2026110312)
    c.update(velocities=rng.normal(size=(5, 2))*.05, queue=rng.uniform(-1, 1, (5, 3, 2)),
        gains=np.array([.4, 1., .6, 1., .5]), delays=np.array([3, 0, 2, 0, 1]))
    model = PreviewProblem(c, 4, [1., 0.])
    u = rng.uniform(-.5, .5, (16, 5, 2))
    p, v = model.rollout(u)
    independent = rollout(c['positions'], c['velocities'], c['queue'], u, c['gains'], c['delays'])
    np.testing.assert_allclose(p[1:].reshape(16, 4, 5, 2)[:, :3], independent['subpositions'], atol=1e-14)
    np.testing.assert_allclose(v[1:].reshape(16, 4, 5, 2)[:, :3], independent['subvelocities'], atol=1e-14)
    np.testing.assert_allclose(p[16], independent['positions'][4], atol=1e-14)


def test_B_acceptance_is_at_H_not_at_end_of_preview():
    c = context()
    c['positions'] = c['slots'].copy()
    model = PreviewProblem(c, 4, [1., 0.])
    plan = np.zeros((16, 5, 2)); plan[4:, :, 0] = 1
    check = model.check(plan, c['slots'])
    assert check['accepted'] and check['capture_node'] == 16
    assert check['center_distance'] < 1e-14
    assert np.linalg.norm(model.rollout(plan)[0][-1].mean(0)) > .16


def test_continuation_score_uses_declared_C_waypoint():
    c = context()
    c['positions'] = c['slots'].copy()
    plan = np.zeros((16, 5, 2)); plan[4:, :, 0] = 1
    right = PreviewProblem(c, 4, [1., 0.]).check(plan, c['slots'])
    left = PreviewProblem(c, 4, [-1., 0.]).check(plan, c['slots'])
    assert right['selection_cost'] < left['selection_cost']


def test_nontrivial_safe_preview_solve_and_owned_prefix():
    c = context()
    result, prefix = plan_handoff(c, 12, [1., 0.], config=Config(candidates=1, iterations=2))
    assert result['accepted'], result
    full = np.asarray(result['selected_preview_commands'])
    assert full.shape == (24, 5, 2) and prefix.shape == (12, 5, 2)
    np.testing.assert_array_equal(prefix, full[:12])
    assert len(result['attempts']) == 4


def test_actual_issued_commit_and_public_next_target_forwarding():
    received = []
    def planner(payload):
        received.append(payload)
        return dict(accepted=True), np.full((payload[1], 5, 2), .1)
    c, meta = inputs()
    bridge = Bridge(1, planner=planner)
    warm(bridge, c, meta)
    u = bridge.modify(np.zeros((1, 5, 2)), c, frame=1, **meta)
    np.testing.assert_array_equal(received[0][2], meta['next_target'][0])
    final = u.copy(); final[0, 0] = .02
    bridge.commit(final)
    np.testing.assert_array_equal(bridge.active[0].queue[:, -1], final[0])
    c['queue'] = bridge.active[0].queue[None].copy()
    bridge.modify(np.zeros((1, 5, 2)), c, frame=2, **dict(meta, stage=np.full(1, 2)))
    assert not bridge.active and bridge.events[-1]['reason'] == 'stage_changed'


def test_inactive_identity_and_no_false_A_to_B_activation():
    c, meta = inputs()
    bridge = Bridge(1, planner=lambda payload: pytest.fail('Unexpected planning'))
    warm(bridge, c, meta)
    base = np.zeros((1, 5, 2))
    out = bridge.modify(base, c, frame=1, **dict(meta, previous_stage=np.zeros(1, int)))
    assert out is base and not bridge.events
    bridge.commit(out)


def test_routing_expiry_and_no_outcome_dependent_retry():
    calls = []
    def planner(payload):
        calls.append(payload[1])
        if payload[1] == 12:
            return dict(accepted=False), None
        return dict(accepted=True), np.full((20, 5, 2), .1)
    c, meta = inputs()
    bridge = Bridge(1, planner=planner)
    warm(bridge, c, meta)
    base = np.zeros((1, 5, 2))
    for frame in range(1, 23):
        u = bridge.modify(base, c, frame=frame, **meta)
        bridge.commit(u)
        c['queue'] = np.concatenate((c['queue'][:, :, 1:], u[:, :, None]), axis=2)
    assert calls == [12, 20] and not bridge.active
    assert bridge.events[-1]['reason'] == 'plan_exhausted'
