from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch

from tcfm_mappo import joint_queue_projection as legacy, joint_queue_execution as execution
from research.substep_jump_reference_v1.projection import project_substep_jump


def test_reference_does_not_read_previous_force_or_hidden_fault_tables(monkeypatch):
    class Channel:
        command_history = []

        def apply(self, sent):
            return sent.clone(), {}

        def __getattr__(self, name):
            if name in ("previous_delivered", "force_noise", "hold_table", "base_gains", "base_delays", "failed_mask"):
                raise AssertionError("Forbidden planning information: " + name)
            raise AttributeError(name)

    agents = [SimpleNamespace(state=SimpleNamespace(pos=torch.tensor([[i * .4, 0.]]), vel=torch.zeros(1, 2)),
                              mass=1., drag=.25, max_speed=.8) for i in range(2)]
    scenario = SimpleNamespace(world=SimpleNamespace(agents=agents, _drag=.25, dt=.1, _substeps=3),
        heterogeneous_channel=Channel(), agent_radius=.07,
        _compensation_parameters=lambda: (torch.ones(1, 2), torch.zeros((1, 2), dtype=torch.long)))
    monkeypatch.setattr(execution, "measured_future_walls", lambda *_: [])
    monkeypatch.setattr(execution, "project_joint_queue_command", project_substep_jump)
    adapter = execution.CausalJointQueueAdapter(scenario, replace(legacy.JointQueueConfig(), command_trust=2.))
    command = torch.zeros(1, 2, 2)
    result, _ = adapter(command)
    torch.testing.assert_close(result, command)
    assert adapter.trace[0]["checked_time_samples"] == 32


def test_lifted_solver_leaves_frozen_model_global_binding_unchanged():
    before = legacy.affine_free_motion
    p, v, u = np.array([[0., 0.], [.4, 0.]]), np.zeros((2, 2)), np.zeros((2, 2))
    project_substep_jump(p, v, [], u, np.ones(2), np.zeros(2, int), np.ones(2), np.full(2, .25),
        [], .07, .006666666666666667, np.full(2, .8), dt=.1, substeps=3,
        config=replace(legacy.JointQueueConfig(), command_trust=2.))
    assert legacy.affine_free_motion is before


def test_native_force_pair_layout_includes_disabled_markers_but_not_their_forces():
    from vmas.simulator.core import Landmark, Sphere
    from research.native_substep_contact_v1.physics import make_world, ContactRecorder
    world = make_world(np.array([[[-1., 0.], [1., 0.]]]))
    marker = Landmark(name="waypoint_mark_0", shape=Sphere(.045), collide=False, movable=False)
    world.add_landmark(marker)
    marker.set_pos(torch.tensor([-1., 0.]), batch_index=None)
    for i, wall in enumerate(world.landmarks[:4]):
        wall.set_pos(torch.tensor([2., 2.]), batch_index=None)
    for agent in world.agents:
        agent.state.force = torch.zeros((1, 2))
    with ContactRecorder(world, 1) as record:
        world.step()
    assert record.magnitudes.shape[-1] == 1 + 2 * 5
    assert not record.magnitudes[..., [5, 10]].any()
