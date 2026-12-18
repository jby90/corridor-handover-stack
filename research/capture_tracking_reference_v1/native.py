"""Native fixed-plan evaluator with a strictly observed p/v callback."""
import numpy as np
import torch
from research.stopped_event_checkpoint_v1.seal import ROOT
from research.native_substep_contact_v1.physics import make_world, ContactRecorder
from research.full_pair_physics_reference_v1.eligibility import installed as full_pairs
from research.canonical_contact_reference_v1.kernel import installed as canonical_contact
from research.mission_obstruction_audit_v1.geometry import padded_gaps
from research.causal_capture_native_probe_v1.replay import capture
from tcfm_mappo.heterogeneous_execution import HeterogeneousActuationChannel, FAULT_CONDITIONS


def replay(problem, trackers):
    n, h = len(trackers), len(trackers[0].nominal)
    world = make_world(np.asarray(problem['positions'], np.float32))
    for i, agent in enumerate(world.agents):
        agent.set_vel(torch.as_tensor(problem['velocities'][:, i], dtype=torch.float32), batch_index=None)
    channel = HeterogeneousActuationChannel(FAULT_CONDITIONS['dual_mixed'], h, n, 5, seed=934432)
    channel.gains = torch.as_tensor(problem['gains'], dtype=torch.float32)
    channel.delays = torch.as_tensor(problem['delays'], dtype=torch.long)
    channel.command_history = [torch.as_tensor(problem['queue'][:, :, t], dtype=torch.float32).clone() for t in range(3)]
    channel.previous_delivered = torch.as_tensor(problem['cache'], dtype=torch.float32).clone()
    channel.force_noise = torch.as_tensor(problem['noise'].transpose(1, 0, 2, 3).copy(), dtype=torch.float32)
    channel.hold_table = torch.as_tensor(problem['held'].transpose(1, 0, 2).copy(), dtype=torch.bool)
    positions, velocities, delivered, issued = [], [], [], []
    with full_pairs(), canonical_contact(), ContactRecorder(world, h) as recorder:
        for t in range(h):
            for w, wall in enumerate(world.landmarks):
                wall.set_pos(torch.as_tensor(problem['wall_centers'][:, t, w], dtype=torch.float32), batch_index=None)
                wall.set_rot(torch.as_tensor(problem['wall_angles'][:, t, w:w+1], dtype=torch.float32), batch_index=None)
            # No plant object, true parameter, cache or tape reaches the tracker.
            observed_p = torch.stack([a.state.pos for a in world.agents], 1).numpy().copy()
            observed_v = torch.stack([a.state.vel for a in world.agents], 1).numpy().copy()
            command = np.stack([tracker.command(observed_p[i], observed_v[i]) for i, tracker in enumerate(trackers)])
            force, _ = channel.apply(torch.as_tensor(command))
            actual_queue = np.stack([value.numpy() for value in channel.command_history[-3:]], axis=2)
            np.testing.assert_array_equal(np.stack([tracker.queue for tracker in trackers]), actual_queue)
            for i, agent in enumerate(world.agents):
                agent.state.force = force[:, i].clone()
            recorder.frame, recorder.substep = t, -1
            world.step()
            positions.append(torch.stack([a.state.pos for a in world.agents], 1).numpy().copy())
            velocities.append(torch.stack([a.state.vel for a in world.agents], 1).numpy().copy())
            delivered.append(force.numpy().copy())
            issued.append(command.copy())
    positions, velocities = np.stack(positions, 1), np.stack(velocities, 1)
    nodes = np.concatenate((recorder.positions, positions[:, :, None]), axis=2)
    literal, padded = padded_gaps(nodes, problem['wall_centers'][:, :, None], problem['wall_angles'][:, :, None])
    task = capture(positions, problem['directions'], problem['command'], problem['target'])
    return dict(positions=positions, velocities=velocities, delivered=np.stack(delivered, 1), issued=np.stack(issued, 1),
        subpositions=recorder.positions, literal_gaps=literal, padded_gaps=padded,
        contact=(padded < 0).any((-1, -2)), overlap=(literal < 0).any((-1, -2)), **task)
