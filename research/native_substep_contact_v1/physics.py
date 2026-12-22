"""Native physical replay recorder; passive, pairwise, and root-world scoped."""
import numpy as np
import torch
from vmas.simulator.core import Agent, Box, Landmark, Line, Sphere, World


def make_world(positions):
    world = World(len(positions), "cpu", dt=.1, substeps=3, drag=.25, x_semidim=3., y_semidim=3.)
    for i in range(positions.shape[1]):
        a = Agent(name=f"agent_{i}", shape=Sphere(.07), collide=True, max_speed=.8)
        world.add_agent(a)
        a.set_pos(torch.tensor(positions[:, i], dtype=torch.float32), batch_index=None)
    for i in range(4):
        w = Landmark(name=f"wall_{i}", shape=Box(length=1.2, width=3.) if i < 2 else Line(6.),
                     collide=True, movable=False, rotatable=False)
        world.add_landmark(w)
    return world


class ContactRecorder:
    def __init__(self, world, horizon):
        self.world = world
        agents, walls = world.agents, world.landmarks
        self.pairs = [(a, b) for i, a in enumerate(agents) for b in agents[i + 1:]]
        self.pairs += [(a, b) for a in agents for b in walls]
        self.indices = {frozenset((id(a), id(b))): k for k, (a, b) in enumerate(self.pairs)}
        self.magnitudes = np.zeros((world.batch_dim, horizon, 3, len(self.pairs)), np.float32)
        self.positions = np.empty((world.batch_dim, horizon, 3, len(agents), 2), np.float32)
        self.frame, self.substep, self.group = 0, -1, None

    def __enter__(self):
        monitor = self
        names = ("_apply_vectorized_enviornment_force", "_get_constraint_forces",
                 "_sphere_sphere_vectorized_collision", "_sphere_line_vectorized_collision", "_box_sphere_vectorized_collision")
        self.saved = {name: getattr(World, name) for name in names}

        def environment(world):
            if world is monitor.world:
                monitor.substep += 1
                monitor.positions[:, monitor.frame, monitor.substep] = torch.stack([a.state.pos for a in world.agents], 1).numpy()
            return monitor.saved["_apply_vectorized_enviornment_force"](world)

        def constraints(world, *args, **kwargs):
            result = monitor.saved["_get_constraint_forces"](world, *args, **kwargs)
            if world is monitor.world and monitor.group is not None:
                values = torch.linalg.vector_norm(result[0], dim=-1).detach().numpy()
                assert values.shape == (world.batch_dim, len(monitor.group))
                for i, index in enumerate(monitor.group):
                    current = monitor.magnitudes[:, monitor.frame, monitor.substep, index]
                    monitor.magnitudes[:, monitor.frame, monitor.substep, index] = np.maximum(current, values[:, i])
            return result

        def group_wrapper(name):
            def wrapped(world, pairs):
                if world is not monitor.world:
                    return monitor.saved[name](world, pairs)
                prior = monitor.group
                monitor.group = [monitor.indices[frozenset((id(a), id(b)))] for a, b in pairs]
                try:
                    return monitor.saved[name](world, pairs)
                finally:
                    monitor.group = prior
            return wrapped

        World._apply_vectorized_enviornment_force = environment
        World._get_constraint_forces = constraints
        for name in names[2:]:
            setattr(World, name, group_wrapper(name))
        return self

    def __exit__(self, *unused):
        for name, function in self.saved.items():
            setattr(World, name, function)
