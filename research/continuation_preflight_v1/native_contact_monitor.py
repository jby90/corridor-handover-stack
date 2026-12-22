"""Reuse native VMAS overlap semantics; no new dynamics or safety guarantee."""
import torch
from vmas.simulator.core import Agent, Box, Landmark, Line, Sphere, World


class NativeContactMonitor:
    def __init__(self, batch, *, n_agents=5, radius=.07, length=1.2, wall_width=3., device="cpu"):
        if batch < 1 or n_agents < 2:
            raise ValueError("Nonempty batch and at least two robots required")
        self.world = World(batch, device=device, dim_c=0)
        self.device = device
        self.wall_width = wall_width
        for index in range(n_agents):
            self.world.add_agent(Agent(name=f"robot_{index}", shape=Sphere(radius=radius), collide=True))
        self.walls = []
        for index in range(4):
            shape = Box(length=length, width=wall_width) if index < 2 else Line(length=6.)
            wall = Landmark(name=f"wall_{index}", shape=shape, collide=True, movable=False)
            self.world.add_landmark(wall)
            self.walls.append(wall)

    @torch.no_grad()
    def count(self, positions, centers, directions, widths):
        positions, centers, directions, widths = [torch.as_tensor(x, device=self.device,
            dtype=torch.float32) for x in (positions, centers, directions, widths)]
        batch = self.world.batch_dim
        if positions.shape != (batch, len(self.world.agents), 2):
            raise ValueError("Position shape does not match the declared world")
        if centers.shape != (batch, 2) or directions.shape != (batch, 2) or widths.shape != (batch,):
            raise ValueError("Invalid wall pose shapes")
        if not all(torch.isfinite(x).all() for x in (positions, centers, directions, widths)):
            raise ValueError("Nonfinite geometry")
        for index, agent in enumerate(self.world.agents):
            agent.set_pos(positions[:, index], batch_index=None)
        normal = torch.stack((-directions[:, 1], directions[:, 0]), dim=-1)
        distance = widths/2 + self.wall_width/2
        rotation = torch.atan2(directions[:, 1], directions[:, 0]).unsqueeze(-1)
        for index, sign in enumerate((1., -1.)):
            self.walls[index].set_pos(centers + sign*distance[:, None]*normal, batch_index=None)
            self.walls[index].set_rot(rotation, batch_index=None)
        for index, y in ((2, 3.), (3, -3.)):
            self.walls[index].set_pos(torch.tensor([0., y], device=self.device), batch_index=None)
        count = torch.zeros(batch, device=self.device)
        for index, left in enumerate(self.world.agents):
            for right in self.world.agents[index+1:]:
                count += self.world.is_overlapping(left, right).float()
            for wall in self.walls:
                count += self.world.is_overlapping(left, wall).float()
        return count
