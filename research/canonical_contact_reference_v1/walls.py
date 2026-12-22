"""Select physical walls, not non-colliding waypoint landmarks."""
import torch


def snapshot(scenario):
    if len(scenario.walls) != 4:
        raise ValueError('Four physical walls required')
    centers = torch.stack([wall.state.pos for wall in scenario.walls], 1).detach().cpu().numpy().copy()
    angles = torch.stack([wall.state.rot[:, 0] for wall in scenario.walls], 1).detach().cpu().numpy().copy()
    return centers, angles
