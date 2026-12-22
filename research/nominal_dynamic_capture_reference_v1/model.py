"""Explicit delay queue and native-style translation; no fault-truth access."""
import numpy as np


def delayed_force(command, queue, gains, delays):
    command, queue = np.asarray(command), np.asarray(queue)
    chosen = np.stack([command[r] if d==0 else queue[r, 3-int(d)]
                       for r, d in enumerate(delays)])
    return np.asarray(gains)[:, None]*chosen


def advance(position, velocity, force, clip=False):
    p, v = np.array(position, dtype=float), .75*np.array(velocity, dtype=float)
    pp, vv = [], []
    for _ in range(3):
        v = v+np.asarray(force)/30
        if clip:
            v = v*np.minimum(1., .8/np.maximum(np.linalg.norm(v, axis=-1), 1e-30))[..., None]
        p = p+v/30
        if clip:
            p = np.clip(p, -3., 3.)
        pp.append(p.copy()); vv.append(v.copy())
    return np.stack(pp), np.stack(vv)


def rollout(position, velocity, queue, commands, gains, delays):
    p, v, q = map(lambda x: np.array(x, dtype=float), (position, velocity, queue))
    positions, velocities, subpositions, subvelocities, forces = [p], [v], [], [], []
    for u in commands:
        f = delayed_force(u, q, gains, delays)
        pp, vv = advance(p, v, f)
        p, v = pp[-1], vv[-1]
        q = np.concatenate((q[:, 1:], u[:, None]), axis=1)
        positions.append(p); velocities.append(v)
        subpositions.append(pp); subvelocities.append(vv); forces.append(f)
    return dict(positions=np.stack(positions), velocities=np.stack(velocities),
        subpositions=np.stack(subpositions), subvelocities=np.stack(subvelocities),
        forces=np.stack(forces), final_queue=q)


def wall_plane(position, center, angle, wall):
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    half = np.array([.6, 1.5]) if wall<2 else np.array([3., 0.])
    local = rot.T@(np.asarray(position)-center)
    nearest = center+rot@np.clip(local, -half, half)
    normal = np.asarray(position)-nearest
    norm = np.linalg.norm(normal)
    if norm<=1e-12:
        raise ValueError('Initial center lies in obstacle; no supporting normal')
    normal /= norm
    support = normal@center+np.abs(normal@rot)@half
    return normal, support
