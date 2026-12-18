import numpy as np


def task_metrics(task, native):
    worlds, frames = task['reached'].shape
    first = np.full((worlds, 3), frames, int)
    accepted = np.zeros((worlds, 3), bool)
    for world in range(worlds):
        for stage in range(3):
            hits = np.flatnonzero(task['reached'][world] & (task['stage_before'][world] == stage))
            if len(hits):
                first[world, stage], accepted[world, stage] = int(hits[0])+1, True
    active = np.arange(frames)[None] < first[:, 2, None]
    force = (native['force_magnitude'] > 0).any((2, 3))
    return dict(first_A_B_C=first.tolist(), completed=accepted[:, 2].tolist(),
        force_contact_frames=(force & active).sum(1).tolist(),
        endpoint_contact_frames=((task['contact'] > 0) & active).sum(1).tolist(),
        all_horizon_force_frames=force.sum(1).tolist()), active
