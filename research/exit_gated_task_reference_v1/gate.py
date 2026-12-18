"""Current measured geometry only; re-evaluated without a latch."""
import numpy as np

EXIT_THRESHOLD=.6+.07+4/600


def exit_gate(context):
    p=np.asarray(context['positions'])
    centers=np.asarray(context['wall_centers'])
    angles=np.asarray(context['wall_angles'])
    if p.ndim!=3 or p.shape[1:]!=(5,2) or centers.shape[0]!=len(p) or angles.shape[0]!=len(p):
        raise ValueError('Original five-robot batch context required')
    if not np.isfinite(p).all() or not np.isfinite(centers[:,0,:2]).all() or not np.isfinite(angles[:,0,:2]).all():
        raise ValueError('Nonfinite measured geometry')
    if not np.array_equal(angles[:,0,0],angles[:,0,1]):
        raise ValueError('Corridor walls must be parallel')
    center=centers[:,0,:2].mean(1)
    angle=angles[:,0,0]
    direction=np.stack((np.cos(angle),np.sin(angle)),-1)
    rear=((p-center[:,None])*direction[:,None]).sum(-1).min(-1)
    return rear>EXIT_THRESHOLD,rear
