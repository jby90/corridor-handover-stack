import numpy as np


def constrained_point(suu, suf, retained, edges):
    suu, suf = np.asarray(suu), np.asarray(suf)
    if suu.shape != suf.shape or retained.shape[:-1] != suu.shape or suu.shape[-1] != 4:
        raise ValueError('Four-delay sufficient statistics and gain-cell grid required')
    if np.any(suu <= 0) or not np.isfinite(suu).all() or not np.isfinite(suf).all():
        raise ValueError('Finite statistics and positive quadratic coefficient required')
    if not retained.any((-1,-2)).all():
        raise ValueError('At least one retained candidate per queried robot required')
    gain = np.clip((suf/suu)[...,None],edges[:-1],edges[1:])
    cost = suu[...,None]*gain*gain-2*suf[...,None]*gain
    flat = np.where(retained,cost,np.inf).reshape(*suu.shape[:-1],-1)
    best = flat.argmin(-1)
    cells = retained.shape[-1]
    d,c = best//cells,best%cells
    value = np.take_along_axis(gain.reshape(*suu.shape[:-1],-1),best[...,None],-1)[...,0]
    return value.astype(np.float32),d.astype(np.int64),np.take_along_axis(flat,best[...,None],-1)[...,0]
