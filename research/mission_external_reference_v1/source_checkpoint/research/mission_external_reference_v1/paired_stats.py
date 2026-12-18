"""Within-actor paired descriptors without shadowing the stdlib statistics."""
import numpy as np


def paired(rows_off,rows_on,indices):
    if len(rows_off)!=len(rows_on) or not rows_off:
        raise ValueError('Nonempty paired scenes are required')
    if any(a['episode']!=b['episode'] for a,b in zip(rows_off,rows_on)):
        raise ValueError('Episode order is part of the pairing')
    keys=[k for k in rows_off[0] if k not in ('episode','initial_contacts')]
    result={}
    for key in keys:
        off=np.array([r[key] for r in rows_off],float)
        on=np.array([r[key] for r in rows_on],float)
        if not np.isfinite(off).all() or not np.isfinite(on).all():
            raise ValueError('Do not silently drop nonfinite data')
        delta=on-off
        row=dict(off_mean=float(off.mean()),on_mean=float(on.mean()),on_minus_off_mean=float(delta.mean()),
            negative=int((delta<0).sum()),equal=int((delta==0).sum()),positive=int((delta>0).sum()),
            per_episode_delta=delta.tolist())
        if indices is not None:
            row['descriptive95_mean_delta']=np.quantile(delta[indices].mean(1),[.025,.975]).tolist()
        result[key]=row
    return result


def common_completed(rows_off,rows_on):
    selected=[(a,b) for a,b in zip(rows_off,rows_on) if a['completed'] and b['completed']]
    return dict(episodes=[a['episode'] for a,b in selected],
        descriptive=paired([a for a,b in selected],[b for a,b in selected],None) if selected else None)
