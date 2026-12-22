"""Standard exact-real-model directional support; ordinary float evaluation."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Result:
    value: float
    gain: float
    sources: np.ndarray
    delivered: np.ndarray
    gains_tested: np.ndarray


def inputs(commands,radii,cache_lower,cache_upper,normal,beta,gain_interval):
    q,b,cl,ch,n,w = [np.asarray(x,float) for x in
                       (commands,radii,cache_lower,cache_upper,normal,beta)]
    if q.ndim!=2 or not len(q) or b.shape!=q.shape:
        raise ValueError('Nonempty matching horizon/coordinate arrays required')
    if cl.shape!=q.shape[1:] or ch.shape!=cl.shape or n.shape!=cl.shape or w.shape!=(len(q),):
        raise ValueError('Invalid cache, fixed normal or temporal weight shape')
    lo,hi = map(float,gain_interval)
    if any(not np.isfinite(x).all() for x in (q,b,cl,ch,n,w)) or not np.isfinite([lo,hi]).all():
        raise ValueError('Finite inputs required')
    if (b<0).any() or (w<0).any() or (cl>ch).any() or cl.min() < -1 or ch.max() > 1:
        raise ValueError('Nonnegative weights/radii and clipped cache required')
    if not 0<lo<=hi<=1 or np.abs(q).max()>1 or not np.linalg.norm(n)>0:
        raise ValueError('Normalized input, positive bounded gain and nonzero normal required')
    return q,b,cl,ch,n,w,lo,hi


def fixed_gain(commands,radii,cache_lower,cache_upper,normal,beta,gain,*,allow_hold=True):
    q,b,cl,ch,n,w,_,_ = inputs(commands,radii,cache_lower,cache_upper,normal,beta,(gain,gain))
    fresh = np.clip(gain*q-np.sign(n)*b,-1,1)
    initial = np.where(n>=0,cl,ch)
    delivered = np.empty_like(fresh)
    sources = np.empty(len(q),int)
    best,source = float(n@initial),-1
    for t in range(len(q)):
        candidate = float(n@fresh[t])
        if not allow_hold or candidate<best:
            best,source = candidate,t
        delivered[t] = initial if source<0 else fresh[source]
        sources[t] = source
    return Result(float(np.sum(w*(delivered@n))),float(gain),sources,delivered,np.array([gain]))


def gain_knots(q,b,n,lo,hi):
    points = [lo,hi]
    for t,axis in np.argwhere(q!=0):
        for level in (-1.,1.):
            value = (level+np.sign(n[axis])*b[t,axis])/q[t,axis]
            if lo<value<hi:
                points.append(float(value))
    return np.unique(points)


def support(commands,radii,cache_lower,cache_upper,normal,beta,gain_interval,*,allow_hold=True):
    q,b,cl,ch,n,w,lo,hi = inputs(commands,radii,cache_lower,cache_upper,normal,beta,gain_interval)
    knots = gain_knots(q,b,n,lo,hi)
    values = [fixed_gain(q,b,cl,ch,n,w,g,allow_hold=allow_hold) for g in knots]
    result = min(values,key=lambda r:r.value)
    result.gains_tested = knots
    return result
