"""Independent finite-horizon global MILP, not a controller or new formulation."""
import time
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds,LinearConstraint,milp


def solve(commands,radii,cache_lower,cache_upper,weights,gain_interval,*,allow_hold=True):
    q,b,cl,ch,w = [np.asarray(x,float) for x in (commands,radii,cache_lower,cache_upper,weights)]
    if q.ndim!=2 or not len(q) or q.shape!=b.shape or q.shape!=w.shape or cl.shape!=q.shape[1:] or ch.shape!=cl.shape:
        raise ValueError('Matching finite horizon arrays required')
    lo,hi = map(float,gain_interval)
    if any(not np.isfinite(x).all() for x in (q,b,cl,ch,w)) or not 0<lo<=hi<=1:
        raise ValueError('Finite arrays and positive bounded gain required')
    if (b<0).any() or (cl>ch).any() or cl.min() < -1 or ch.max()>1 or np.abs(q).max()>1:
        raise ValueError('Invalid clipped channel support')
    h,d = q.shape
    lower,upper,integer = [],[],[]

    def variables(shape,lb,ub,integral=0):
        start = len(lower)
        size = int(np.prod(shape))
        lower.extend(np.broadcast_to(lb,shape).reshape(-1).tolist())
        upper.extend(np.broadcast_to(ub,shape).reshape(-1).tolist())
        integer.extend([integral]*size)
        return np.arange(start,start+size).reshape(shape)

    g = int(variables((1,),lo,hi)[0])
    initial = variables((d,),cl,ch)
    eta = variables((h,d),-b,b)
    zlow,zhi = np.minimum(lo*q,hi*q)-b,np.maximum(lo*q,hi*q)+b
    z = variables((h,d),zlow,zhi)
    refresh = variables((h,d),-1,1)
    delivered = variables((h,d),-1,1)
    hold = variables((h,),0,1 if allow_hold else 0,1)
    regions = variables((h,d,3),0,1,1)
    rows,rlower,rupper = [],[],[]

    def row(coefficients,lb=-np.inf,ub=np.inf):
        rows.append(coefficients)
        rlower.append(lb)
        rupper.append(ub)

    for t in range(h):
        for j in range(d):
            zi,ei,yi,fi = map(int,(z[t,j],eta[t,j],refresh[t,j],delivered[t,j]))
            li,mi,ui = map(int,regions[t,j])
            ht = int(hold[t])
            previous = int(initial[j] if t==0 else delivered[t-1,j])
            row({zi:1,g:-q[t,j],ei:-1},0,0)
            row({li:1,mi:1,ui:1},1,1)
            mlow,mhigh = max(0.,zhi[t,j]+1),max(0.,1-zlow[t,j])
            row({zi:1,li:mlow},ub=mlow-1)
            row({yi:1,li:2},ub=1)
            row({zi:1,ui:-mhigh},lb=1-mhigh)
            row({yi:1,ui:-2},lb=-1)
            mlower,mupper = max(0.,-1-zlow[t,j]),max(0.,zhi[t,j]-1)
            row({zi:1,mi:-mlower},lb=-1-mlower)
            row({zi:1,mi:mupper},ub=1+mupper)
            mplus,mminus = max(0.,1-zlow[t,j]),max(0.,1+zhi[t,j])
            row({yi:1,zi:-1,mi:mplus},ub=mplus)
            row({yi:1,zi:-1,mi:-mminus},lb=-mminus)
            row({fi:1,previous:-1,ht:2},ub=2)
            row({fi:1,previous:-1,ht:-2},lb=-2)
            row({fi:1,yi:-1,ht:-2},ub=0)
            row({fi:1,yi:-1,ht:2},lb=0)
    rr,cc,vv = [],[],[]
    for index,item in enumerate(rows):
        for column,value in item.items():
            if value:
                rr.append(index);cc.append(column);vv.append(value)
    matrix = sparse.coo_matrix((vv,(rr,cc)),shape=(len(rows),len(lower))).tocsc()
    objective = np.zeros(len(lower))
    objective[delivered.reshape(-1)] = w.reshape(-1)
    started = time.perf_counter()
    result = milp(objective,integrality=np.asarray(integer),bounds=Bounds(lower,upper),
                  constraints=LinearConstraint(matrix,rlower,rupper),
                  options={'presolve':True,'time_limit':20.,'mip_rel_gap':1e-10})
    out = dict(status=int(result.status),message=result.message,success=bool(result.success),
               seconds=time.perf_counter()-started,value=None,accepted=False,
               global_lower_bound=None if getattr(result,'mip_dual_bound',None) is None else float(result.mip_dual_bound))
    if result.x is None:
        return out
    x = result.x
    ht = np.rint(x[hold]).astype(bool)
    fresh = np.clip(x[g]*q+x[eta],-1,1)
    cache = x[initial].copy()
    force = []
    for t in range(h):
        cache = cache if ht[t] else fresh[t]
        force.append(cache.copy())
    force = np.stack(force)
    linear = matrix@x
    violation = max(0.,float(np.max(np.asarray(lower)-x)),float(np.max(x-np.asarray(upper))),
                    float(np.max(np.asarray(rlower)-linear)),float(np.max(linear-np.asarray(rupper))))
    force_error = float(np.max(np.abs(force-x[delivered])))
    value = float(np.sum(w*force))
    objective_error = abs(value-float(result.fun))
    out.update(value=value,gain=float(x[g]),initial=x[initial].tolist(),holds=ht.tolist(),
               noise=x[eta].tolist(),delivered=force.tolist(),max_linear_violation=violation,
               max_source_recursion_error=force_error,objective_error=objective_error,
               global_bound_gap=None if out['global_lower_bound'] is None else value-out['global_lower_bound'])
    out['accepted'] = bool(out['success'] and out['status']==0 and violation<=2e-6 and force_error<=2e-6
                           and objective_error<=2e-6 and out['global_bound_gap'] is not None
                           and -2e-6<=out['global_bound_gap']<=2e-6)
    return out
