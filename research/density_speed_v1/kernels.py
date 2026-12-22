"""Isolated double-precision JIT kernels; no fast-math or path enumeration."""
from pathlib import Path
import sys
import math
import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*_args, **_kwargs):
        return lambda fn: fn


@njit(cache=True,fastmath=False)
def add(a,b):
    if a==-math.inf:return b
    if b==-math.inf:return a
    if a>b:return a+math.log1p(math.exp(b-a))
    return b+math.log1p(math.exp(a-b))


@njit(cache=True,fastmath=False)
def mass(branch,total):
    if branch==-math.inf or total==-math.inf:return 0.
    return math.exp(branch-total)


@njit(cache=True,fastmath=False)
def evaluate(command,theta,coefficients,gain,delay,p,history,previous,radii,weights,q,prefix,sigma,want_gradient):
    h=command.shape[0];jcount=len(coefficients)
    pv=np.empty(jcount);zv=np.empty(jcount);gradient=np.zeros((jcount,h,2))
    means=np.zeros((h,2));width=np.zeros((h,2))
    for t in range(h):
        source=t-delay
        for axis in range(2):
            if source>=0:
                means[t,axis]=gain*command[source,axis]
                width[t,axis]=gain*radii[source,axis]
            elif len(history)+source>=0:
                means[t,axis]=gain*history[len(history)+source,axis]
    if p==0:
        mean=0.;variance=0.
        for t in range(h):
            for axis in range(2):
                mean+=means[t,axis]*weights[t,axis]-abs(weights[t,axis])*width[t,axis]
                variance+=sigma*sigma*weights[t,axis]*weights[t,axis]
        for j in range(jcount):
            value=-theta*mean+coefficients[j]*variance
            pv[j]=value if variance>0 else -math.inf
            zv[j]=value if variance==0 else -math.inf
            if want_gradient:
                for t in range(h-delay):
                    for axis in range(2):gradient[j,t,axis]=-theta*gain*weights[t+delay,axis]
        return pv,zv,gradient
    lh=math.log(p);lr=math.log1p(-p)
    constants=np.zeros((h,h));variances=np.zeros((h,h));pre=np.empty(h+1)
    for s in range(h+1):
        pre[s]=s*lh-theta*(prefix[s,0]*previous[0]+prefix[s,1]*previous[1])
        if s<h:pre[s]+=lr
    for s in range(h):
        for e in range(s,h):
            constants[s,e]=(e-s)*lh
            for axis in range(2):
                weight=q[s,e,axis]
                constants[s,e]+=-theta*(weight*means[s,axis]-abs(weight)*width[s,axis])
                variances[s,e]+=sigma*sigma*weight*weight
    for j in range(jcount):
        zero=np.full(h,-math.inf);positive=np.full(h,-math.inf)
        for s in range(h-1,-1,-1):
            ztotal=-math.inf;ptotal=-math.inf
            for e in range(s,h):
                term=constants[s,e]+coefficients[j]*variances[s,e]
                zs=lr+zero[e+1] if e<h-1 else 0.
                ps=lr+positive[e+1] if e<h-1 else -math.inf
                if variances[s,e]>0:ptotal=add(ptotal,term+add(zs,ps))
                else:
                    ztotal=add(ztotal,term+zs)
                    ptotal=add(ptotal,term+ps)
            zero[s]=ztotal;positive[s]=ptotal
        pvalue=-math.inf;zvalue=pre[h]
        for s in range(h):
            pvalue=add(pvalue,pre[s]+positive[s])
            zvalue=add(zvalue,pre[s]+zero[s])
        pv[j]=pvalue;zv[j]=zvalue
        if not want_gradient:continue
        ap=np.zeros(h);az=np.zeros(h)
        for s in range(h):ap[s]=mass(pre[s]+positive[s],pvalue)
        for s in range(h):
            for e in range(s,h):
                term=constants[s,e]+coefficients[j]*variances[s,e]
                zs=lr+zero[e+1] if e<h-1 else 0.
                ps=lr+positive[e+1] if e<h-1 else -math.inf
                zz=0.;pz=0.
                if variances[s,e]>0:pz=ap[s]*mass(term+zs,positive[s])
                else:zz=az[s]*mass(term+zs,zero[s])
                pp=ap[s]*mass(term+ps,positive[s])
                source=s-delay
                if source>=0:
                    for axis in range(2):gradient[j,source,axis]-=theta*gain*(zz+pz+pp)*q[s,e,axis]
                if e<h-1:
                    az[e+1]+=zz+pz
                    ap[e+1]+=pp
    return pv,zv,gradient
