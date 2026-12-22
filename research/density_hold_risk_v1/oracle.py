"""Positive-variance density bound with tagged polynomial renewal evaluation."""
import numpy as np
from scipy.special import logsumexp


def tagged_mode(law,command,theta,coefficients,gain,delay,p):
    h=law.h;j=len(coefficients)
    means,width=np.zeros((h,2)),np.zeros((h,2))
    for t in range(h):
        source=t-delay
        if source>=0:means[t],width[t]=gain*command[source],gain*law.radii[source]
        elif len(law.robot.history)+source>=0:means[t]=gain*law.robot.history[len(law.robot.history)+source]
    if p==0:
        variance=law.sigma**2*np.sum(law.weights**2)
        value=-theta*np.sum(means*law.weights-np.abs(law.weights)*width)+coefficients*variance
        absent=np.full(j,-np.inf)
        return (value,absent) if variance>0 else (absent,value)
    q2=law.sigma**2*np.sum(law.q**2,axis=2)
    terms=(-theta*np.einsum("abc,ac->ab",law.q,means)
        +theta*np.einsum("abc,ac->ab",np.abs(law.q),width)+(law.lengths-1)*np.log(p))
    terms=terms[None]+coefficients[:,None,None]*q2[None]
    zero,positive=np.full((j,h),-np.inf),np.full((j,h),-np.inf)
    for start in range(h-1,-1,-1):
        zsuffix=np.column_stack((np.log1p(-p)+zero[:,start+1:],np.zeros(j)))
        psuffix=np.column_stack((np.log1p(-p)+positive[:,start+1:],np.full(j,-np.inf)))
        noise=q2[start,start:]>0
        zero[:,start]=logsumexp(np.where(noise[None],-np.inf,terms[:,start,start:]+zsuffix),axis=1)
        positive[:,start]=logsumexp(terms[:,start,start:]+np.where(noise[None],
            np.logaddexp(zsuffix,psuffix),psuffix),axis=1)
    prefix=np.arange(h)*np.log(p)+np.log1p(-p)-theta*(law.prefix[:h]@law.robot.previous_force)
    zvalue=logsumexp(np.column_stack((prefix[None]+zero,
        np.full(j,h*np.log(p)-theta*(law.prefix[h]@law.robot.previous_force)))),axis=1)
    pvalue=logsumexp(prefix[None]+positive,axis=1)
    return pvalue,zvalue


def tagged(law,command,theta,coefficients,backend):
    pos,zero=np.full(len(coefficients),-np.inf),np.full(len(coefficients),-np.inf)
    if backend=="compiled":
        for c,b,v,lp in law.families:
            terms=lp[None]-theta*(c@command.ravel()+b)[None]+coefficients[:,None]*v
            pv=logsumexp(terms[:,v>0],axis=1)
            zv=logsumexp(terms[:,v==0],axis=1)
            pos=np.maximum(pos,pv);zero=np.maximum(zero,zv)
    else:
        for gain in sorted({min(law.robot.gains),max(law.robot.gains)}):
            for delay in law.robot.delays:
                for p in (0.,.15):
                    pv,zv=tagged_mode(law,command,theta,coefficients,gain,delay,p)
                    pos=np.maximum(pos,pv);zero=np.maximum(zero,zv)
    return pos,zero


def quadrature(vmin,vmax,ratio=1.12):
    if not(0<vmin<=vmax):raise ValueError("Positive variance bounds required")
    end=4/np.sqrt(vmin)
    grid=[0.,.02/np.sqrt(vmax)]
    while grid[-1]<end:grid.append(min(end,grid[-1]*ratio))
    grid=np.asarray(grid)
    # Left Darboux sum plus the standard Gaussian integral tail upper bound.
    return np.r_[grid[:-1]**2,end**2],np.r_[np.diff(grid),1/(2*vmin*end)]*2/np.sqrt(np.pi)


class DensityRow:
    def __init__(self,row,backend="compiled"):
        self.raw=row;self.backend=backend
        minimum,maximum=[],0.
        for _,law in row.sources:
            r=getattr(law,"original",law)
            values=r.sigma**2*np.sum(r.q**2,axis=2)
            valid=np.triu(np.ones(values.shape,dtype=bool))&(values>0)
            minimum.extend(values[valid].tolist())
            maximum+=r.sigma**2*np.sum(np.linalg.norm(r.weights,axis=1))**2
        self.nodes,self.weights=quadrature(min(minimum),maximum) if minimum else (np.array([0.]),np.array([1.]))

    def log_bound(self,command,theta):
        coefficients=.5*theta**2-self.nodes
        pos,zero=np.full(len(coefficients),-np.inf),np.zeros(len(coefficients))
        for i,compiled in self.raw.sources:
            law=compiled if self.backend=="compiled" else getattr(compiled,"original",compiled)
            pv,zv=tagged(law,command[:,i],theta,coefficients,self.backend)
            pos=np.logaddexp(pos+np.logaddexp(pv,zv),zero+pv)
            zero+=zv
        constant=self.raw.base+np.sum(self.raw.direct*command)
        continuous=logsumexp(np.log(self.weights)+pos)-np.log(theta*np.sqrt(2*np.pi))
        return float(-theta*constant+np.logaddexp(zero[0],continuous))
