"""Analytic reverse-mode derivative of the positive-variance renewal tag."""
from pathlib import Path
import importlib.util
import numpy as np
from scipy.special import logsumexp

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("density_value_base",HERE.parent/"density_hold_risk_v1/oracle.py")
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)


def ratio(branch,total):
    result=np.full_like(branch,-np.inf)
    np.subtract(branch,total[:,None],out=result,
        where=np.isfinite(branch)&np.isfinite(total[:,None]))
    return np.exp(result)


def mode_gradient(law,command,theta,coefficients,gain,delay,p):
    if law.sigma<=0:raise ValueError("Zero-tag independence requires positive refresh noise")
    h=law.h;j=len(coefficients)
    means,width=np.zeros((h,2)),np.zeros((h,2))
    for t in range(h):
        source=t-delay
        if source>=0:means[t],width[t]=gain*command[source],gain*law.radii[source]
        elif len(law.robot.history)+source>=0:means[t]=gain*law.robot.history[len(law.robot.history)+source]
    if p==0:
        pv,zv=base.tagged_mode(law,command,theta,coefficients,gain,delay,p)
        derivative=np.zeros((j,h,2))
        if delay<h:derivative[:,:h-delay]=-theta*gain*law.weights[delay:]
        return pv,zv,derivative
    q2=law.sigma**2*np.sum(law.q**2,axis=2)
    terms=(-theta*np.einsum("abc,ac->ab",law.q,means)
        +theta*np.einsum("abc,ac->ab",np.abs(law.q),width)+(law.lengths-1)*np.log(p))
    terms=terms[None]+coefficients[:,None,None]*q2[None]
    zero,positive=np.full((j,h),-np.inf),np.full((j,h),-np.inf)
    for s in range(h-1,-1,-1):
        zs=np.column_stack((np.log1p(-p)+zero[:,s+1:],np.zeros(j)))
        ps=np.column_stack((np.log1p(-p)+positive[:,s+1:],np.full(j,-np.inf)))
        noise=q2[s,s:]>0
        zero[:,s]=logsumexp(np.where(noise[None],-np.inf,terms[:,s,s:]+zs),axis=1)
        positive[:,s]=logsumexp(terms[:,s,s:]+np.where(noise[None],np.logaddexp(zs,ps),ps),axis=1)
    prefix=np.arange(h)*np.log(p)+np.log1p(-p)-theta*(law.prefix[:h]@law.robot.previous_force)
    pv=logsumexp(prefix[None]+positive,axis=1)
    zv=logsumexp(np.column_stack((prefix[None]+zero,
        np.full(j,h*np.log(p)-theta*(law.prefix[h]@law.robot.previous_force)))),axis=1)
    ap=ratio(prefix[None]+positive,pv)
    az=np.zeros_like(ap);gradient=np.zeros((j,h,2))
    for s in range(h):
        zs=np.column_stack((np.log1p(-p)+zero[:,s+1:],np.zeros(j)))
        ps=np.column_stack((np.log1p(-p)+positive[:,s+1:],np.full(j,-np.inf)))
        noise=q2[s,s:]>0
        zz=az[:,s,None]*ratio(np.where(noise[None],-np.inf,terms[:,s,s:]+zs),zero[:,s])
        pz=ap[:,s,None]*ratio(np.where(noise[None],terms[:,s,s:]+zs,-np.inf),positive[:,s])
        pp=ap[:,s,None]*ratio(terms[:,s,s:]+ps,positive[:,s])
        source=s-delay
        if source>=0:gradient[:,source]-=theta*gain*((zz+pz+pp)@law.q[s,s:])
        az[:,s+1:]+=(zz+pz)[:,:-1]
        ap[:,s+1:]+=pp[:,:-1]
    return pv,zv,gradient


def source_gradient(law,command,theta,coefficients,backend):
    pos,zero=np.full(len(coefficients),-np.inf),np.full(len(coefficients),-np.inf)
    gradient=np.zeros((len(coefficients),)+command.shape)
    if backend=="compiled":
        candidates=[]
        for c,b,v,lp in law.families:
            terms=lp[None]-theta*(c@command.ravel()+b)[None]+coefficients[:,None]*v
            pv=logsumexp(terms[:,v>0],axis=1);zv=logsumexp(terms[:,v==0],axis=1)
            derivative=(-theta*(ratio(terms[:,v>0],pv)@c[v>0])).reshape((-1,)+command.shape)
            candidates.append((pv,zv,derivative))
    else:
        candidates=(mode_gradient(law,command,theta,coefficients,gain,delay,p)
            for gain in sorted({min(law.robot.gains),max(law.robot.gains)})
            for delay in law.robot.delays for p in (0.,.15))
    for pv,zv,derivative in candidates:
        mask=pv>pos
        gradient[mask]=derivative[mask]
        pos=np.maximum(pos,pv);zero=np.maximum(zero,zv)
    return pos,zero,gradient


class GradientRow(base.DensityRow):
    def log_bound_gradient(self,command,theta):
        coeff=.5*theta**2-self.nodes
        pos,zero=np.full(len(coeff),-np.inf),np.zeros(len(coeff))
        jac=np.zeros((len(coeff),)+command.shape)
        for i,compiled in self.raw.sources:
            law=compiled if self.backend=="compiled" else getattr(compiled,"original",compiled)
            pv,zv,g=source_gradient(law,command[:,i],theta,coeff,self.backend)
            all_source=np.logaddexp(pv,zv)
            a,b=pos+all_source,zero+pv
            newpos=np.logaddexp(a,b)
            wa=ratio(a[:,None],newpos)[:,0]
            wb=ratio(b[:,None],newpos)[:,0]
            wp=ratio(pv[:,None],all_source)[:,0]
            jac*=wa[:,None,None,None]
            jac[:,:,i]+=(wa*wp+wb)[:,None,None]*g
            pos,zero=newpos,zero+zv
        terms=np.log(self.weights)+pos
        continuous=logsumexp(terms)-np.log(theta*np.sqrt(2*np.pi))
        derivative=np.einsum("j,jtna->tna",np.exp(terms-logsumexp(terms)),jac)
        total=np.logaddexp(zero[0],continuous)
        derivative*=np.exp(continuous-total)
        derivative-=theta*self.raw.direct
        constant=self.raw.base+np.sum(self.raw.direct*command)
        return float(-theta*constant+total),derivative


class MixedRow:
    def __init__(self,raw,use_density):
        self.raw=raw;self.deterministic=raw.deterministic;self.theta=raw.theta
        self.use_density=bool(use_density and not raw.deterministic)
        self.density=GradientRow(raw,backend="dp") if self.use_density else None

    def log_bound(self,command,theta,gradient=False):
        if self.use_density:
            return self.density.log_bound_gradient(command,theta) if gradient else self.density.log_bound(command,theta)
        value=-theta*(self.raw.base+np.sum(self.raw.direct*command))
        derivative=-theta*self.raw.direct.copy()
        for i,law in self.raw.sources:
            v,g=law.evaluate(command[:,i],theta,gradient=gradient)
            value+=v
            if gradient:derivative[:,i]+=g.reshape(len(command),2)
        return (float(value),derivative) if gradient else float(value)

    def evaluate(self,command):
        if self.deterministic:return self.raw.evaluate(command)
        value,gradient=self.log_bound(command,self.theta,True)
        return (self.raw.log_delta-value)/self.theta,-gradient/self.theta
