"""Ordinary bounded LQ translation and Gaussian completion of squares."""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.integrate import quad


def transition(position,velocity,control):
    return position+.075*velocity+(1/150)*control,.75*velocity+.1*control


def response(horizon):
    g=np.zeros((horizon,horizon))
    for j in range(horizon):
        p=v=0.
        for t in range(horizon):
            p,v=transition(p,v,float(t==j));g[t,j]=p
    return g


def solve(position=-1.1,velocity=0.,nominal=1.,temperature=0.,horizon=12,variance=.04):
    g=response(horizon)
    p=position;v=velocity;offset=[]
    for _ in range(horizon):p,v=transition(p,v,0.);offset.append(p)
    weights=np.full(horizon,4.);weights[-1]+=20
    design=[np.sqrt(weights)[:,None]*g,np.eye(horizon)*np.sqrt(5*.05)]
    target=[-np.sqrt(weights)*offset,np.full(horizon,np.sqrt(5*.05)*nominal)]
    if temperature:
        design.append(np.eye(horizon)*np.sqrt(5*temperature/(2*variance)))
        target.append(np.zeros(horizon))
    fit=lsq_linear(np.vstack(design),np.concatenate(target),bounds=(-1,1),tol=1e-12,lsmr_tol=1e-12)
    assert fit.success and np.isfinite(fit.x).all()
    return fit.x


def gaussian_mean(a,b,temperature,variance):
    return 2*a*b/(2*a+temperature/variance)


def quadrature_mean(a,b,temperature,variance,warm):
    def density(v):
        return np.exp(-.5*(v-warm)**2/variance-a*(v-b)**2/temperature-warm*(v-warm)/variance)
    denominator=quad(density,-np.inf,np.inf,epsabs=1e-12,epsrel=1e-12)[0]
    numerator=quad(lambda v:v*density(v),-np.inf,np.inf,epsabs=1e-12,epsrel=1e-12)[0]
    return numerator/denominator
