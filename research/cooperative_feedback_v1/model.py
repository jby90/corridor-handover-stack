"""Causal triangular feedback lifted into shared delivered-force sources."""

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent/"risk_memory_v1")]
from risk_projection import templates
from filter import free_response
from tcfm_mappo.joint_queue_projection import affine_free_motion
from renewal import RenewalLaw


def anchors(state,robots):
    reference = np.asarray(state["reference"])
    h,n,_ = reference.shape
    p = np.stack([r.position for r in robots]); v = np.stack([r.velocity for r in robots])
    po,pj,vo,vj = affine_free_motion(p,v,np.stack([r.history for r in robots],axis=1),
        np.asarray(state["estimated_gains"]),np.asarray(state["estimated_delays"]),
        [r.mass for r in robots],[r.drag for r in robots],dt=state["dt"],substeps=state["substeps"],horizon=h)
    pp = po+np.einsum("hnad,d->hna",pj,reference.ravel())
    vv = vo+np.einsum("hnad,d->hna",vj,reference.ravel())
    return np.concatenate((p[None],pp[:-1])),np.concatenate((v[None],vv[:-1])),pp


def lift(state,robots,mode,kp=8.,kv=2.):
    h,n,_ = np.asarray(state["reference"]).shape
    uncertain = [i for i,r in enumerate(robots) if not (r.noise == 0 and r.max_holds == 0)]
    healthy = [i for i in range(n) if i not in uncertain]
    if any(tuple(robots[i].delays) != (0,) or tuple(robots[i].gains) != (1.,) for i in healthy):
        raise ValueError("The causal decomposition requires certified identity healthy channels")
    ap,av,forecast = anchors(state,robots)
    w = np.zeros((n,len(uncertain)))
    if mode == "cooperative":
        for i in healthy:
            distances = [np.min(np.linalg.norm(forecast[:,i]-forecast[:,j],axis=1)) for j in uncertain]
            if uncertain:
                w[i,int(np.argmin(distances))] = 1.
    elif mode not in ("open_loop","self_feedback"):
        raise ValueError(mode)
    feedback_p,feedback_v = (0.,0.) if mode == "open_loop" else (kp,kv)
    p = np.stack([r.position for r in robots]).copy(); v = np.stack([r.velocity for r in robots]).copy()
    pj,vj = np.zeros((n,h*n)),np.zeros((n,h*n))
    pr,vr = np.zeros((n,h*len(uncertain))),np.zeros((n,h*len(uncertain)))
    output = {name:[] for name in ("position","velocity","command","force")}
    drag = np.array([r.drag for r in robots])[:,None]
    mass = np.array([r.mass for r in robots])[:,None]
    dt = state["dt"]/state["substeps"]
    for t in range(h):
        u,uj,ur = np.zeros_like(p),np.zeros_like(pj),np.zeros_like(pr)
        for i in range(n):
            uj[i,t*n+i] = 1.
            if i in healthy:
                u[i] = -feedback_p*(p[i]-ap[t,i])-feedback_v*(v[i]-av[t,i])
                uj[i] -= feedback_p*pj[i]+feedback_v*vj[i]
                ur[i] -= feedback_p*pr[i]+feedback_v*vr[i]
                for a,j in enumerate(uncertain):
                    u[i] += w[i,a]*(feedback_p*(p[j]-ap[t,j])+feedback_v*(v[j]-av[t,j]))
                    uj[i] += w[i,a]*(feedback_p*pj[j]+feedback_v*vj[j])
                    ur[i] += w[i,a]*(feedback_p*pr[j]+feedback_v*vr[j])
        force,fj,fr = u.copy(),uj.copy(),ur.copy()
        for a,i in enumerate(uncertain):
            force[i],fj[i],fr[i] = 0.,0.,0.
            fr[i,t*len(uncertain)+a] = 1.
        output["command"].append((u.copy(),uj.copy(),ur.copy()))
        output["force"].append((force.copy(),fj.copy(),fr.copy()))
        v *= 1-drag; vj *= 1-drag; vr *= 1-drag
        for _ in range(state["substeps"]):
            v += force*dt/mass; vj += fj*dt/mass; vr += fr*dt/mass
            p += v*dt; pj += vj*dt; pr += vr*dt
        output["position"].append((p.copy(),pj.copy(),pr.copy()))
        output["velocity"].append((v.copy(),vj.copy(),vr.copy()))
    return output,uncertain,w,ap,av


class Row:
    def __init__(self,base,target,direct,sources,radii,delta,reference):
        self.base = float(base-target-np.sum(np.abs(direct)*radii))
        self.direct,self.sources = direct,sources
        self.deterministic = not sources
        self.log_delta = 0. if self.deterministic else np.log(delta)
        if self.deterministic:
            self.theta = 1.
        else:
            from scipy.optimize import minimize_scalar
            def loss(z):
                theta = np.exp(z)
                value = sum(law.evaluate(reference[:,i],theta,gradient=False)[0] for i,law in sources)
                return (value-self.log_delta)/theta
            solved = minimize_scalar(loss,bounds=(-2.,14.),method="bounded",options={"xatol":.02})
            self.theta = float(np.exp(solved.x))

    def evaluate(self,command):
        value = self.base+float(np.sum(self.direct*command))+self.log_delta/self.theta
        derivative = self.direct.copy()
        for i,law in self.sources:
            log_mgf,gradient = law.evaluate(command[:,i],self.theta)
            value -= log_mgf/self.theta
            derivative[:,i] -= gradient.reshape(len(command),2)/self.theta
        return float(value),derivative


def make_rows(state,mode,delta=.008/600,backend="compiled"):
    robots,raw = templates(state)
    output,uncertain,w,ap,av = lift(state,robots,mode)
    radii,reference = np.asarray(state["radii"]),np.asarray(state["reference"])
    h,n,_ = reference.shape
    dynamics = [free_response(r,h,state["dt"],state["substeps"]) for r in robots]
    specs = []
    for item in raw:
        k = item["endpoint"]-1
        signal = "velocity" if item["kind"] == "speed" else "position"
        base,terms = float(item["base"]),[]
        for i,weights in item["terms"]:
            normal = weights[k]/np.linalg.norm(weights[k])
            origin = robots[i].velocity*(1-robots[i].drag)**(k+1) if signal == "velocity" else dynamics[i][0][k]
            base -= normal@origin
            terms.append((i,normal))
        specs.append((signal,k,base,item["target"],terms,item["kind"]))
    for k in range(h):
        for i in range(n):
            for axis in range(2):
                for sign in (-1,1):
                    normal = np.zeros(2); normal[axis] = sign
                    for signal in ("command","force"):
                        specs.append((signal,k,0.,-1.,[(i,normal)],signal))
    rows,labels = [],[]
    for signal,k,base,target,terms,kind in specs:
        offset,jac,response = output[signal][k]
        direct = np.zeros((h*n,2)); source_weights = np.zeros((h*len(uncertain),2))
        for i,normal in terms:
            base += normal@offset[i]
            direct += jac[i,:,None]*normal
            source_weights += response[i,:,None]*normal
        direct = direct.reshape(h,n,2)
        source_weights = source_weights.reshape(h,len(uncertain),2)
        laws = [(i,RenewalLaw(robots[i],radii[:,i],source_weights[:,a])) for a,i in enumerate(uncertain)
            if np.max(np.abs(source_weights[:,a])) > 1e-14]
        if backend == "compiled":
            from compiled import CompiledLaw
            laws = [(i,CompiledLaw(law)) for i,law in laws]
        elif backend != "dp":
            raise ValueError(backend)
        rows.append(Row(base,target,direct,laws,radii,delta,reference))
        labels.append(dict(kind=kind,endpoint=k+1))
    return rows,dict(uncertain=uncertain,weights=w.tolist(),anchor_positions=ap.tolist(),
        anchor_velocities=av.tolist(),kp=0. if mode == "open_loop" else 8.,kv=0. if mode == "open_loop" else 2.,labels=labels)
