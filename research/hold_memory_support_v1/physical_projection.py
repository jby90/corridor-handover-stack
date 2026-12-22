"""Finite-mode robust projection for the actual VMAS substeps and wall geometry."""

import numpy as np
import osqp
from scipy import sparse

from filter import delivery_boxes, free_response
from support import memory_support, rectangular_support
from tcfm_mappo.joint_queue_projection import affine_free_motion, box_support


def force_bound(robot, commands, radii, weights, mode):
    oracle = {"memory": memory_support, "rectangular": rectangular_support}[mode]
    best = None
    for gain in robot.gains:
        for delay in robot.delays:
            centers, widths = delivery_boxes(robot, commands, radii, gain, delay)
            # Historical commands are immutable. Clip their refresh boxes exactly.
            for t in range(min(delay, len(commands))):
                low, high = np.clip(centers[t]-widths[t], -1, 1), np.clip(centers[t]+widths[t], -1, 1)
                centers[t], widths[t] = (low+high)/2, (high-low)/2
            value = oracle(centers, widths, robot.previous_force, np.full(2, robot.initial_error),
                weights, robot.max_holds, robot.initial_age)
            gradient = np.zeros_like(commands)
            for t, refresh in enumerate(value.sources):
                if refresh >= delay:
                    gradient[refresh-delay] += gain*weights[t]
            candidate = (value.value, gradient, value.value-float(np.sum(gradient*commands)))
            if best is None or candidate[0] < best[0]:
                best = candidate
    return best


def project_physical(robots, reference, radii, estimated_gains, estimated_delays, walls, radius,
                     wall_padding, max_speeds, *, mode, dt, substeps, clearance=.002, max_iterations=40):
    h, n, _ = reference.shape
    if any(r.initial_age > r.max_holds for r in robots):
        return dict(accepted=False, status="initial_hold_assumption_violated")
    offset, jac, _, _ = affine_free_motion(np.stack([r.position for r in robots]),
        np.stack([r.velocity for r in robots]), np.stack([r.history for r in robots], axis=1),
        estimated_gains, estimated_delays, [r.mass for r in robots], [r.drag for r in robots],
        dt=dt, substeps=substeps, horizon=h)
    forecast = offset+np.einsum("hnad,d->hna", jac, reference.reshape(-1))
    dynamics = [free_response(r, h, dt, substeps) for r in robots]
    templates = []
    for k in range(h):
        for i in range(n):
            for j in range(i+1,n):
                relative = forecast[k,i]-forecast[k,j]
                if np.linalg.norm(relative) < 1e-10:
                    return dict(accepted=False,status="undefined_pair_plane")
                normal = relative/np.linalg.norm(relative)
                terms = [(i,dynamics[i][1][k,:,None]*normal), (j,-dynamics[j][1][k,:,None]*normal)]
                base = normal@(dynamics[i][0][k]-dynamics[j][0][k])
                templates.append((terms,base,2*radius+clearance,"pair"))
            for wall in walls:
                center, angle = wall["centers"][k],wall["angles"][k]
                if wall["width"] > 0:
                    normal, point, _ = box_support(forecast[k,i],center,angle,wall["length"],wall["width"])
                else:
                    tangent = np.array([np.cos(angle),np.sin(angle)])
                    point = center+np.clip((forecast[k,i]-center)@tangent,-wall["length"]/2,wall["length"]/2)*tangent
                    delta = forecast[k,i]-point
                    if np.linalg.norm(delta)<1e-10:
                        return dict(accepted=False,status="undefined_wall_plane")
                    normal = delta/np.linalg.norm(delta)
                templates.append(([(i,dynamics[i][1][k,:,None]*normal)],
                    normal@(dynamics[i][0][k]-point),radius+wall_padding+clearance,"wall"))
            # A component box is a conservative subset of the speed ball.
            vweights = np.zeros(h)
            for t in range(k+1):
                vweights[t] = dt/robots[i].mass*(1-robots[i].drag)**(k-t)
            velocity = robots[i].velocity*(1-robots[i].drag)**(k+1)
            for axis in range(2):
                for sign in (-1,1):
                    normal = np.zeros(2); normal[axis]=sign
                    templates.append(([(i,vweights[:,None]*normal)],normal@velocity,-max_speeds[i]/np.sqrt(2),"speed"))
    bounds = np.broadcast_to(np.array([min(1.,(1-r.noise)/max(r.gains)) for r in robots])[None,:,None]-radii,reference.shape).reshape(-1)
    if (bounds<0).any():
        return dict(accepted=False,status="tube_outside_input_bounds")
    candidate = np.clip(reference.reshape(-1),-bounds,bounds).reshape(reference.shape)
    a,b=[],[]
    for iteration in range(max_iterations+1):
        margins=[]
        for terms,base,target,kind in templates:
            value,constant = float(base),float(base)
            gradient=np.zeros_like(candidate)
            for i,weights in terms:
                v,g,c=force_bound(robots[i],candidate[:,i],radii[:,i],weights,mode)
                value+=v; constant+=c; gradient[:,i]+=g
            margin=float(value-target)
            margins.append(margin)
            if margin < -2e-7:
                a.append(gradient.reshape(-1)); b.append(float(target-constant))
        if min(margins)>=-2e-7:
            return dict(accepted=True,status="verified_finite_mode_horizon",plan=candidate.tolist(),
                minimum_margin=min(margins),cuts=len(a),iterations=iteration,
                squared_command_change=float(np.sum((candidate-reference)**2)))
        if iteration==max_iterations:
            return dict(accepted=False,status="cut_limit",cuts=len(a),iterations=iteration)
        matrix=sparse.vstack((sparse.csc_matrix(np.array(a)),sparse.eye(reference.size)),format="csc")
        lo=np.r_[b,-bounds]; hi=np.r_[np.full(len(b),np.inf),bounds]
        solver=osqp.OSQP()
        solver.setup(P=sparse.eye(reference.size,format="csc"),q=-reference.reshape(-1),A=matrix,l=lo,u=hi,
            verbose=False,polishing=True,eps_abs=1e-8,eps_rel=1e-8,max_iter=30000)
        solved=solver.solve(raise_error=False)
        if solved.info.status_val!=1 or solved.x is None:
            return dict(accepted=False,status=solved.info.status,cuts=len(a),iterations=iteration+1)
        if not np.isfinite(solved.x).all() or max(np.max(lo-matrix@solved.x),np.max(matrix@solved.x-hi))>2e-7:
            return dict(accepted=False,status="numerical_verification_failed")
        candidate=solved.x.reshape(reference.shape)
