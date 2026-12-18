"""Ordinary minimax geometry slack plus performance QP; no safety theorem."""
import time
import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import linprog
from tcfm_mappo.joint_queue_projection import trajectory_constraints
from research.substep_jump_reference_v1.projection import (
    lifted_free_motion, lifted_walls, project_substep_jump)

SLACK_ALLOWANCE = 1e-7


def local_restore(normal, lower, reference, low, high, penalty, tolerance):
    """Minimize common slack, then command cost on its near-optimal face."""
    n = len(reference)
    lp = linprog(np.r_[np.zeros(n), 1.],
        A_ub=sparse.hstack((-sparse.csc_matrix(normal), -np.ones((len(lower), 1))), format='csc'),
        b_ub=-np.asarray(lower), bounds=[*zip(low, high), (0., None)],
        method='highs', options={'presolve': True})
    diagnostic = dict(LP_status=int(lp.status), LP_message=lp.message,
        slack_optimum_m=None, QP_status=None)
    if not lp.success or lp.x is None or not np.isfinite(lp.x).all():
        return None, diagnostic
    sigma = float(lp.x[-1])
    lp_violation = max(float(np.max(low-lp.x[:-1])), float(np.max(lp.x[:-1]-high)),
        float(np.max(lower-normal@lp.x[:-1]-sigma)), -sigma)
    diagnostic.update(slack_optimum_m=sigma, LP_max_violation=lp_violation)
    if lp_violation > tolerance:
        diagnostic['failure'] = 'LP_verification_failed'
        return None, diagnostic
    allowed = sigma + SLACK_ALLOWANCE
    matrix = sparse.vstack((sparse.csc_matrix(normal), sparse.eye(n)), format='csc')
    lb = np.r_[lower-allowed, low]
    ub = np.r_[np.full(len(lower), np.inf), high]
    qp = osqp.OSQP()
    qp.setup(P=sparse.triu(penalty, format='csc'), q=-reference, A=matrix,
        l=lb, u=ub, verbose=False, polishing=True, eps_abs=1e-6, eps_rel=1e-6, max_iter=10000)
    result = qp.solve(raise_error=False)
    diagnostic.update(QP_status=result.info.status, QP_status_val=int(result.info.status_val),
        QP_iterations=int(result.info.iter), allowed_slack_m=allowed)
    if result.info.status_val != 1 or result.x is None or not np.isfinite(result.x).all():
        diagnostic['failure'] = 'QP_not_solved'
        return None, diagnostic
    x = result.x
    violation = max(float(np.max(lb-matrix@x)), float(np.max(matrix@x-ub)))
    diagnostic['QP_max_violation'] = violation
    if violation > tolerance:
        diagnostic['failure'] = 'QP_verification_failed'
        return None, diagnostic
    return x, diagnostic


def project_with_restoration(positions, velocities, history, command, gains, delays,
                            masses, drags, walls, radius, wall_padding, max_speeds,
                            *, dt, substeps, config):
    started = time.perf_counter()
    args = (positions, velocities, history, command, gains, delays, masses, drags,
        walls, radius, wall_padding, max_speeds)
    output, hard = project_substep_jump(*args, dt=dt, substeps=substeps, config=config)
    if hard['accepted'] or not hard['triggered']:
        return output, hard
    original = np.asarray(command, dtype=float)
    ref = np.repeat(original[None], config.horizon, axis=0).reshape(-1)
    offset, jac, voffset, vjac = lifted_free_motion(positions,velocities,history,gains,delays,masses,drags, dt=dt,
        substeps=substeps, horizon=config.horizon)
    expanded = lifted_walls(walls, config.horizon, substeps)
    forecast = lambda x: offset+np.einsum('hnad,d->hna', jac, x)
    n, stride = len(ref), original.size
    eye = sparse.eye(n, format='csc')
    diff = sparse.diags([-np.ones(n-stride), np.ones(n-stride)], [0,stride],
        shape=(n-stride,n), format='csc')
    penalty = eye+config.smooth_weight*diff.T@diff
    low, high = np.maximum(-1,ref-config.command_trust), np.minimum(1,ref+config.command_trust)
    recovery = dict(attempted=True, applied=False, hard_reason=hard['reason'],
        iterations=[], reason='not_solved', safety_certified=False)
    diagnostic = dict(hard, restoration=recovery)
    candidate = ref.copy()
    for _ in range(config.sqp_iterations):
        try:
            normal, lower, _ = trajectory_constraints(forecast(candidate),offset,jac,
                expanded,radius,wall_padding,config.clearance)
        except ValueError:
            recovery['reason'] = 'undefined_separation_axis'
            return original.copy(), diagnostic
        candidate, row = local_restore(normal,lower,ref,low,high,penalty,config.tolerance)
        recovery['iterations'].append(row)
        if candidate is None:
            recovery['reason'] = 'local_restoration_failed'
            return original.copy(), diagnostic
    _, _, margins = trajectory_constraints(forecast(candidate),offset,jac,expanded,
        radius,wall_padding,config.clearance)
    allowed = recovery['iterations'][-1]['allowed_slack_m']
    speed = np.linalg.norm(voffset+np.einsum('hnad,d->hna',vjac,candidate),axis=-1)
    recovery.update(sampled_minimum_margin_m=float(margins.min()),
        allowed_slack_m=allowed, predicts_negative_margin=bool(margins.min()<0.),
        elapsed_seconds=time.perf_counter()-started)
    if margins.min()<config.clearance-allowed-config.tolerance:
        recovery['reason']='nonlinear_relaxed_margin_failed'
        return original.copy(), diagnostic
    if (speed>np.asarray(max_speeds)[None]+config.tolerance).any():
        recovery['reason']='free_motion_speed_model_invalid'
        return original.copy(), diagnostic
    first=np.clip(candidate.reshape(config.horizon,*original.shape)[0],-1.,1.)
    recovery.update(applied=True,reason='verified_relaxed_nominal_samples')
    diagnostic.update(accepted=True,reason='soft_restoration_applied',
        candidate_min_margin_m=float(margins.min()),max_command_change=float(np.abs(first-original).max()))
    return first, diagnostic
