"""Same-budget controls with aggregate risk and a numerical safety reserve."""

import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from model import make_rows


def evaluate(rows,command):
    hard,random = [],[]
    for row in rows:
        value,gradient = row.evaluate(command)
        (hard if row.deterministic else random).append((row,value,gradient))
    values = [item[1] for item in hard]
    derivatives = [item[2].ravel() for item in hard]
    total = None
    if random:
        exponents = np.array([-row.theta*value for row,value,_ in random])
        total = float(logsumexp(exponents))
        scale = np.median([row.theta for row,_,_ in random])
        gradient = sum(weight*row.theta*gradient for weight,(row,_,gradient)
            in zip(np.exp(exponents-total),random))/scale
        values.append(-total/scale)
        derivatives.append(gradient.ravel())
    return np.asarray(values),np.asarray(derivatives),total


def solve(state,mode,seconds_limit=45):
    started = time.perf_counter()
    reference,radii = np.asarray(state["reference"]),np.asarray(state["radii"])
    rows,meta = make_rows(state,mode)
    bound = (np.ones_like(reference)-radii).ravel()
    initial = np.clip(reference.ravel(),-bound,bound)
    cached = None
    reserve = 2e-8

    def cached_eval(x):
        nonlocal cached
        if cached is None or not np.array_equal(cached[0],x):
            cached = x.copy(),evaluate(rows,x.reshape(reference.shape))
        return cached[1]

    values,_,_ = cached_eval(initial)
    x0 = np.r_[initial,max(0.,reserve-values.min())+1e-4]
    bounds = list(zip(-bound,bound))+[(0.,None)]
    objective = lambda x: float(x[-1]+1e-5*np.sum((x[:-1]-reference.ravel())**2))
    jac = lambda x: np.r_[2e-5*(x[:-1]-reference.ravel()),1.]
    cons = lambda x: cached_eval(x[:-1])[0]+x[-1]-reserve
    cons_jac = lambda x: np.column_stack((cached_eval(x[:-1])[1],np.ones(len(cached_eval(x[:-1])[0]))))

    def callback(x):
        if time.perf_counter()-started>seconds_limit:
            raise TimeoutError

    try:
        result = minimize(objective,x0,jac=jac,bounds=bounds,
            constraints=[dict(type="ineq",fun=cons,jac=cons_jac)],method="SLSQP",callback=callback,
            options=dict(ftol=1e-11,maxiter=200))
    except TimeoutError:
        return dict(accepted=False,status="time_limit",seconds=time.perf_counter()-started)
    plan = result.x[:-1].reshape(reference.shape)
    margins,_,total = cached_eval(result.x[:-1])
    probability = .008/600*np.exp(min(total,700)) if total is not None else 0.
    accepted = bool(margins.min()>=-1e-10 and probability<=.008/600
        and np.max(np.abs(plan.ravel())-bound)<=1e-10)
    answer = dict(accepted=accepted,status=str(result.message),seconds=time.perf_counter()-started,
        iterations=int(result.nit),phase_one_slack=float(result.x[-1]),minimum_scaled_margin=float(margins.min()),
        risk_union_bound=float(probability),horizon_risk=.008/600,mode=mode)
    if accepted:
        # Independent DP evaluation uses the same fixed temperatures, not a new fit.
        checked,checked_meta = make_rows(state,mode,backend="dp")
        for row,theta in zip(checked,[row.theta for row in rows]):
            row.theta = theta
        recheck,_,log_total = evaluate(checked,plan)
        recheck_risk = .008/600*np.exp(log_total) if log_total is not None else 0.
        if recheck.min() < -1e-10 or recheck_risk>.008/600:
            answer.update(accepted=False,status="independent_dp_verification_failed")
        else:
            answer.update(plan=plan.tolist(),theta=[row.theta for row in rows],
                squared_bias_change=float(np.sum((plan-reference)**2)),dp_risk_union_bound=float(recheck_risk),
                dp_minimum_scaled_margin=float(recheck.min()),row_count=len(rows),**meta)
    return answer
