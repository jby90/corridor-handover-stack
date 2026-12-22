"""Attempt to falsify a fixed-temperature baseline separation."""

import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import minimize, minimize_scalar

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COOP = HERE.parent/"cooperative_feedback_v1"
sys.path[:0] = [str(COOP),str(HERE.parent/"censored_refresh_cs_v1")]
from model import make_rows
from solve import evaluate
from run_combined import state_with_cs


def exponent(row, command, theta):
    return float(sum(law.evaluate(command[:,i],theta,gradient=False)[0] for i,law in row.sources)
                 - theta*(row.base+np.sum(row.direct*command)))


def refit(rows, command):
    gains = []
    for row in rows:
        if row.deterministic:
            continue
        old = exponent(row,command,row.theta)
        fit = minimize_scalar(lambda z:exponent(row,command,np.exp(z)),bounds=(-2.,14.),
            method="bounded",options={"xatol":.005})
        if fit.fun < old:
            row.theta = float(np.exp(fit.x))
        gains.append(max(0.,float(old-fit.fun)))
    return dict(random_rows=len(gains), maximum_log_bound_improvement=max(gains,default=0.))


def challenge(state,mode,initial,protocol):
    started = time.perf_counter()
    rows,_ = make_rows(state,mode)
    command = np.asarray(initial)
    reference,radii = np.asarray(state["reference"]),np.asarray(state["radii"])
    bound = (1-radii).ravel()
    command = np.clip(command.ravel(),-bound,bound).reshape(reference.shape)
    history = []
    status = "round_limit"
    for iteration in range(protocol["rounds"]):
        fitting = refit(rows,command)
        cached = None
        def model(x):
            nonlocal cached
            if cached is None or not np.array_equal(x,cached[0]):
                cached = x.copy(),evaluate(rows,x.reshape(reference.shape))
            return cached[1]
        values,_,_ = model(command.ravel())
        reserve = 2e-8
        x0 = np.r_[command.ravel(),max(0.,reserve-values.min())+1e-4]
        def callback(x):
            if time.perf_counter()-started > protocol["per_case_seconds"]:
                raise TimeoutError
        try:
            result = minimize(lambda x:float(x[-1]+1e-5*np.sum((x[:-1]-reference.ravel())**2)),x0,
                jac=lambda x:np.r_[2e-5*(x[:-1]-reference.ravel()),1.],
                bounds=list(zip(-bound,bound))+[(0.,None)],method="SLSQP",callback=callback,
                constraints=[dict(type="ineq",fun=lambda x:model(x[:-1])[0]+x[-1]-reserve,
                    jac=lambda x:np.column_stack((model(x[:-1])[1],np.ones(len(model(x[:-1])[0])))))],
                options=dict(ftol=1e-11,maxiter=200))
        except TimeoutError:
            status = "time_limit"
            break
        command = result.x[:-1].reshape(reference.shape)
        margins,_,total = evaluate(rows,command)
        probability = float(.008/600*np.exp(min(total,700))) if total is not None else 0.
        accepted = bool(margins.min()>=-1e-10 and probability<=.008/600
            and np.max(np.abs(command.ravel())-bound)<=1e-10)
        history.append(dict(round=iteration+1,refit=fitting,minimum_margin=float(margins.min()),
            risk_union_bound=probability,slack=float(result.x[-1]),accepted=accepted,
            status=str(result.message)))
        print(f"{mode} round{iteration+1} accepted={accepted} risk={probability:.8g} slack={result.x[-1]:.8g}",flush=True)
        if accepted:
            checked,_ = make_rows(state,mode,backend="dp")
            for row,source in zip(checked,rows):
                row.theta = source.theta
            checked_margin,_,checked_total = evaluate(checked,command)
            checked_risk = float(.008/600*np.exp(checked_total)) if checked_total is not None else 0.
            assert checked_margin.min()>=-1e-10 and checked_risk<=.008/600
            return dict(accepted=True,seconds=time.perf_counter()-started,history=history,
                plan=command.tolist(),theta=[r.theta for r in rows],dp_risk_union_bound=checked_risk,
                dp_minimum_margin=float(checked_margin.min()))
        if time.perf_counter()-started>protocol["per_case_seconds"]:
            status = "time_limit"
            break
    return dict(accepted=False,seconds=time.perf_counter()-started,history=history,status=status)


def main():
    out = HERE/"challenge"
    out.mkdir(exist_ok=False)
    protocol = json.loads((HERE/"protocol.json").read_text(encoding="utf-8"))
    paths = [COOP/"snapshots/cases.json",HERE.parent/"risk_memory_v1/states.json",
             HERE.parent/"censored_refresh_cs_v1/snapshots/cases.json"]
    cases,data,observed = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    sources = list(HERE.glob("*.py"))+[HERE/"protocol.json"]+list(COOP.glob("*.py"))+paths
    lock = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (out/"source_lock.json").write_text(json.dumps(lock,indent=2),encoding="utf-8")
    chosen = [r for r in cases if r["actor"]=="actor_seed22" and r["lead"]==5
        and r["arms"]["cooperative"]["accepted"] and not r["arms"]["open_loop"]["accepted"]
        and not r["arms"]["self_feedback"]["accepted"]]
    assert len(chosen)==3
    results = []
    for record in chosen:
        index = next(i for i,s in enumerate(data["rows"]) if all(s[k]==record[k] for k in ("actor","episode","lead","step")))
        state = state_with_cs(data["rows"][index],observed[index]["observer"])
        row = {k:record[k] for k in ("actor","episode","lead","step")}
        row["arms"] = {}
        for mode in protocol["arms"]:
            print(f"Challenge ep{row['episode']} {mode}",flush=True)
            row["arms"][mode] = challenge(state,mode,record["arms"]["cooperative"]["plan"],protocol)
            (out/"cases_partial.json").write_text(json.dumps(results+[row],indent=2,allow_nan=False),encoding="utf-8")
        results.append(row)
    summary = dict(complete=True,cases=len(results),accepted={m:sum(r["arms"][m]["accepted"] for r in results)
        for m in protocol["arms"]},limitation="Nonacceptance here is not adjustable-temperature infeasibility proof.")
    for name,value in (("cases.json",results),("summary.json",summary)):
        (out/name).write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    main()
