"""Cold proposals with complete certification after each outer iteration."""
import importlib.util
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"density_gradient_v1"), str(HERE.parent/"cooperative_feedback_v1")]
from gradient import MixedRow
from model import make_rows
import risk_projection
from certificate import certify


def plan(state, rounds=6, per_case_seconds=180):
    started = time.perf_counter()
    old_paths = risk_projection.paths
    def forbidden(*args, **kwargs):
        raise AssertionError("Anytime core cannot enumerate hold paths")
    risk_projection.paths = forbidden
    try:
        spec = importlib.util.spec_from_file_location("anytime_optimizer",
            HERE.parent/"cooperative_temperature_v1/run_challenge.py")
        solver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(solver)
        reference, radii = np.asarray(state["reference"]), np.asarray(state["radii"])
        command = np.clip(reference, -1+radii, 1-radii)
        setup_start = time.perf_counter()
        raw, meta = make_rows(state, "self_feedback", backend="dp")
        checked, checked_meta = make_rows(state, "self_feedback", backend="dp")
        assert meta == checked_meta
        rows, active = [], []
        for i, row in enumerate(raw):
            density = False
            if not row.deterministic:
                margin, _ = row.evaluate(command)
                density = row.log_delta-row.theta*margin >= np.log(.008/600)-10
            rows.append(MixedRow(row, density))
            if density:
                active.append(i)
        setup_seconds = time.perf_counter()-setup_start
        solver.exponent = lambda row, u, theta: row.log_bound(u, theta)
        bound = (1-radii).ravel()
        history = []
        last = None
        status = "round_limit"
        for iteration in range(rounds):
            round_start = time.perf_counter()
            fit_start = time.perf_counter()
            fitting = solver.refit(rows, command)
            fit_seconds = time.perf_counter()-fit_start
            cached = None
            def model(x):
                nonlocal cached
                if cached is None or not np.array_equal(x, cached[0]):
                    cached = x.copy(), solver.evaluate(rows, x.reshape(reference.shape))
                return cached[1]
            values, _, _ = model(command.ravel())
            reserve = 2e-8
            x0 = np.r_[command.ravel(), max(0., reserve-values.min())+1e-4]
            def callback(x):
                if time.perf_counter()-started > per_case_seconds:
                    raise TimeoutError
            opt_start = time.perf_counter()
            try:
                result = solver.minimize(
                    lambda x: float(x[-1]+1e-5*np.sum((x[:-1]-reference.ravel())**2)), x0,
                    jac=lambda x: np.r_[2e-5*(x[:-1]-reference.ravel()), 1.],
                    bounds=list(zip(-bound, bound))+[(0., None)], method="SLSQP", callback=callback,
                    constraints=[dict(type="ineq", fun=lambda x: model(x[:-1])[0]+x[-1]-reserve,
                        jac=lambda x: np.column_stack((model(x[:-1])[1], np.ones(len(model(x[:-1])[0])))))],
                    options=dict(ftol=1e-11, maxiter=200))
            except TimeoutError:
                status = "time_limit"
                break
            optimize_seconds = time.perf_counter()-opt_start
            command = result.x[:-1].reshape(reference.shape)
            last = certify(checked, checked_meta["labels"], command, radii)
            history.append(dict(round=iteration+1, refit=fitting, refit_seconds=fit_seconds,
                optimization_seconds=optimize_seconds, certificate_seconds=last["certificate_seconds"],
                round_seconds=time.perf_counter()-round_start, risk_upper=last["risk_upper"],
                accepted=last["accepted"], density_refinements=len(last["density_refined_rows"]),
                slack=float(result.x[-1]), optimizer_success=bool(result.success), optimizer_status=str(result.message)))
            print(f"Anytime round{iteration+1} accepted={last['accepted']} "
                f"risk={last['risk_upper']:.9g} seconds={history[-1]['round_seconds']:.3f}", flush=True)
            if last["accepted"]:
                status = "complete_certificate_accepted"
                break
            if time.perf_counter()-started > per_case_seconds:
                status = "time_limit"
                break
        output = dict(accepted=False, status=status, history=history,
            setup_seconds=setup_seconds, seconds=time.perf_counter()-started,
            enumeration_disabled=True, density_initial_rows=active,
            initialization="Only repeated current intended command, clipped by original input bounds")
        if last is not None:
            output.update(last)
            # Acceptance is determined only by the full certificate, not optimizer status.
            if last["accepted"]:
                output.update(plan=command.tolist(), **meta)
        return output
    finally:
        risk_projection.paths = old_paths
