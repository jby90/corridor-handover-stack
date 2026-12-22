"""Standard local CVaR epigraph QP with explicit minimum-relaxation fallback."""
import time
import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import linprog
from research.scenario_cvar_filter_v1.risk import Evaluator, cvar

EPSILON = .05
TOLERANCE = 1e-5
ITERATIONS = 3


def local_qp(reference, current, losses, jacobian):
    d, n = len(current), len(losses)
    # Variables: full command plan, VaR threshold, scenario excesses, relaxation.
    loss_matrix = sparse.hstack((sparse.csc_matrix(jacobian), -np.ones((n, 1)),
        -sparse.eye(n), sparse.csc_matrix((n, 1))), format='csc')
    risk_row = sparse.csc_matrix(np.r_[np.zeros(d), 1., np.full(n, 1/(n*EPSILON)), -1.][None])
    inequality = sparse.vstack((loss_matrix, risk_row), format='csc')
    bound = np.r_[jacobian@current-losses, 0.]
    low = np.r_[np.maximum(-1., current-.5), -np.inf, np.zeros(n), 0.]
    high = np.r_[np.minimum(1., current+.5), np.inf, np.full(n, np.inf), 0.]
    total = d+n+2
    penalty = sparse.diags(np.r_[np.ones(d), 1e-8, np.full(n, 1e-8), 1e-8], format='csc')
    linear = np.r_[-reference, np.zeros(n+2)]
    matrix = sparse.vstack((inequality, sparse.eye(total)), format='csc')
    lower = np.r_[np.full(n+1, -np.inf), low]
    upper = np.r_[bound, high]
    rows = []

    def solve():
        qp = osqp.OSQP()
        qp.setup(P=penalty, q=linear, A=matrix, l=lower, u=upper, verbose=False,
                 polishing=True, eps_abs=1e-6, eps_rel=1e-6, max_iter=10000)
        answer = qp.solve(raise_error=False)
        rows.append(dict(status=answer.info.status, iterations=int(answer.info.iter)))
        if answer.info.status_val != 1 or answer.x is None or not np.isfinite(answer.x).all():
            return None
        violation = max(float(np.max(lower-matrix@answer.x)), float(np.max(matrix@answer.x-upper)))
        if violation > TOLERANCE:
            return None
        return answer.x

    result = solve()
    relaxation = 0.
    lp_status = None
    if result is None:
        relaxed_high = high.copy()
        relaxed_high[-1] = np.inf
        objective = np.zeros(total)
        objective[-1] = 1.
        lp = linprog(objective, A_ub=inequality, b_ub=bound,
            bounds=list(zip(low, relaxed_high)), method='highs')
        lp_status = int(lp.status)
        if not lp.success or lp.x is None or not np.isfinite(lp.x).all():
            return None, dict(QP=rows, LP_status=lp_status, failed=True)
        relaxation = float(lp.x[-1])
        upper[-1] = relaxation+1e-6
        result = solve()
    return (None if result is None else np.clip(result[:d], -1., 1.)), dict(
        QP=rows, LP_status=lp_status, linearized_relaxation_m=relaxation, failed=result is None)


class Projector:
    def __init__(self, samples=64, seed=2026110517, device='cuda:0'):
        self.evaluator = Evaluator(samples=samples, seed=seed, device=device)
        self.rows, self.plans = [], []

    def project(self, context, reference, frame):
        started = time.perf_counter()
        reference = np.asarray(reference, dtype=np.float32).copy()
        self.evaluator.bind(context, reference.shape[1])
        before_counts = (self.evaluator.value_calls, self.evaluator.jacobian_calls,
                         self.evaluator.scenario_trajectories)
        losses, _ = self.evaluator.evaluate(reference)
        before = cvar(losses)
        candidate, current_loss, current_risk = reference.copy(), losses, before.copy()
        iterations = []
        for iteration in range(ITERATIONS):
            active = current_risk > TOLERANCE
            if not active.any():
                break
            _, jacobian = self.evaluator.evaluate(candidate, gradient=True)
            proposal = candidate.copy()
            diagnostics = []
            for e in range(len(reference)):
                if not active[e]:
                    diagnostics.append(dict(inactive=True))
                    continue
                plan, diagnostic = local_qp(reference[e].flatten(), candidate[e].flatten(),
                    current_loss[e], jacobian[e])
                diagnostics.append(diagnostic)
                if plan is not None:
                    proposal[e] = plan.reshape(reference.shape[1:])
            accepted = np.zeros(len(reference), bool)
            for line in range(4):
                trial = candidate+(proposal-candidate)*(0.5**line)
                trial_loss, _ = self.evaluator.evaluate(trial)
                trial_risk = cvar(trial_loss)
                improve = active & ~accepted & ((trial_risk <= TOLERANCE) | (trial_risk < current_risk-1e-7))
                candidate[improve], current_loss[improve], current_risk[improve] = (
                    trial[improve], trial_loss[improve], trial_risk[improve])
                accepted |= improve
                if (accepted | ~active).all():
                    break
            iterations.append(dict(index=iteration, solvers=diagnostics, accepted=accepted.tolist(),
                risk_after=current_risk.tolist()))
            if not accepted.any():
                break
        final_loss, _ = self.evaluator.evaluate(candidate)
        after = cvar(final_loss)
        assert np.isfinite(candidate).all() and np.max(np.abs(candidate)) <= 1.
        assert (after <= before+2e-6).all()
        row = dict(frame=frame, before_CVaR_m=before.tolist(), after_CVaR_m=after.tolist(),
            before_violating_scenarios=(losses > 0).sum(1).tolist(),
            after_violating_scenarios=(final_loss > 0).sum(1).tolist(),
            before_minimum_padded_margin_m=(.008-losses.max(1)).tolist(),
            after_minimum_padded_margin_m=(.008-final_loss.max(1)).tolist(),
            sampled_feasible=(after <= TOLERANCE).tolist(), iterations=iterations,
            first_command_max_change=np.abs(candidate[:, 0]-reference[:, 0]).max((1, 2)).tolist(),
            elapsed_seconds=time.perf_counter()-started,
            value_calls=self.evaluator.value_calls-before_counts[0],
            jacobian_calls=self.evaluator.jacobian_calls-before_counts[1],
            scenario_trajectories=self.evaluator.scenario_trajectories-before_counts[2],
            hypothetical_scenario_frames=(self.evaluator.scenario_trajectories-before_counts[2])*reference.shape[1],
            safety_certified=False, original_theory=False)
        self.rows.append(row)
        self.plans.append(candidate.copy())
        return candidate, row
