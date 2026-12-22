"""Standard conservative interval LP/QP restoration, not a new control theory."""
from dataclasses import dataclass
import time
import warnings

import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning

from tcfm_mappo.joint_queue_projection import box_support
from research.substep_jump_reference_v1.projection import lifted_free_motion, lifted_walls


@dataclass(frozen=True)
class Config:
    horizon: int = 8
    clearance: float = .002
    smooth_weight: float = .02
    sqp_iterations: int = 2
    tolerance: float = 2e-5
    width_penalty: float = 1e-5


class Rows:
    def __init__(self):
        self.row, self.col, self.value, self.lower = [], [], [], []

    def add(self, coefficients, lower):
        row = len(self.lower)
        for column, value in coefficients.items():
            if abs(value) > 1e-14:
                self.row.append(row); self.col.append(column); self.value.append(value)
        self.lower.append(lower)

    def build(self, dimensions):
        return sparse.csc_matrix((self.value, (self.row, self.col)), shape=(len(self.lower), dimensions)), np.array(self.lower)


def compile_problem(positions, velocities, forecast, nominal, reference, walls, family, masses, drags,
                    *, dt=.1, substeps=3, radius=.07, padding=0., config=Config()):
    n, horizon = len(positions), config.horizon
    valid = forecast.lower[0] <= forecast.upper[0]
    groups, by_robot = [], [[] for _ in range(n)]
    for r in range(n):
        for d in range(4):
            mask = valid[r, d]
            if mask.any():
                by_robot[r].append(len(groups))
                groups.append((r, d, float(forecast.lower[0, r, d, mask].min()), float(forecast.upper[0, r, d, mask].max())))
    if not all(by_robot):
        raise RuntimeError("Empty delay mode")
    m, controls = len(groups), horizon * n * 2
    dimensions = controls + 4 * horizon * m + 1
    slack = dimensions - 1
    low = lambda t, q, a: controls + (t * m + q) * 2 + a
    high = lambda t, q, a: controls + 2 * horizon * m + (t * m + q) * 2 + a
    rows, relaxed = Rows(), []
    for q, (robot, delay, gl, gh) in enumerate(groups):
        healthy = bool(forecast.healthy[0, robot])
        for t in range(horizon):
            noise = 0. if healthy else forecast.noise.noise_bound(forecast.frame + t)
            for a in range(2):
                il, ih, source = low(t, q, a), high(t, q, a), t - delay
                for gain in (gl, gh):
                    if source >= 0:
                        u = (source * n + robot) * 2 + a
                        rows.add({u: gain, il: -1.}, noise)
                        rows.add({ih: 1., u: -gain}, noise)
                        if healthy:
                            rows.add({il: 1., u: -gain}, 0.)
                            rows.add({u: gain, ih: -1.}, 0.)
                    else:
                        index = len(forecast.history) + source
                        if index >= 0:
                            lower_command, upper_command = forecast.history[index]
                            if not np.array_equal(lower_command, upper_command):
                                raise ValueError("Past transmitted commands must be known")
                            value = lower_command[0, robot, a]
                        else:
                            value = 0.
                        rows.add({il: -1.}, noise - gain * value)
                        rows.add({ih: 1.}, noise + gain * value)
                if not healthy:
                    rows.add({il: -1., low(t - 1, q, a): 1.} if t else {il: -1.},
                        0. if t else -forecast.force_lower[0, robot, a])
                    rows.add({ih: 1., high(t - 1, q, a): -1.} if t else {ih: 1.},
                        0. if t else forecast.force_upper[0, robot, a])
                rows.add({ih: 1., il: -1.}, 0.)
    base, jac, _, _ = lifted_free_motion(positions, velocities, [], np.ones(n), np.zeros(n, int), masses, drags,
        dt=dt, substeps=substeps, horizon=horizon)
    kernels = np.empty((len(base), n, horizon))
    for r in range(n):
        for t in range(horizon):
            kernels[:, r, t] = jac[:, r, 0, (t * n + r) * 2]
    gpoint, dpoint = np.zeros(n), np.zeros(n, int)
    for r in range(n):
        _, dpoint[r], gl, gh = groups[by_robot[r][0]]
        gpoint[r] = (gl + gh) / 2
    history = [lo[0] for lo, _ in forecast.history]
    offset, point_jac, _, _ = lifted_free_motion(positions, velocities, history, gpoint, dpoint, masses, drags,
        dt=dt, substeps=substeps, horizon=horizon)
    points = offset + np.einsum("snad,d->sna", point_jac, np.asarray(reference).reshape(-1))
    expanded = lifted_walls(walls, horizon, substeps)
    indices = np.array([t + (s == substeps) for t in range(horizon) for s in range(substeps + 1)])
    wall_error = family.envelope(indices * dt)["shape"]

    def support(s, q, normal, minimum=True):
        r = groups[q][0]
        result = {}
        for a in range(2):
            selected = low if ((normal[a] >= 0) == minimum) else high
            for t in range(horizon):
                coefficient = normal[a] * kernels[s, r, t]
                if coefficient:
                    index = selected(t, q, a)
                    result[index] = result.get(index, 0.) + coefficient
        return result

    def constraint(coefficients, rhs):
        coefficients[slack] = 1.
        relaxed.append(len(rows.lower))
        rows.add(coefficients, rhs)

    for s in range(len(base)):
        for i in range(n):
            for j in range(i + 1, n):
                delta = points[s, i] - points[s, j]
                if np.linalg.norm(delta) < 1e-10:
                    delta = np.asarray(positions[i]) - positions[j]
                if np.linalg.norm(delta) < 1e-10:
                    delta = np.array([1., 0.])
                normal = delta / np.linalg.norm(delta)
                for qi in by_robot[i]:
                    for qj in by_robot[j]:
                        coefficients = support(s, qi, normal)
                        for index, value in support(s, qj, -normal).items():
                            coefficients[index] = coefficients.get(index, 0.) + value
                        constraint(coefficients, 2 * radius + config.clearance - normal @ (base[s, i] - base[s, j]))
            for w, wall in enumerate(expanded):
                center, angle = wall["centers"][s], wall["angles"][s]
                if wall["width"] > 0:
                    normal, point, _ = box_support(points[s, i], center, angle, wall["length"], wall["width"])
                else:
                    tangent = np.array([np.cos(angle), np.sin(angle)])
                    point = center + np.clip((points[s, i] - center) @ tangent, -wall["length"] / 2, wall["length"] / 2) * tangent
                    delta = points[s, i] - point
                    normal = delta / max(np.linalg.norm(delta), 1e-12)
                rhs = radius + padding + config.clearance + (wall_error[s] if w < 2 else 0.) - normal @ (base[s, i] - point)
                for q in by_robot[i]:
                    constraint(support(s, q, normal), rhs)
            for q in by_robot[i]:
                for a in range(2):
                    normal = np.eye(2)[a]
                    constraint(support(s, q, normal), -3. - base[s, i, a])
                    constraint(support(s, q, -normal), base[s, i, a] - 3.)
    matrix, lower = rows.build(dimensions)
    return dict(matrix=matrix, lower=lower, controls=controls, dimensions=dimensions, slack=slack,
        modes=m, groups=groups, force_block=2 * horizon * m, relaxed_rows=np.array(relaxed), kernel=kernels)


def solve_local(positions, velocities, forecast, nominal, reference, walls, family, masses, drags,
                *, dt=.1, substeps=3, radius=.07, padding=0., config=Config()):
    started = time.perf_counter()
    problem = compile_problem(positions, velocities, forecast, nominal, reference, walls, family, masses, drags,
        dt=dt, substeps=substeps, radius=radius, padding=padding, config=config)
    n, h = len(positions), config.horizon
    dimensions, controls, slack = problem["dimensions"], problem["controls"], problem["slack"]
    bounds = [(-1., 1.)] * controls + [(None, None)] * (dimensions - controls - 1) + [(0., None)]
    objective = np.zeros(dimensions); objective[slack] = 1.
    # SciPy explicitly forwards native HiGHS options but warns about their names.
    # Limit each worker to one solver thread without suppressing numeric warnings.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected: .*'threads': 1.*passed to HiGHS verbatim", category=OptimizeWarning)
        first = linprog(objective, A_ub=-problem["matrix"], b_ub=-problem["lower"], bounds=bounds, method="highs",
            options={"primal_feasibility_tolerance": 1e-7, "dual_feasibility_tolerance": 1e-7, "threads": 1})
    diagnostic = dict(lp_status=int(first.status), lp_message=first.message, modes=problem["modes"],
        variables=dimensions, constraints=problem["matrix"].shape[0], scope="local interval relaxation, not global physical feasibility")
    if not first.success:
        return None, dict(diagnostic, seconds=time.perf_counter() - started)
    attained = max(0., float(first.x[slack]))
    identity = sparse.eye(dimensions, format="csc")
    difference = sparse.diags([-np.ones(controls - n * 2), np.ones(controls - n * 2)], [0, n * 2],
        shape=(controls - n * 2, controls), format="csc")
    penalty = sparse.eye(controls, format="csc") + config.smooth_weight * difference.T @ difference
    full_penalty = sparse.block_diag((penalty, sparse.eye(dimensions - controls, format="csc") * 1e-8), format="csc")
    target = np.repeat(np.asarray(nominal)[None], h, axis=0).reshape(-1)
    q = np.zeros(dimensions); q[:controls] = -target
    block = problem["force_block"]
    q[controls:controls + block] = -config.width_penalty
    q[controls + block:controls + 2 * block] = config.width_penalty
    lower = np.r_[problem["lower"], [-1.] * controls, [-np.inf] * (dimensions - controls - 1), 0.]
    upper = np.r_[[np.inf] * len(problem["lower"]), [1.] * controls,
        [np.inf] * (dimensions - controls - 1), attained + min(1e-7, config.tolerance * .01)]
    matrix = sparse.vstack((problem["matrix"], identity), format="csc")
    solver = osqp.OSQP()
    solver.setup(P=sparse.triu(full_penalty, format="csc"), q=q, A=matrix, l=lower, u=upper,
        verbose=False, polishing=True, eps_abs=1e-6, eps_rel=1e-6, max_iter=10000)
    solver.warm_start(x=first.x)
    second = solver.solve(raise_error=False)
    x = second.x if second.info.status_val == 1 and second.x is not None else first.x
    violation = max(float(np.max(lower - matrix @ x)), float(np.max(matrix @ x - upper)))
    if not np.isfinite(x).all() or violation > config.tolerance * 2:
        x = first.x
    diagnostic.update(local_minimum_shared_slack=attained, qp_status=second.info.status,
        qp_status_val=int(second.info.status_val), maximum_primal_violation=violation,
        seconds=time.perf_counter() - started, positive_slack_is_not_safe=True)
    return x[:controls].reshape(h, n, 2), diagnostic
