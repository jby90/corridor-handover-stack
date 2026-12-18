"""Standard convex downstream preview, not an original control theorem."""
import time
import numpy as np
import cvxpy as cp
from research.causal_capture_planning_reference_v1.planner import (
    Config, HorizonProblem, validate, endpoint_intervals, EndpointSolver,
    assignments, endpoint_plan, padded_gaps)
from research.rotating_capture_reference_v1.planner import forecast_context

PREVIEW = 12
REGULARIZATION = 1e-4


def next_waypoint(value):
    value = np.asarray(value, float)
    if value.shape != (2,) or not np.isfinite(value).all():
        raise ValueError('Finite known next mission waypoint required')
    return value.copy()


class PreviewProblem(HorizonProblem):
    def __init__(self, context, capture_horizon, next_target, config=Config(), *, preview=PREVIEW):
        self.capture_horizon = int(capture_horizon)
        self.next_target = next_waypoint(next_target)
        if self.capture_horizon != capture_horizon or self.capture_horizon < 1 or int(preview) != preview or preview < 1:
            raise ValueError('Positive integer capture and continuation lengths required')
        super().__init__(context, self.capture_horizon+int(preview), config)
        n, u, c = self.nodes, self.u, self.c
        p = cp.reshape(self.pj.reshape(n*10, self.h*10)@u+self.po.ravel(), (n*5, 2), order='C')
        v = cp.reshape(self.vj.reshape(n*10, self.h*10)@u+self.vo.ravel(), (n*5, 2), order='C')
        b = p[4*self.capture_horizon*5:(4*self.capture_horizon+1)*5]
        center = cp.sum(b, axis=0)/5
        end_center = cp.sum(p[-5:], axis=0)/5
        constraints = [cp.abs(u) <= 1, cp.abs(u-self.reference) <= config.trust,
            cp.abs(p) <= 3, cp.norm(v, axis=1) <= .8,
            cp.norm(center-c['target']) <= config.capture,
            cp.sum(cp.norm(b-cp.vstack([center]*5)-self.slots, axis=1))/5 <= config.capture,
            cp.sum(cp.multiply(self.pair_normals, p[self.pair_i]-p[self.pair_j]), axis=1)
                >= .14+config.clearance-self.pair_slack,
            cp.sum(cp.multiply(self.wall_normals, p[self.wall_i]), axis=1)
                >= self.wall_supports+.07+4/600+config.clearance-self.wall_slack]
        objective = (1000*(cp.sum(self.pair_slack)+cp.sum(self.wall_slack))
            +cp.sum_squares(end_center-self.next_target)
            +REGULARIZATION*(cp.sum_squares(u)+cp.sum_squares(u-self.reference)))
        self.problem = cp.Problem(cp.Minimize(objective), constraints)
        assert self.problem.is_dpp()

    def check(self, plan, slots):
        p, v = self.rollout(plan)
        literal, padded = padded_gaps(p, self.centers, self.angles)
        b = p[4*self.capture_horizon]
        center = b.mean(0)
        shape = np.linalg.norm(b-center-slots, axis=-1).mean()
        distance = np.linalg.norm(center-self.c['target'])
        speed, coordinate = np.linalg.norm(v, axis=-1).max(), np.abs(p).max()
        downstream = float(np.linalg.norm(p[-1].mean(0)-self.next_target))
        energy = float(np.square(plan).sum())
        tol, cfg = self.cfg.verification_tolerance, self.cfg
        accepted = bool(np.isfinite(plan).all() and np.abs(plan).max() <= 1
            and padded.min() >= cfg.clearance-tol and shape <= cfg.capture+tol
            and distance <= cfg.capture+tol and speed <= .8+tol and coordinate <= 3+tol)
        return dict(accepted=accepted, minimum_padded_gap_m=float(padded.min()),
            minimum_literal_gap_m=float(literal.min()), shape=float(shape),
            center_distance=float(distance), maximum_speed=float(speed),
            maximum_coordinate=float(coordinate), energy=energy,
            continuation_distance=downstream, selection_cost=downstream**2+REGULARIZATION*energy,
            capture_node=4*self.capture_horizon,
            capture_centroid_velocity=v[4*self.capture_horizon].mean(0).tolist())


def plan_handoff(context, horizon, next_target, *, config=Config()):
    started = time.perf_counter()
    c = validate(context)
    next_target = next_waypoint(next_target)
    lo, hi = endpoint_intervals(c['positions'][None], c['velocities'][None], c['queue'][None],
        c['gains'][None], c['delays'][None], horizon, np.eye(2))
    lo, hi = lo[0].T, hi[0].T
    endpoint = EndpointSolver().solve(lo, hi, c['slots'], c['target'], config.capture)
    summary = dict(horizon=horizon, preview=PREVIEW, accepted=False, attempts=[],
        nominal_lower_bound=float(endpoint['lower'].min()), endpoint_solver_status=endpoint['status'],
        next_target=next_target.tolist(), original_theory=False)
    if endpoint['lower'].min() > config.capture+1e-8:
        summary.update(reason='free_endpoint_relaxation_excludes_capture', elapsed_seconds=time.perf_counter()-started)
        return summary, None
    problem = PreviewProblem(c, horizon, next_target, config)
    best, best_cost = None, np.inf
    ranks = np.argsort(endpoint['upper'], kind='stable')[:config.candidates]
    for assignment in ranks:
        slots = c['slots'][assignments(5)[assignment]]
        x = np.clip(endpoint['endpoints'][assignment], lo, hi)
        prefix = endpoint_plan(c['positions'], c['velocities'], c['queue'], c['gains'], c['delays'], horizon, x)
        constant = np.concatenate((prefix, np.zeros((PREVIEW, 5, 2))))
        for seed, initial in enumerate((constant, np.zeros_like(constant))):
            guide = initial.copy()
            for iteration in range(config.iterations):
                record, candidate = problem.solve(guide, slots)
                record.update(assignment=int(assignment), seed=seed, iteration=iteration)
                summary['attempts'].append(record)
                if candidate is not None:
                    guide = candidate
                if record['accepted'] and record['selection_cost'] < best_cost:
                    best, best_cost = candidate.copy(), record['selection_cost']
                    summary.update(accepted=True, selected_assignment=int(assignment), selected_seed=seed,
                        selected_iteration=iteration, selected_check=dict(record))
    if best is not None:
        summary['selected_preview_commands'] = best.tolist()
    summary.update(elapsed_seconds=time.perf_counter()-started,
        reason='accepted_nominal_only' if best is not None else 'no_qualified_local_plan')
    return summary, None if best is None else best[:horizon].copy()


def query(payload):
    context, horizon, next_target = payload
    if horizon not in (12, 20):
        raise ValueError('Frozen capture routing supports H12thenH20only')
    started = time.perf_counter()
    predicted, omega = forecast_context(context, horizon)
    result, plan = plan_handoff(predicted, horizon, next_target)
    result.update(angular_increment_per_frame=omega, terminal_rotation_from_public_slot_basis=omega*horizon,
        terminal_prediction_is_causal_not_actual_future=True,
        elapsed_with_terminal_prediction_seconds=time.perf_counter()-started)
    return result, plan
