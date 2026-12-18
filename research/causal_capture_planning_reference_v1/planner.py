"""Ordinary SCP for causal nominal B capture; no native safety theorem."""
from dataclasses import dataclass
import time
import warnings
import numpy as np
import cvxpy as cp
from research.stopped_event_checkpoint_v1.seal import ROOT
from research.substep_jump_reference_v1.projection import lifted_free_motion
from research.projected_capture_bound_reference_v1.capture import endpoint_intervals, assignments
from research.coupled_capture_reference_v1.solver import Solver as EndpointSolver, endpoint_plan
from research.mission_obstruction_audit_v1.geometry import padded_gaps

KEYS = {'positions', 'velocities', 'queue', 'gains', 'delays', 'slots', 'target', 'wall_centers_history', 'wall_angles_history'}


def validate(context):
    if set(context) != KEYS:
        raise ValueError('Only declared public inputs allowed')
    shapes = dict(positions=(5, 2), velocities=(5, 2), queue=(5, 3, 2), gains=(5,), delays=(5,),
        slots=(5, 2), target=(2,), wall_centers_history=(2, 4, 2), wall_angles_history=(2, 4))
    out = {key: np.asarray(value, float).copy() for key, value in context.items()}
    if any(out[key].shape != shape or not np.isfinite(out[key]).all() for key, shape in shapes.items()):
        raise ValueError('Finite original-task public shapes required; wall history exactly2')
    if np.any(np.abs(out['queue']) > 1) or np.any(out['gains'] <= 0) or np.any(out['gains'] > 1):
        raise ValueError('Invalid public command or gain')
    d = out['delays']
    if np.any((d < 0) | (d > 3)) or np.any(d != d.astype(int)):
        raise ValueError('Integer point delays0..3 required')
    return out


def forecast(centers, angles, frames):
    centers, angles = np.asarray(centers, float), np.asarray(angles, float)
    if centers.shape != (2, 4, 2) or angles.shape != (2, 4):
        raise ValueError('Exactly2past/current wall observations, no future sequence')
    omega = np.arctan2(np.sin(angles[1]-angles[0]), np.cos(angles[1]-angles[0]))
    t = np.asarray(frames, float)
    return (centers[1]+t[:, None, None]*(centers[1]-centers[0]), angles[1]+t[:, None]*omega)


def support_plane(point, center, angle, wall):
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    half = np.array([.6, 1.5]) if wall < 2 else np.array([3., 0.])
    local = rotation.T@(point-center)
    delta = local-np.clip(local, -half, half)
    if np.linalg.norm(delta) <= 1e-12:
        axis = int(np.argmin(half-np.abs(local)))
        delta = np.zeros(2)
        delta[axis] = 1 if local[axis] >= 0 else -1
    normal = rotation@(delta/np.linalg.norm(delta))
    support = normal@center+np.abs(normal@rotation)@half
    return normal, support


@dataclass(frozen=True)
class Config:
    iterations: int = 4
    candidates: int = 4
    trust: float = .5
    clearance: float = .008
    capture: float = .155
    verification_tolerance: float = 2e-6


class HorizonProblem:
    def __init__(self, context, horizon, config):
        c = validate(context)
        self.c, self.h, self.cfg = c, int(horizon), config
        po, pj, vo, vj = lifted_free_motion(c['positions'], c['velocities'], list(c['queue'].transpose(1, 0, 2)),
            c['gains'], c['delays'], np.ones(5), np.full(5, .25), dt=.1, substeps=3, horizon=self.h)
        self.po = np.concatenate((c['positions'][None], po))
        self.vo = np.concatenate((c['velocities'][None], vo))
        self.pj = np.concatenate((np.zeros_like(pj[:1]), pj))
        self.vj = np.concatenate((np.zeros_like(vj[:1]), vj))
        self.nodes = n = len(self.po)
        times = np.r_[0, [j+(s == 3) for j in range(self.h) for s in range(4)]]
        self.centers, self.angles = forecast(c['wall_centers_history'], c['wall_angles_history'], times)
        pairs = [(i, j) for i in range(5) for j in range(i)]
        self.pair_i = np.array([node*5+i for node in range(n) for i, j in pairs])
        self.pair_j = np.array([node*5+j for node in range(n) for i, j in pairs])
        self.wall_i = np.array([node*5+i for node in range(n) for i in range(5) for _ in range(4)])
        self.u = u = cp.Variable(self.h*10)
        p = cp.reshape(self.pj.reshape(n*10, self.h*10)@u+self.po.ravel(), (n*5, 2), order='C')
        v = cp.reshape(self.vj.reshape(n*10, self.h*10)@u+self.vo.ravel(), (n*5, 2), order='C')
        self.reference = cp.Parameter(self.h*10)
        self.slots = cp.Parameter((5, 2))
        self.pair_normals = cp.Parameter((n*10, 2))
        self.wall_normals = cp.Parameter((n*20, 2))
        self.wall_supports = cp.Parameter(n*20)
        self.pair_slack, self.wall_slack = cp.Variable(n*10, nonneg=True), cp.Variable(n*20, nonneg=True)
        end, center = p[-5:], cp.sum(p[-5:], axis=0)/5
        constraints = [cp.abs(u) <= 1, cp.abs(u-self.reference) <= config.trust,
            cp.abs(p) <= 3, cp.norm(v, axis=1) <= .8,
            cp.norm(center-c['target']) <= config.capture,
            cp.sum(cp.norm(end-cp.vstack([center]*5)-self.slots, axis=1))/5 <= config.capture,
            cp.sum(cp.multiply(self.pair_normals, p[self.pair_i]-p[self.pair_j]), axis=1)
                >= .14+config.clearance-self.pair_slack,
            cp.sum(cp.multiply(self.wall_normals, p[self.wall_i]), axis=1)
                >= self.wall_supports+.07+4/600+config.clearance-self.wall_slack]
        objective = 1000*(cp.sum(self.pair_slack)+cp.sum(self.wall_slack))+.01*cp.sum_squares(u)+.01*cp.sum_squares(u-self.reference)
        self.problem = cp.Problem(cp.Minimize(objective), constraints)
        assert self.problem.is_dpp()

    def rollout(self, plan):
        flat = np.asarray(plan).ravel()
        return self.po+np.einsum('hnad,d->hna', self.pj, flat), self.vo+np.einsum('hnad,d->hna', self.vj, flat)

    def update_planes(self, plan):
        guide, _ = self.rollout(plan)
        flat = guide.reshape(-1, 2)
        delta = flat[self.pair_i]-flat[self.pair_j]
        bad = np.linalg.norm(delta, axis=1) < 1e-10
        initial = np.tile(self.c['positions'], (self.nodes, 1))
        delta[bad] = (initial[self.pair_i]-initial[self.pair_j])[bad]
        norms = np.linalg.norm(delta, axis=1)
        if np.any(norms < 1e-12):
            raise ValueError('Undefined pair separation direction')
        self.pair_normals.value = delta/norms[:, None]
        normals, supports = [], []
        for t in range(self.nodes):
            for i in range(5):
                for w in range(4):
                    normal, support = support_plane(guide[t, i], self.centers[t, w], self.angles[t, w], w)
                    normals.append(normal)
                    supports.append(support)
        self.wall_normals.value, self.wall_supports.value = np.array(normals), np.array(supports)

    def check(self, plan, slots):
        p, v = self.rollout(plan)
        literal, padded = padded_gaps(p, self.centers, self.angles)
        center = p[-1].mean(0)
        shape = np.linalg.norm(p[-1]-center-slots, axis=-1).mean()
        distance = np.linalg.norm(center-self.c['target'])
        speed, coordinate = np.linalg.norm(v, axis=-1).max(), np.abs(p).max()
        tol, cfg = self.cfg.verification_tolerance, self.cfg
        accepted = bool(np.abs(plan).max() <= 1 and padded.min() >= cfg.clearance-tol
            and shape <= cfg.capture+tol and distance <= cfg.capture+tol and speed <= .8+tol and coordinate <= 3+tol)
        return dict(accepted=accepted, minimum_padded_gap_m=float(padded.min()), minimum_literal_gap_m=float(literal.min()),
            shape=float(shape), center_distance=float(distance), maximum_speed=float(speed),
            maximum_coordinate=float(coordinate), energy=float(np.square(plan).sum()))

    def solve(self, guide, slots):
        self.update_planes(guide)
        self.reference.value, self.slots.value = guide.ravel(), slots
        begin = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                self.problem.solve(solver='CLARABEL', max_iter=150, tol_gap_abs=1e-8,
                                   tol_gap_rel=1e-8, tol_feas=1e-8, warm_start=False)
                record = dict(status=self.problem.status)
                if self.u.value is not None and np.isfinite(self.u.value).all():
                    plan = np.clip(self.u.value.reshape(self.h, 5, 2), -1, 1)
                    record.update(self.check(plan, slots))
                    record['accepted'] &= self.problem.status == 'optimal'
                    record['geometric_slack_sum'] = float(self.pair_slack.value.sum()+self.wall_slack.value.sum())
                else:
                    record['accepted'], plan = False, None
            except Exception as error:
                record, plan = dict(status='exception', accepted=False, error=f'{type(error).__name__}: {error}'), None
        record.update(warnings=[str(w.message) for w in caught], elapsed_seconds=time.perf_counter()-begin)
        return record, plan


def plan_horizon(context, horizon, *, config=Config()):
    start = time.perf_counter()
    c = validate(context)
    lo, hi = endpoint_intervals(c['positions'][None], c['velocities'][None], c['queue'][None],
        c['gains'][None], c['delays'][None], horizon, np.eye(2))
    lo, hi = lo[0].T, hi[0].T
    endpoint = EndpointSolver().solve(lo, hi, c['slots'], c['target'], config.capture)
    summary = dict(horizon=horizon, accepted=False, attempts=[], nominal_lower_bound=float(endpoint['lower'].min()),
                   endpoint_solver_status=endpoint['status'], original_theory=False)
    if endpoint['lower'].min() > config.capture+1e-8:
        summary.update(reason='free_endpoint_relaxation_excludes_capture', elapsed_seconds=time.perf_counter()-start)
        return summary, None
    problem = HorizonProblem(c, horizon, config)
    best, best_energy = None, np.inf
    ranks = np.argsort(endpoint['upper'], kind='stable')[:config.candidates]
    for assignment in ranks:
        slots = c['slots'][assignments(5)[assignment]]
        x = np.clip(endpoint['endpoints'][assignment], lo, hi)
        constant = endpoint_plan(c['positions'], c['velocities'], c['queue'], c['gains'], c['delays'], horizon, x)
        for seed, initial in enumerate((constant, np.zeros_like(constant))):
            guide = initial.copy()
            for iteration in range(config.iterations):
                record, candidate = problem.solve(guide, slots)
                record.update(assignment=int(assignment), seed=seed, iteration=iteration)
                summary['attempts'].append(record)
                if candidate is not None:
                    guide = candidate
                if record['accepted'] and record['energy'] < best_energy:
                    best, best_energy = candidate.copy(), record['energy']
                    summary.update(accepted=True, selected_assignment=int(assignment), selected_seed=seed,
                                   selected_iteration=iteration, selected_check=dict(record))
    summary.update(elapsed_seconds=time.perf_counter()-start, reason='accepted_nominal_only' if best is not None else 'no_qualified_local_plan')
    return summary, best
