"""Finite-tube Chernoff bounds with retained refresh-noise memory.

The law is known; gain/delay remain set-valued. No recursive feasibility claim.
"""

from itertools import product
from functools import lru_cache
import sys
from pathlib import Path
import time

import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE.parent / "hold_memory_support_v1")]
from filter import Robot, free_response
from tcfm_mappo.joint_queue_projection import affine_free_motion, box_support


@lru_cache(None)
def paths(h):
    holds = np.asarray(list(product((False, True), repeat=h)))
    sources = np.empty(holds.shape, dtype=int)
    current = np.full(len(holds), -1, dtype=int)
    for t in range(h):
        current = np.where(holds[:, t], current, t)
        sources[:, t] = current
    return holds, sources


def pattern_arrays(robot, radii, weights, gain, delay, sigma):
    """One affine lower mean and exact future-refresh variance per hold path.

    Immutable queued refreshes use the old clipped noise box. Future refreshes
    use Gaussian draws; a held draw contributes through its summed weights.
    """
    h = len(radii)
    _, sources = paths(h)
    coeff = np.zeros((len(sources), h, 2))
    constant, variance = np.zeros(len(sources)), np.zeros(len(sources))
    for source in range(-1, h):
        q = (sources == source).astype(float) @ weights
        if source < 0:
            constant += q @ robot.previous_force - np.abs(q).sum(axis=1) * robot.initial_error
        elif source < delay:
            index = len(robot.history) + source - delay
            command = robot.history[index] if index >= 0 else np.zeros(2)
            low = np.clip(gain * command - robot.noise, -1, 1)
            high = np.clip(gain * command + robot.noise, -1, 1)
            constant += (np.where(q >= 0, low, high) * q).sum(axis=1)
        else:
            index = source - delay
            coeff[:, index] += gain * q
            constant -= gain * (np.abs(q) * radii[index]).sum(axis=1)
            variance += sigma**2 * (q*q).sum(axis=1)
    return coeff.reshape(len(sources), -1), constant, variance


def log_probabilities(h, probability):
    holds, _ = paths(h)
    if probability == 0:
        return np.where(holds.any(axis=1), -np.inf, 0.)
    if probability == 1:
        return np.where(holds.all(axis=1), 0., -np.inf)
    return holds.sum(axis=1)*np.log(probability)+(~holds).sum(axis=1)*np.log1p(-probability)


def segment_log_mgf(centers, radii, weights, previous, theta, probability, sigma):
    """Independent O(H^2) renewal-DP reference for delay-free future refreshes."""
    h = len(centers)
    prefix = np.concatenate((np.zeros((1, 2)), np.cumsum(weights, axis=0)))
    if probability == 0:
        return float(np.sum(-theta*np.sum(centers*weights-np.abs(weights)*radii, axis=1)
                            + .5*theta**2*sigma**2*np.sum(weights**2, axis=1)))
    p, refresh = np.log(probability), np.log1p(-probability)
    dp = np.full(h, -np.inf)
    for start in range(h-1, -1, -1):
        candidates = []
        for stop in range(start+1, h+1):
            q = prefix[stop]-prefix[start]
            mean = q@centers[start]-np.abs(q)@radii[start]
            value = (stop-start-1)*p-theta*mean+.5*theta**2*sigma**2*(q@q)
            if stop < h:
                value += refresh+dp[stop]
            candidates.append(value)
        dp[start] = logsumexp(candidates)
    choices = [h*p-theta*(prefix[h]@previous)]
    choices.extend(start*p+refresh-theta*(prefix[start]@previous)+dp[start] for start in range(h))
    return float(logsumexp(choices))


class ForceLaw:
    def __init__(self, robot, radii, weights, sigma=.04, hold_modes=(0., .15), mode="mixture"):
        self.h, self.mode = len(radii), mode
        self.deterministic = robot.noise == 0 and robot.max_holds == 0
        self.families = []
        for gain in robot.gains:
            for delay in robot.delays:
                coeff, constant, variance = pattern_arrays(robot, radii, weights, gain, delay,
                    0. if self.deterministic else sigma)
                if self.deterministic:
                    self.families.append((coeff[:1], constant[:1], variance[:1], np.zeros(1)))
                else:
                    for probability in hold_modes:
                        lp = log_probabilities(self.h, probability)
                        mask = np.isfinite(lp)
                        self.families.append((coeff[mask], constant[mask], variance[mask], lp[mask]))

    def evaluate(self, command, theta):
        best = None
        for coeff, constant, variance, lp in self.families:
            mean = coeff @ command.reshape(-1) + constant
            terms = -theta*mean+.5*theta**2*variance
            if self.mode == "worst_path":
                index = int(np.argmax(terms))
                value, gradient = float(terms[index]), -theta*coeff[index]
            else:
                terms = terms+lp
                value = float(logsumexp(terms))
                gradient = -theta*(np.exp(terms-value) @ coeff)
            if best is None or value > best[0]:
                best = value, gradient
        return best


def templates(state):
    robots = load_robots(state)
    reference = np.asarray(state["reference"])
    h, n, _ = reference.shape
    offset, jac, _, _ = affine_free_motion(np.stack([r.position for r in robots]),
        np.stack([r.velocity for r in robots]), np.stack([r.history for r in robots], axis=1),
        np.asarray(state["estimated_gains"]), np.asarray(state["estimated_delays"]),
        [r.mass for r in robots], [r.drag for r in robots], dt=state["dt"],
        substeps=state["substeps"], horizon=h)
    forecast = offset+np.einsum("hnad,d->hna", jac, reference.reshape(-1))
    dynamics = [free_response(r, h, state["dt"], state["substeps"]) for r in robots]
    rows = []
    for k in range(h):
        for i in range(n):
            for j in range(i+1, n):
                relative = forecast[k, i]-forecast[k, j]
                if np.linalg.norm(relative) < 1e-10:
                    raise ValueError("Undefined pair plane")
                normal = relative / np.linalg.norm(relative)
                rows.append(dict(terms=[(i, dynamics[i][1][k, :, None]*normal),
                    (j, -dynamics[j][1][k, :, None]*normal)],
                    base=normal@(dynamics[i][0][k]-dynamics[j][0][k]),
                    target=2*state["radius"]+state["clearance"], kind="pair", endpoint=k+1))
            for wall in state["walls"]:
                center, angle = np.asarray(wall["centers"][k]), wall["angles"][k]
                if wall["width"] > 0:
                    normal, point, _ = box_support(forecast[k, i], center, angle, wall["length"], wall["width"])
                else:
                    tangent = np.array([np.cos(angle), np.sin(angle)])
                    point = center+np.clip((forecast[k, i]-center)@tangent, -wall["length"]/2, wall["length"]/2)*tangent
                    delta = forecast[k, i]-point
                    if np.linalg.norm(delta) < 1e-10:
                        raise ValueError("Undefined wall plane")
                    normal = delta/np.linalg.norm(delta)
                rows.append(dict(terms=[(i, dynamics[i][1][k, :, None]*normal)],
                    base=normal@(dynamics[i][0][k]-point),
                    target=state["radius"]+state["wall_padding"]+state["clearance"], kind="wall", endpoint=k+1))
            velocity_weights = np.zeros(h)
            for t in range(k+1):
                velocity_weights[t] = state["dt"]/robots[i].mass*(1-robots[i].drag)**(k-t)
            velocity = robots[i].velocity*(1-robots[i].drag)**(k+1)
            for axis in range(2):
                for sign in (-1, 1):
                    normal = np.zeros(2)
                    normal[axis] = sign
                    rows.append(dict(terms=[(i, velocity_weights[:, None]*normal)], base=normal@velocity,
                        target=-state["max_speeds"][i]/np.sqrt(2), kind="speed", endpoint=k+1))
    return robots, rows


def load_robots(state):
    robots = []
    for item in state["robots"]:
        value = dict(item)
        for key in ("position", "velocity", "history", "previous_force"):
            value[key] = np.asarray(value[key], dtype=float)
        robots.append(Robot(**value))
    return robots


class RiskRow:
    def __init__(self, raw, robots, radii, reference, delta, mode):
        self.raw = raw
        self.laws = [(i, ForceLaw(robots[i], radii[:, i], weights, mode=mode)) for i, weights in raw["terms"]]
        self.deterministic = all(law.deterministic for _, law in self.laws)
        self.log_delta = 0. if self.deterministic else np.log(delta)
        if self.deterministic:
            self.theta = 1.
        else:
            def loss(log_theta):
                theta = np.exp(log_theta)
                value = sum(law.evaluate(reference[:, i], theta)[0] for i, law in self.laws)
                return float((value-self.log_delta)/theta)
            optimized = minimize_scalar(loss, bounds=(-2., 14.), method="bounded", options={"xatol": .02})
            self.theta = float(np.exp(optimized.x))

    def evaluate(self, command):
        value = self.raw["base"]-self.raw["target"]+self.log_delta/self.theta
        gradient = np.zeros_like(command)
        for i, law in self.laws:
            bound, derivative = law.evaluate(command[:, i], self.theta)
            value -= bound/self.theta
            gradient[:, i] -= derivative.reshape(len(command), 2)/self.theta
        return float(value), gradient


def project_risk(state, calibration, *, mode="mixture", max_iterations=70, seconds_limit=120):
    started = time.perf_counter()
    reference, radii = np.asarray(state["reference"]), np.asarray(state["radii"])
    robots, raw = templates(state)
    remainder = .01-calibration["noise_union_bound"]-calibration["hold_union_bound"]
    delta = remainder/(600*len(raw))
    assert 0 < delta < 1
    bounds = np.broadcast_to(np.array([min(1., (1-r.noise)/max(r.gains)) for r in robots])[None, :, None]-radii,
        reference.shape).reshape(-1)
    if (bounds < 0).any():
        return dict(accepted=False, status="negative_input_bound")
    candidate = np.clip(reference.reshape(-1), -bounds, bounds).reshape(reference.shape)
    rows = [RiskRow(row, robots, radii, candidate, delta, mode) for row in raw]
    cuts, rhs = [], []
    for iteration in range(max_iterations+1):
        evaluated = [row.evaluate(candidate) for row in rows]
        minimum = min(x[0] for x in evaluated)
        if minimum >= -2e-7:
            return dict(accepted=True, status="verified_model_finite_tube", plan=candidate.tolist(),
                minimum_margin=minimum, squared_command_change=float(np.sum((candidate-reference)**2)),
                cuts=len(cuts), iterations=iteration, seconds=time.perf_counter()-started,
                row_tail_allocation=delta, row_count=len(rows),
                theta=[row.theta for row in rows])
        if iteration == max_iterations or time.perf_counter()-started > seconds_limit:
            return dict(accepted=False, status="iteration_or_time_limit", minimum_margin=minimum,
                iterations=iteration, seconds=time.perf_counter()-started)
        for value, gradient in evaluated:
            if value < -2e-7:
                cuts.append(gradient.reshape(-1))
                rhs.append(float(gradient.reshape(-1)@candidate.reshape(-1)-value))
        matrix = sparse.vstack((sparse.csc_matrix(np.asarray(cuts)), sparse.eye(reference.size)), format="csc")
        low, high = np.r_[rhs, -bounds], np.r_[np.full(len(rhs), np.inf), bounds]
        solver = osqp.OSQP()
        solver.setup(P=sparse.eye(reference.size, format="csc"), q=-reference.reshape(-1), A=matrix,
            l=low, u=high, verbose=False, polishing=True, eps_abs=1e-8, eps_rel=1e-8, max_iter=30000)
        solved = solver.solve(raise_error=False)
        if solved.info.status_val != 1 or solved.x is None:
            return dict(accepted=False, status=solved.info.status, cuts=len(cuts), iterations=iteration+1,
                seconds=time.perf_counter()-started)
        if not np.isfinite(solved.x).all() or max(np.max(low-matrix@solved.x), np.max(matrix@solved.x-high)) > 2e-7:
            return dict(accepted=False, status="linear_subproblem_numerical_failure")
        candidate = solved.x.reshape(reference.shape)
