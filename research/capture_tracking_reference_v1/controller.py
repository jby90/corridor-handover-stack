"""Ordinary nominal delay-augmented tracking; no latent force feedback."""
from functools import lru_cache
import time
import numpy as np
from scipy.linalg import solve_discrete_are
from research.terminal_backup_reference_v1.model import open_maps
from research.causal_capture_planning_reference_v1.planner import validate
from research.nominal_dynamic_capture_reference_v1.model import rollout


def maps(gain, delay):
    if not 0 < gain <= 1 or delay not in (0, 1, 2, 3):
        raise ValueError('Positive point gain and integer delay0..3 required')
    fresh, _, sent, delivered = open_maps(gain)
    a = fresh[:5, :5]-gain*delivered[:5, None]*np.eye(5)[2]
    b = sent[:5].copy()
    if delay:
        a[:, 2+3-delay] += gain*delivered[:5]
    else:
        b[:, 0] += gain*delivered[:5]
    return a, b


@lru_cache(None)
def feedback(gain, delay):
    a, b = maps(gain, delay)
    q, r = np.diag([1., .1, 1e-6, 1e-6, 1e-6]), np.array([[.01]])
    p = solve_discrete_are(a, b, q, r)
    k = np.linalg.solve(r+b.T@p@b, b.T@p@a)[0]
    residual = a.T@p@a-p-a.T@p@b@k[None]+q
    radius = float(np.abs(np.linalg.eigvals(a-b@k[None])).max())
    if np.linalg.norm(residual, ord=np.inf) > 1e-8 or radius >= 1:
        raise FloatingPointError('Unqualified nominal DARE solution')
    return k, dict(residual=float(np.linalg.norm(residual, ord=np.inf)), spectral_radius=radius)


class Tracker:
    def __init__(self, context, commands, *, enabled):
        started = time.perf_counter()
        c = validate(context)
        self.nominal = np.asarray(commands, float).copy()
        if self.nominal.ndim != 3 or self.nominal.shape[1:] != (5, 2) or not np.isfinite(self.nominal).all() or np.abs(self.nominal).max() > 1:
            raise ValueError('Owned finite bounded nominal plan required')
        self.enabled, self.step = bool(enabled), 0
        self.queue = c['queue'].copy()
        history = rollout(c['positions'], c['velocities'], c['queue'], self.nominal, c['gains'], c['delays'])
        queue = [self.queue.copy()]
        for u in self.nominal:
            queue.append(np.concatenate((queue[-1][:, 1:], u[:, None]), axis=1))
        self.reference = np.concatenate((history['positions'][:, :, None], history['velocities'][:, :, None], np.stack(queue)), axis=2)
        entries = [feedback(float(g), int(d)) for g, d in zip(c['gains'], c['delays'])]
        self.k = np.stack([e[0] for e in entries])
        self.dare = [e[1] for e in entries]
        self.records = []
        self.construction_seconds = time.perf_counter()-started

    def command(self, positions, velocities):
        started = time.perf_counter()
        p, v = np.asarray(positions, float), np.asarray(velocities, float)
        if p.shape != (5, 2) or v.shape != p.shape or not np.isfinite(p).all() or not np.isfinite(v).all():
            raise ValueError('Only finite measured p/v allowed')
        if self.step >= len(self.nominal):
            raise RuntimeError('Owned plan exhausted')
        state = np.concatenate((p[:, None], v[:, None], self.queue), axis=1)
        error = state-self.reference[self.step]
        correction = -np.einsum('nk,nka->na', self.k, error)
        requested = self.nominal[self.step]+float(self.enabled)*correction
        issued = np.clip(requested, -1, 1).astype(np.float32)
        self.records.append(dict(step=self.step, position_error_norm=float(np.linalg.norm(error[:, 0])),
            velocity_error_norm=float(np.linalg.norm(error[:, 1])), correction_norm=float(np.linalg.norm(correction)),
            clipped_coordinates=int((np.abs(requested) > 1).sum()),
            issued_change_norm=float(np.linalg.norm(issued-self.nominal[self.step])),
            elapsed_seconds=time.perf_counter()-started))
        self.queue = np.concatenate((self.queue[:, 1:], issued[:, None]), axis=1)
        self.step += 1
        return issued
