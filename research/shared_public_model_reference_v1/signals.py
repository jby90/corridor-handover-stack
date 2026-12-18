"""Ordinary public-history model substitution; no safety or novelty claim."""
import copy
import numpy as np
import torch
from research.coarsened_likelihood_reference_v1.qualified_observer import Observer
from research.mppi_solver_diagnostic_v1.model import KEYS


def select_parameters(context, output):
    gains, delays = np.array(context['gains'], copy=True), np.array(context['delays'], copy=True)
    hold, sigma = np.array(context['hold_probability'], copy=True), np.array(context['sigma'], copy=True)
    possible = output['lower'] <= output['upper']
    unique = possible.sum(-1) == 1
    forced = ~output['healthy_possible']
    use_fault = forced & unique & ~output['inconsistent'][:, None]
    use_healthy = output['certified_healthy'] & ~output['inconsistent'][:, None]
    which = possible.argmax(-1)
    for ep, robot in np.argwhere(use_fault):
        d = which[ep, robot]
        gains[ep, robot] = (output['lower'][ep, robot, d]+output['upper'][ep, robot, d])/2
        delays[ep, robot] = d
        hold[ep, robot], sigma[ep, robot] = .15, .04
    gains[use_healthy], delays[use_healthy] = 1., 0
    hold[use_healthy], sigma[use_healthy] = 0., 0.
    return gains, delays, hold, sigma, use_fault, use_healthy


class PublicSignal:
    def __init__(self, environments, *, enabled=True):
        self.e, self.enabled, self.calls = environments, enabled, 0
        self.observer = Observer(environments)
        self.previous_velocity = None
        self.sent = []
        self.records = []
        self.latest = None

    def transform(self, context):
        if set(context) != set(KEYS):
            raise ValueError('Only the inherited public predictive context is allowed')
        velocity = np.asarray(context['velocities'])
        queue = np.asarray(context['queue'])
        if velocity.shape != (self.e, 5, 2) or queue.shape != (self.e, 5, 3, 2):
            raise ValueError('Original five-robot public batch/own queue required')
        if not np.isfinite(velocity).all() or not np.isfinite(queue).all() or np.any(np.abs(queue) > 1):
            raise ValueError('Finite public velocities and bounded own issued commands required')
        if self.calls == 0:
            if np.any(velocity != 0) or np.any(queue != 0):
                raise ValueError('The original reset has zero velocity and empty issued queue')
            proxy = np.zeros_like(velocity, dtype=float)
            out = dict(lower=np.zeros((self.e, 5, 4)), upper=np.ones((self.e, 5, 4)),
                healthy_possible=np.ones((self.e, 5), bool), certified_healthy=np.zeros((self.e, 5), bool),
                inconsistent=np.zeros(self.e, bool))
            rejected = np.zeros((self.e, 5), bool)
        else:
            self.sent.append(queue[:, :, -1].copy())
            expected = ([np.zeros_like(velocity)]*max(0, 3-len(self.sent))+self.sent[-3:])
            np.testing.assert_array_equal(queue, np.stack(expected, axis=2))
            proxy = (velocity.astype(float)-.75*self.previous_velocity.astype(float))/.1
            lo, hi = np.clip(proxy-2e-5, -1, 1), np.clip(proxy+2e-5, -1, 1)
            rejected = (np.abs(proxy) > 1+2e-5).any(-1)
            lo[rejected], hi[rejected] = -1., 1.
            out = self.observer.observe(self.calls-1, lo, hi, np.stack(self.sent), np.ones(self.e, bool))
        gains, delays, hold, sigma, use_fault, use_healthy = select_parameters(context, out)
        cache = np.where(rejected[..., None], np.asarray(context['cache']), np.clip(proxy, -1, 1)).astype(velocity.dtype)
        if not self.enabled:
            gains, delays = np.array(context['gains'], copy=True), np.array(context['delays'], copy=True)
            hold, sigma, cache = [np.array(context[k], copy=True) for k in ('hold_probability', 'sigma', 'cache')]
        changed = dict(context, gains=gains, delays=delays, hold_probability=hold, sigma=sigma, cache=cache)
        self.latest = changed
        self.records.append(dict(frame=np.full(self.e, self.calls), public_velocity=velocity.copy(),
            public_queue=queue.copy(), proxy=proxy.copy(), proxy_rejected=rejected.copy(),
            original_gains=np.array(context['gains'], copy=True), original_delays=np.array(context['delays'], copy=True),
            original_cache=np.array(context['cache'], copy=True), gains=gains.copy(), delays=delays.copy(),
            cache=cache.copy(), hold_probability=hold.copy(), sigma=sigma.copy(),
            gain_lower=out['lower'].copy(), gain_upper=out['upper'].copy(),
            substituted_fault=use_fault.copy(), substituted_healthy=use_healthy.copy(),
            inconsistent=out['inconsistent'].copy()))
        self.previous_velocity = velocity.copy()
        self.calls += 1
        return changed


class SharedDelegate:
    def __init__(self, delegate, signal):
        self.delegate, self.signal = delegate, signal

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def __deepcopy__(self, memo):
        # Hypothetical CMR forks retain the original delegate and model.
        return copy.deepcopy(self.delegate, memo)

    def __call__(self, intended):
        if not self.signal.enabled:
            return self.delegate(intended)
        if self.signal.latest is None:
            raise RuntimeError('The root public model must be updated before final projection')
        scenario = self.delegate.scenario
        own = '_compensation_parameters' in scenario.__dict__
        previous = scenario.__dict__.get('_compensation_parameters')
        gains = torch.as_tensor(self.signal.latest['gains'], dtype=torch.float32, device=scenario.world.device)
        delays = torch.as_tensor(self.signal.latest['delays'], dtype=torch.long, device=scenario.world.device)
        scenario._compensation_parameters = lambda: (gains, delays)
        try:
            return self.delegate(intended)
        finally:
            if own:
                scenario._compensation_parameters = previous
            else:
                del scenario.__dict__['_compensation_parameters']
