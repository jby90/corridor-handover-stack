"""Polynomial renewal log-MGF and adjoint for Gaussian refresh/hold forces."""

from pathlib import Path
import sys
import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"risk_memory_v1"))
from risk_projection import pattern_arrays, log_probabilities


class RenewalLaw:
    def __init__(self, robot, radii, weights, sigma=.04):
        if robot.initial_error != 0:
            raise ValueError("This law assumes exact previous delivered-force telemetry")
        self.robot, self.radii, self.weights, self.sigma = robot, np.asarray(radii), np.asarray(weights), sigma
        self.h = len(weights)
        self.prefix = np.concatenate((np.zeros((1,2)), np.cumsum(weights,axis=0)))
        self.q = self.prefix[None,1:]-self.prefix[:-1,None]
        self.lengths = np.arange(1,self.h+1)[None]-np.arange(self.h)[:,None]
        self.deterministic = False

    def _mode(self, command, theta, gain, delay, probability, gradient):
        h = self.h
        means, radii = np.zeros((h,2)), np.zeros((h,2))
        for t in range(h):
            source = t-delay
            if source >= 0:
                means[t], radii[t] = gain*command[source], gain*self.radii[source]
            elif len(self.robot.history)+source >= 0:
                means[t] = gain*self.robot.history[len(self.robot.history)+source]
        if probability == 0:
            value = float(np.sum(-theta*np.sum(means*self.weights-np.abs(self.weights)*radii,axis=1)
                +.5*theta**2*self.sigma**2*np.sum(self.weights**2,axis=1)))
            derivative = np.zeros_like(command)
            if delay < h:
                derivative[:h-delay] = -theta*gain*self.weights[delay:]
            return value, derivative
        log_hold, log_refresh = np.log(probability), np.log1p(-probability)
        segments = (-theta*np.einsum("ijc,ic->ij",self.q,means)
            +theta*np.einsum("ijc,ic->ij",np.abs(self.q),radii)
            +.5*theta**2*self.sigma**2*np.sum(self.q**2,axis=2)
            +(self.lengths-1)*log_hold)
        dp, choices = np.zeros(h), []
        for start in range(h-1,-1,-1):
            suffix = np.r_[log_refresh+dp[start+1:],0.]
            dp[start] = logsumexp(segments[start,start:]+suffix)
        prefix_terms = np.r_[np.arange(h)*log_hold+log_refresh
            -theta*(self.prefix[:h]@self.robot.previous_force)+dp,
            h*log_hold-theta*(self.prefix[h]@self.robot.previous_force)]
        value = float(logsumexp(prefix_terms))
        derivative = np.zeros_like(command)
        if gradient:
            adjoint = np.exp(prefix_terms[:-1]-value)
            for start in range(h):
                suffix = np.r_[log_refresh+dp[start+1:],0.]
                mass = adjoint[start]*np.exp(segments[start,start:]+suffix-dp[start])
                source = start-delay
                if source >= 0:
                    derivative[source] -= theta*gain*(mass@self.q[start,start:])
                adjoint[start+1:] += mass[:-1]
        return value, derivative

    def evaluate(self, command, theta, gradient=True):
        best = None
        for gain in sorted({min(self.robot.gains),max(self.robot.gains)}):
            for delay in self.robot.delays:
                for probability in (0.,.15):
                    value = self._mode(command,theta,gain,delay,probability,gradient)
                    if best is None or value[0] > best[0]:
                        best = value
        return best

    def enumerated(self, command, theta, gain, delay, probability):
        # Reference uses unbounded Gaussian refreshes for queued commands too.
        robot = self.robot
        h = self.h
        from risk_projection import paths
        _, sources = paths(h)
        means, variance = np.zeros(len(sources)), np.zeros(len(sources))
        for refresh in range(-1,h):
            q = (sources == refresh).astype(float)@self.weights
            if refresh < 0:
                means += q@robot.previous_force
            else:
                source = refresh-delay
                u = command[source] if source >= 0 else (robot.history[len(robot.history)+source]
                    if len(robot.history)+source >= 0 else np.zeros(2))
                width = self.radii[source] if source >= 0 else np.zeros(2)
                means += gain*(q*u-np.abs(q)*width).sum(axis=1)
                variance += self.sigma**2*np.sum(q*q,axis=1)
        return float(logsumexp(log_probabilities(h,probability)-theta*means+.5*theta**2*variance))
