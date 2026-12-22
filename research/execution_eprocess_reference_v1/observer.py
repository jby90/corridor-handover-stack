"""Standard exponential-supermartingale inversion for continuous gain bins."""
from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass(frozen=True)
class Config:
    gain_min: float = .2
    gain_max: float = 1.
    bins: int = 32
    sigma_upper: float = .04
    hold_upper: float = .15
    parameter_delta: float = .005
    etas: tuple = (-32., -16., -8., -4., -2., -1., -.5, .5, 1., 2., 4., 8., 16., 32.)


def log_fresh_moment(lam, z_lower, z_upper, sigma_upper):
    """Uniform upper bound on E exp(lam*clip(z+noise,-1,1)).

    For positive lam, clipping can increase the exponential only below-1;
    negative lam is symmetric. Bound that contribution by exp(-abs(lam))
    times a sub-Gaussian tail. The other contribution uses its usual MGF.
    """
    extreme = torch.where(lam >= 0, z_upper, z_lower)
    main = lam * extreme + .5 * (lam * sigma_upper) ** 2
    if sigma_upper == 0:
        return main
    distance = torch.where(lam >= 0, 1 + z_lower, 1 - z_upper)
    tail = -lam.abs() - .5 * (distance / sigma_upper) ** 2
    bound = torch.logaddexp(main, tail)
    return torch.where(lam == 0, torch.zeros_like(bound), bound)


def log_hold_mixture_bound(lam, z_lower, z_upper, previous_lower, previous_upper, *, sigma_upper, hold_upper):
    fresh = log_fresh_moment(lam, z_lower, z_upper, sigma_upper)
    if hold_upper == 0:
        return fresh
    hold = lam * torch.where(lam >= 0, previous_upper, previous_lower)
    if hold_upper == 1:
        return torch.maximum(fresh, hold)
    mixture = torch.logaddexp(math.log(hold_upper) + hold, math.log1p(-hold_upper) + fresh)
    return torch.maximum(fresh, mixture)


class AnytimeExecutionBins:
    def __init__(self, episodes, robots, config=Config(), device="cpu"):
        if min(episodes, robots, config.bins) < 1 or not 0 < config.gain_min < config.gain_max <= 1:
            raise ValueError("Invalid dimensions or gain prior")
        if not 0 <= config.hold_upper <= 1 or config.sigma_upper < 0 or not 0 < config.parameter_delta < 1:
            raise ValueError("Invalid statistical contract")
        if not config.etas or not np.isfinite(config.etas).all():
            raise ValueError("Invalid mixture coefficients")
        self.config, self.device, self.robots = config, device, robots
        self.dtype = torch.float64
        grid = torch.linspace(config.gain_min, config.gain_max, config.bins + 1, dtype=self.dtype, device=device)
        self.gain_lower, self.gain_upper = grid[:-1], grid[1:]
        self.etas = torch.tensor(config.etas, dtype=self.dtype, device=device).reshape(1, 1, 1, 1, -1, 1)
        self.log_wealth = torch.zeros((episodes, robots, 4, config.bins, len(config.etas), 2), dtype=self.dtype, device=device)
        self.valid = torch.ones((episodes, robots, 4, config.bins), dtype=torch.bool, device=device)
        self.max_log_mixture = torch.zeros_like(self.valid, dtype=self.dtype)
        self.previous_lower = torch.zeros((episodes, robots, 2), dtype=self.dtype, device=device)
        self.previous_upper = self.previous_lower.clone()
        self.history = []
        self.log_threshold = math.log(robots / config.parameter_delta)

    @torch.no_grad()
    def update(self, command, force_lower, force_upper, predictable_free):
        values = [torch.as_tensor(x, dtype=self.dtype, device=self.device) for x in (command, force_lower, force_upper)]
        command, lo, hi = values
        gate = torch.as_tensor(predictable_free, dtype=torch.bool, device=self.device)
        if any(x.shape != self.previous_lower.shape for x in values) or gate.shape != command.shape[:-1]:
            raise ValueError("Invalid observation dimensions")
        if not all(torch.isfinite(x).all() for x in values) or torch.any(lo > hi) or command.abs().max() > 1 or lo.min() < -1 or hi.max() > 1:
            raise ValueError("Invalid command or force interval")
        history = self.history + [command]
        x = torch.stack([history[-1 - d] if len(history) > d else torch.zeros_like(command) for d in range(4)], dim=2)
        x = x[:, :, :, None, None, :]
        first = x * self.gain_lower.reshape(1, 1, 1, -1, 1, 1)
        second = x * self.gain_upper.reshape(1, 1, 1, -1, 1, 1)
        zlo, zhi = torch.minimum(first, second), torch.maximum(first, second)
        lam = self.etas * x
        previous_lo = self.previous_lower[:, :, None, None, None, :]
        previous_hi = self.previous_upper[:, :, None, None, None, :]
        denominator = log_hold_mixture_bound(lam, zlo, zhi, previous_lo, previous_hi,
            sigma_upper=self.config.sigma_upper, hold_upper=self.config.hold_upper)
        observed = torch.where(lam >= 0, lo[:, :, None, None, None, :], hi[:, :, None, None, None, :])
        increment = lam * observed - denominator
        self.log_wealth += torch.where(gate[:, :, None, None, None, None], increment, 0.)
        mixture = torch.logsumexp(self.log_wealth.flatten(-2), -1) - math.log(len(self.config.etas) * 2)
        self.max_log_mixture = torch.maximum(self.max_log_mixture, mixture)
        self.valid &= self.max_log_mixture <= self.log_threshold
        self.previous_lower, self.previous_upper = lo.clone(), hi.clone()
        self.history.append(command.clone())
        return dict(valid=self.valid.cpu().numpy().copy(), log_mixture=mixture.cpu().numpy(), available_frame=len(self.history))

    def gain_edges(self):
        return self.gain_lower.cpu().numpy(), self.gain_upper.cpu().numpy()
