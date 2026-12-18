"""Online robot-specific execution-capacity belief from observable telemetry."""

from __future__ import annotations

import torch
from torch import Tensor


def effective_force_from_velocity(
    velocity_before: Tensor,
    velocity_after: Tensor,
    *,
    dt: float,
    drag: float,
    masses: Tensor,
) -> Tensor:
    """Invert VMAS free-space semi-implicit velocity dynamics for one step."""
    if dt <= 0 or not 0 <= drag < 1:
        raise ValueError("dt must be positive and drag must be in [0, 1)")
    if velocity_before.shape != velocity_after.shape or velocity_before.shape[-1] != 2:
        raise ValueError("velocities must have matching [..., 2] shapes")
    mass = masses.to(device=velocity_before.device, dtype=velocity_before.dtype)
    if mass.ndim == 1 and mass.shape[0] == velocity_before.shape[-2]:
        mass = mass.reshape(
            *((1,) * (velocity_before.ndim - 2)), mass.shape[0], 1
        )
    elif mass.shape == velocity_before.shape[:-1]:
        mass = mass.unsqueeze(-1)
    else:
        raise ValueError("masses must have shape [agents] or match velocity batch axes")
    return mass * (velocity_after - (1 - drag) * velocity_before) / dt


class EWRLSCapacityBelief:
    """Fit one isotropic gain and a 2-D bias per robot with EW-RLS."""

    def __init__(
        self,
        batch_size: int,
        n_agents: int,
        *,
        forgetting: float = 0.98,
        prior_covariance: float = 100.0,
        noise_ema: float = 0.95,
        window: int = 30,
        excitation_threshold: float = 0.02,
        uncertainty_scale: float = 1.0,
        minimum_capacity: float = 0.2,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if min(batch_size, n_agents, window) < 1:
            raise ValueError("batch_size, n_agents, and window must be positive")
        if not 0 < forgetting <= 1 or not 0 <= noise_ema < 1:
            raise ValueError("invalid forgetting or noise EMA")
        if prior_covariance <= 0 or excitation_threshold < 0:
            raise ValueError("invalid covariance or excitation threshold")
        if uncertainty_scale < 0 or not 0 < minimum_capacity <= 1:
            raise ValueError("invalid conservative capacity parameters")
        self.batch_size = batch_size
        self.n_agents = n_agents
        self.forgetting = forgetting
        self.noise_ema = noise_ema
        self.window = window
        self.excitation_threshold = excitation_threshold
        self.uncertainty_scale = uncertainty_scale
        self.minimum_capacity = minimum_capacity
        self.theta = torch.zeros(batch_size, n_agents, 3, device=device, dtype=dtype)
        self.theta[..., 0] = 1.0
        eye = torch.eye(3, device=device, dtype=dtype)
        self.covariance = eye.expand(batch_size, n_agents, 3, 3).clone() * prior_covariance
        self.noise_variance = torch.full(
            (batch_size, n_agents), 0.01, device=device, dtype=dtype
        )
        self.gram = torch.zeros_like(self.covariance)
        self.design_history = torch.zeros(
            window, batch_size, n_agents, 2, 3, device=device, dtype=dtype
        )
        self.valid_history = torch.zeros(
            window, batch_size, n_agents, dtype=torch.bool, device=device
        )
        self.cursor = 0
        self.samples = torch.zeros(
            batch_size, n_agents, dtype=torch.long, device=device
        )

    def update(self, command: Tensor, response: Tensor, valid: Tensor | None = None) -> None:
        expected = (self.batch_size, self.n_agents, 2)
        if command.shape != expected or response.shape != expected:
            raise ValueError(f"command and response must have shape {expected}")
        if valid is None:
            valid = torch.ones(
                self.batch_size, self.n_agents, dtype=torch.bool, device=command.device
            )
        if valid.shape != (self.batch_size, self.n_agents):
            raise ValueError("valid must have shape [batch, agents]")
        finite = torch.isfinite(command).all(-1) & torch.isfinite(response).all(-1)
        valid = valid & finite

        designs = torch.zeros(
            self.batch_size,
            self.n_agents,
            2,
            3,
            device=command.device,
            dtype=command.dtype,
        )
        designs[..., 0, 0] = command[..., 0]
        designs[..., 0, 1] = 1
        designs[..., 1, 0] = command[..., 1]
        designs[..., 1, 2] = 1
        innovations = []
        for axis in range(2):
            x = designs[..., axis, :]
            px = torch.einsum("bnij,bnj->bni", self.covariance, x)
            denominator = self.forgetting + (x * px).sum(-1)
            gain = px / denominator[..., None].clamp_min(1e-9)
            prediction = (x * self.theta).sum(-1)
            innovation = response[..., axis] - prediction
            innovations.append(innovation)
            proposed_theta = self.theta + gain * innovation[..., None]
            proposed_covariance = (
                self.covariance
                - torch.einsum("bni,bnj->bnij", gain, px)
            ) / self.forgetting
            self.theta = torch.where(valid[..., None], proposed_theta, self.theta)
            self.covariance = torch.where(
                valid[..., None, None], proposed_covariance, self.covariance
            )
        squared_error = torch.stack(innovations, -1).square().mean(-1)
        updated_noise = (
            self.noise_ema * self.noise_variance
            + (1 - self.noise_ema) * squared_error
        )
        self.noise_variance = torch.where(valid, updated_noise, self.noise_variance)

        old_valid = self.valid_history[self.cursor]
        old_design = self.design_history[self.cursor]
        old_outer = torch.einsum("bnai,bnaj->bnij", old_design, old_design)
        new_outer = torch.einsum("bnai,bnaj->bnij", designs, designs)
        self.gram -= old_outer * old_valid[..., None, None]
        self.gram += new_outer * valid[..., None, None]
        self.design_history[self.cursor] = designs
        self.valid_history[self.cursor] = valid
        self.cursor = (self.cursor + 1) % self.window
        self.samples += valid.long()
        self.covariance = 0.5 * (
            self.covariance + self.covariance.transpose(-1, -2)
        )

    @property
    def mean_gain(self) -> Tensor:
        return self.theta[..., 0].clamp(0, 1.5)

    @property
    def gain_std(self) -> Tensor:
        return torch.sqrt(
            (self.covariance[..., 0, 0].clamp_min(0) * self.noise_variance).clamp_min(0)
        )

    @property
    def excitation(self) -> Tensor:
        return torch.linalg.eigvalsh(self.gram).amin(-1)

    @property
    def identified(self) -> Tensor:
        return (self.samples >= self.window) & (
            self.excitation >= self.excitation_threshold
        )

    @property
    def conservative_capacity(self) -> Tensor:
        value = self.mean_gain - self.uncertainty_scale * self.gain_std
        return value.clamp(self.minimum_capacity, 1.0)

    def snapshot(self) -> dict[str, Tensor]:
        return {
            "mean_gain": self.mean_gain.clone(),
            "gain_std": self.gain_std.clone(),
            "capacity": self.conservative_capacity.clone(),
            "excitation": self.excitation.clone(),
            "identified": self.identified.clone(),
            "bias": self.theta[..., 1:].clone(),
            "samples": self.samples.clone(),
        }
