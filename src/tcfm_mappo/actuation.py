"""Deterministic actuator-channel perturbations for matched evaluations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ActuationCondition:
    """A preregistered command delay, gain error, and force disturbance."""

    name: str
    delay_steps: int
    gain: float
    noise_std: float

    def __post_init__(self) -> None:
        if self.delay_steps < 0:
            raise ValueError("delay_steps must be non-negative")
        if self.gain <= 0:
            raise ValueError("gain must be positive")
        if self.noise_std < 0:
            raise ValueError("noise_std must be non-negative")


CONDITIONS = {
    "nominal": ActuationCondition("nominal", delay_steps=0, gain=1.0, noise_std=0.0),
    "mild": ActuationCondition("mild", delay_steps=1, gain=0.9, noise_std=0.03),
    "severe": ActuationCondition("severe", delay_steps=2, gain=0.8, noise_std=0.06),
}


class ActuationChannel:
    """Apply a reproducible disturbance sequence to the physical action channels."""

    def __init__(
        self,
        condition: ActuationCondition,
        horizon: int,
        batch_size: int,
        n_agents: int,
        *,
        seed: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if min(horizon, batch_size, n_agents) < 1:
            raise ValueError("horizon, batch_size, and n_agents must be positive")
        self.condition = condition
        self.horizon = horizon
        self.step = 0
        self.history: list[Tensor] = []
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        noise = torch.randn(
            horizon, batch_size, n_agents, 2,
            generator=generator,
            dtype=dtype,
        )
        self.force_noise = (condition.noise_std * noise).to(device)

    def apply(self, action: Tensor) -> Tensor:
        if self.step >= self.horizon:
            raise RuntimeError("actuation channel exceeded its declared horizon")
        if action.ndim != 3 or action.shape[-1] < 2:
            raise ValueError("action must have shape [batch, agents, action_dim>=2]")
        self.history.append(action.detach().clone())
        delayed_index = len(self.history) - 1 - self.condition.delay_steps
        if delayed_index < 0:
            delayed_force = torch.zeros_like(action[..., :2])
        else:
            delayed_force = self.history[delayed_index][..., :2]
        delivered = action.clone()
        delivered[..., :2] = (
            self.condition.gain * delayed_force + self.force_noise[self.step]
        ).clamp(-1.0, 1.0)
        self.step += 1
        if len(self.history) > self.condition.delay_steps + 1:
            self.history.pop(0)
        return delivered
