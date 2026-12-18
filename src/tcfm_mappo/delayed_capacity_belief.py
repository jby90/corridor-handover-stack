"""Finite-delay mixture belief for robot-specific execution capacity."""

from __future__ import annotations

import torch
from torch import Tensor

from .capacity_belief import EWRLSCapacityBelief


class DelayMixtureCapacityBelief:
    """Marginalize EW-RLS actuator models over a small discrete delay set."""

    def __init__(
        self,
        batch_size: int,
        n_agents: int,
        *,
        max_delay: int = 3,
        residual_ema: float = 0.95,
        likelihood_temperature: float = 0.01,
        uncertainty_scale: float = 1.0,
        minimum_capacity: float = 0.2,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if max_delay < 0:
            raise ValueError("max_delay must be non-negative")
        if not 0 <= residual_ema < 1 or likelihood_temperature <= 0:
            raise ValueError("invalid residual likelihood parameters")
        self.batch_size = batch_size
        self.n_agents = n_agents
        self.max_delay = max_delay
        self.residual_ema = residual_ema
        self.likelihood_temperature = likelihood_temperature
        self.uncertainty_scale = uncertainty_scale
        self.minimum_capacity = minimum_capacity
        self.models = [
            EWRLSCapacityBelief(
                batch_size,
                n_agents,
                uncertainty_scale=uncertainty_scale,
                minimum_capacity=minimum_capacity,
                device=device,
                dtype=dtype,
            )
            for _ in range(max_delay + 1)
        ]
        self.command_history: list[Tensor] = []
        self.residual_score = torch.ones(
            batch_size,
            n_agents,
            max_delay + 1,
            device=device,
            dtype=dtype,
        )
        self.delay_available = torch.zeros(
            max_delay + 1, dtype=torch.bool, device=device
        )

    def update(self, latest_command: Tensor, response: Tensor, valid: Tensor | None = None) -> None:
        expected = (self.batch_size, self.n_agents, 2)
        if latest_command.shape != expected or response.shape != expected:
            raise ValueError(f"command and response must have shape {expected}")
        if valid is None:
            valid = torch.ones(
                self.batch_size,
                self.n_agents,
                dtype=torch.bool,
                device=latest_command.device,
            )
        self.command_history.append(latest_command.detach().clone())
        if len(self.command_history) > self.max_delay + 1:
            self.command_history.pop(0)

        for delay, model in enumerate(self.models):
            available = len(self.command_history) > delay
            self.delay_available[delay] = available
            if not available:
                continue
            command = self.command_history[-1 - delay]
            prediction = (
                model.mean_gain[..., None] * command + model.theta[..., 1:]
            )
            squared_error = (response - prediction).square().mean(-1)
            proposed = (
                self.residual_ema * self.residual_score[..., delay]
                + (1 - self.residual_ema) * squared_error
            )
            self.residual_score[..., delay] = torch.where(
                valid, proposed, self.residual_score[..., delay]
            )
            model.update(command, response, valid)

    @property
    def delay_probabilities(self) -> Tensor:
        logits = -self.residual_score / self.likelihood_temperature
        logits = torch.where(
            self.delay_available[None, None],
            logits,
            torch.full_like(logits, -torch.inf),
        )
        return torch.softmax(logits, dim=-1)

    @property
    def mean_gain(self) -> Tensor:
        gains = torch.stack([model.mean_gain for model in self.models], dim=-1)
        return (self.delay_probabilities * gains).sum(-1)

    @property
    def gain_std(self) -> Tensor:
        probabilities = self.delay_probabilities
        gains = torch.stack([model.mean_gain for model in self.models], dim=-1)
        within = torch.stack([model.gain_std.square() for model in self.models], dim=-1)
        mean = (probabilities * gains).sum(-1, keepdim=True)
        variance = (probabilities * (within + (gains - mean).square())).sum(-1)
        return torch.sqrt(variance.clamp_min(0))

    @property
    def conservative_capacity(self) -> Tensor:
        return (
            self.mean_gain - self.uncertainty_scale * self.gain_std
        ).clamp(self.minimum_capacity, 1.0)

    @property
    def selected_delay(self) -> Tensor:
        return self.delay_probabilities.argmax(-1)

    @property
    def identified(self) -> Tensor:
        identified = torch.stack([model.identified for model in self.models], dim=-1)
        return torch.gather(
            identified, -1, self.selected_delay[..., None]
        ).squeeze(-1)

    def snapshot(self) -> dict[str, Tensor]:
        return {
            "mean_gain": self.mean_gain.clone(),
            "gain_std": self.gain_std.clone(),
            "capacity": self.conservative_capacity.clone(),
            "delay_probabilities": self.delay_probabilities.clone(),
            "selected_delay": self.selected_delay.clone(),
            "identified": self.identified.clone(),
            "residual_score": self.residual_score.clone(),
        }
