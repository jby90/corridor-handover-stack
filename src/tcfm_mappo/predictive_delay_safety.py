"""Belief-conditioned delay tubes for actuator-space CBF filtering."""

from __future__ import annotations

import torch
from torch import Tensor
from vmas.simulator.utils import LINE_MIN_DIST

from .delay_lead_ablation import DelayLeadAblationScenario


def delay_tube_radius(
    gains: Tensor,
    delays: Tensor,
    identified: Tensor,
    *,
    dt: float,
    max_force: float = 1.0,
    disturbance_bound: float = 0.04,
    tube_scale: float = 0.25,
) -> Tensor:
    """Bound delayed-command position mismatch over the identified horizon.

    The delayed command may differ from the current command by twice the
    actuator force bound. Integrating that acceleration mismatch for ``d``
    control intervals yields ``gain * max_force * (d * dt)^2``. A bounded
    additive disturbance contributes the usual half-acceleration term.
    ``tube_scale`` is a development-set calibration factor and must be locked
    before prospective evaluation.
    """
    if gains.shape != delays.shape or identified.shape != gains.shape:
        raise ValueError("gain, delay, and identification shapes must match")
    parameters = torch.tensor(
        [dt, max_force, disturbance_bound, tube_scale],
        device=gains.device,
        dtype=gains.dtype,
    )
    if not torch.isfinite(parameters).all() or dt <= 0 or min(
        max_force, disturbance_bound, tube_scale
    ) < 0:
        raise ValueError("delay-tube parameters must be finite and non-negative")
    if not torch.isfinite(gains).all() or (gains <= 0).any() or (delays < 0).any():
        raise ValueError("gains must be positive and delays non-negative")
    horizon = delays.to(gains.dtype) * dt
    command_mismatch = gains * max_force * horizon.square()
    disturbance = 0.5 * disturbance_bound * horizon.square()
    radius = tube_scale * (command_mismatch + disturbance)
    return torch.where(identified & (delays > 0), radius, torch.zeros_like(radius))


def feasible_tube_extra(
    radius: Tensor,
    corridor_width: Tensor,
    *,
    agent_radius: float,
    max_extra: float,
    numerical_guard: float = 2e-5,
) -> Tensor:
    """Reduce per-agent tubes to a feasible per-environment wall inset."""
    if radius.ndim != 2 or corridor_width.shape != radius.shape[:1]:
        raise ValueError("radius must be [batch, agents] and width [batch]")
    if min(agent_radius, max_extra, numerical_guard) < 0:
        raise ValueError("geometric parameters must be non-negative")
    contact_radius = agent_radius + LINE_MIN_DIST + numerical_guard
    geometric_limit = torch.relu(corridor_width / 2 - contact_radius)
    requested = radius.amax(dim=1).clamp(max=max_extra)
    return torch.minimum(requested, geometric_limit)


class DelayTubeSafetyScenario(DelayLeadAblationScenario):
    """Run the shared CBF on a causal, belief-contracted virtual corridor."""

    def __init__(
        self,
        *args,
        delay_tube_scale: float = 0.25,
        delay_tube_max_extra: float = 0.02,
        delay_tube_disturbance_bound: float = 0.04,
        **kwargs,
    ):
        self.delay_tube_scale = delay_tube_scale
        self.delay_tube_max_extra = delay_tube_max_extra
        self.delay_tube_disturbance_bound = delay_tube_disturbance_bound
        super().__init__(*args, **kwargs)

    def make_world(self, batch_dim, device, **kwargs):
        world = super().make_world(batch_dim, device, **kwargs)
        self.delay_tube_agent_radius = torch.zeros(
            batch_dim, self.n_agents, device=device
        )
        self.delay_tube_extra = torch.zeros(batch_dim, device=device)
        self.delay_tube_effective_width = torch.zeros(batch_dim, device=device)
        self.delay_tube_trace: list[dict[str, Tensor]] = []
        self._delay_tube_actual_width: Tensor | None = None
        return world

    def reset_world_at(self, env_index=None):
        super().reset_world_at(env_index)
        if env_index is None and hasattr(self, "delay_tube_trace"):
            self.delay_tube_trace = []
            self._delay_tube_actual_width = None

    def _apply_dynamic_width(self, width: Tensor) -> None:
        super()._apply_dynamic_width(width)
        gains, delays = self._compensation_parameters()
        radius = delay_tube_radius(
            gains,
            delays,
            self.capacity_identified,
            dt=float(self.world.dt),
            disturbance_bound=self.delay_tube_disturbance_bound,
            tube_scale=self.delay_tube_scale,
        )
        extra = feasible_tube_extra(
            radius,
            width,
            agent_radius=self.agent_radius,
            max_extra=self.delay_tube_max_extra,
        )
        effective_width = width - 2.0 * extra
        self.delay_tube_agent_radius = radius
        self.delay_tube_extra = extra
        self.delay_tube_effective_width = effective_width
        self._delay_tube_actual_width = width.clone()
        # The landmarks remain at the actual width. Only the CBF receives the
        # contracted width, preserving the physical task and acceptance gate.
        self.corridor_width_batch = effective_width
        self.delay_tube_trace.append({
            "agent_radius": radius.detach().clone(),
            "extra": extra.detach().clone(),
            "actual_width": width.detach().clone(),
            "effective_width": effective_width.detach().clone(),
            "identified": self.capacity_identified.detach().clone(),
            "assumed_gain": gains.detach().clone(),
            "assumed_delay": delays.detach().clone(),
        })

    def pre_step(self):
        try:
            super().pre_step()
        finally:
            if self._delay_tube_actual_width is not None:
                self.corridor_width_batch = self._delay_tube_actual_width


def delay_tube_trace(scenario: DelayTubeSafetyScenario) -> dict[str, Tensor]:
    if not scenario.delay_tube_trace:
        raise RuntimeError("delay-tube scenario has not stepped")
    return {
        key: torch.stack([row[key] for row in scenario.delay_tube_trace], dim=1)
        for key in scenario.delay_tube_trace[0]
    }
