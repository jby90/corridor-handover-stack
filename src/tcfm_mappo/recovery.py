"""Simple frozen recovery controls for fair baseline diagnostics, not a novelty claim."""

from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class RecoveryConfig:
    mode: str = "original"
    fixed_start: int = 300
    window: int = 50
    minimum_progress: float = 0.02
    position_gain: float = 1.0
    slot_gain: float = 0.5
    damping: float = 1.0

    def __post_init__(self):
        if self.mode not in ("original", "fixed300", "pure_pd", "stagnation50"):
            raise ValueError("Invalid recovery mode")
        if self.window < 1 or self.fixed_start < 0:
            raise ValueError("Invalid recovery times")
        if min(self.minimum_progress, self.position_gain, self.slot_gain, self.damping) < 0:
            raise ValueError("Recovery gains must be nonnegative")


class RecoveryControl:
    def __init__(self, config, batch, device):
        self.config = config
        self.active = torch.zeros(batch, dtype=torch.bool, device=device)
        self.previous_stage = torch.full((batch,), -1, dtype=torch.long, device=device)
        self.stage_age = torch.zeros(batch, dtype=torch.long, device=device)
        self.history = torch.zeros(config.window, batch, device=device)
        self.cursor = 0

    def decide(self, mission_step, stage, distance):
        reset = mission_step == 0
        changed = reset | (stage != self.previous_stage)
        self.active[reset] = False
        self.stage_age = torch.where(changed, 0, self.stage_age + 1)
        progress = self.history[self.cursor] - distance
        if self.config.mode == "pure_pd":
            trigger = torch.ones_like(self.active)
        elif self.config.mode == "fixed300":
            trigger = mission_step >= self.config.fixed_start
        elif self.config.mode == "stagnation50":
            trigger = (self.stage_age >= self.config.window) & (progress < self.config.minimum_progress)
        else:
            trigger = torch.zeros_like(self.active)
        newly_active = trigger & ~self.active
        self.active |= trigger
        self.history[self.cursor] = distance
        self.cursor = (self.cursor + 1) % self.config.window
        self.previous_stage = stage.clone()
        return self.active.clone(), newly_active

    def forces(self, positions, velocities, assigned_slots, target):
        center = positions.mean(dim=1, keepdim=True)
        relative_error = assigned_slots - (positions - center)
        return (self.config.position_gain * (target[:, None] - center)
                + self.config.slot_gain * relative_error
                - self.config.damping * velocities).clamp(-1.0, 1.0)


def attach_recovery(scenario, config):
    """Attach before stepping; do not modify observations, rewards or the safety layer."""
    control = RecoveryControl(config, scenario.world.batch_dim, scenario.world.device)
    batch = scenario.world.batch_dim
    first_done = torch.zeros(batch, dtype=torch.bool, device=scenario.world.device)
    trigger_step = torch.full((batch,), -1, dtype=torch.long, device=scenario.world.device)
    active_steps = torch.zeros(batch, dtype=torch.long, device=scenario.world.device)
    old_pre_step = scenario.pre_step
    old_reward = scenario._compute_team_reward

    def pre_step():
        positions = torch.stack([a.state.pos for a in scenario.world.agents], dim=1)
        target = scenario.waypoint_positions[torch.arange(batch, device=positions.device), scenario.stage]
        distance = torch.linalg.vector_norm(target - positions.mean(dim=1), dim=-1)
        active, newly_active = control.decide(scenario.step_count, scenario.stage, distance)
        trigger_step[newly_active & ~first_done] = scenario.step_count[newly_active & ~first_done]
        active_steps.add_((active & ~first_done).long())
        if active.any():
            velocities = torch.stack([a.state.vel for a in scenario.world.agents], dim=1)
            candidate = control.forces(positions, velocities, scenario.current_assigned_slots, target)
            for index, agent in enumerate(scenario.world.agents):
                agent.state.force = torch.where(active[:, None], candidate[:, index], agent.state.force)
        old_pre_step()

    def reward():
        old_reward()
        first_done.logical_or_(scenario.episode_completed)

    scenario.pre_step = pre_step
    scenario._compute_team_reward = reward
    return {"config": asdict(config), "trigger_step": trigger_step, "active_steps": active_steps}
