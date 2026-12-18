"""Dynamic passage with invariant mission formation commands."""

from __future__ import annotations

import torch

from .dynamic_corridor import DynamicCorridorScenario


class TaskPreservingDynamicScenario(DynamicCorridorScenario):
    """Temporarily adapt the maneuver reference without changing task semantics."""

    TASK_PRESERVING_SEQUENCES = (
        (DynamicCorridorScenario.TEMPLATE_WEDGE,) * 3,
        (DynamicCorridorScenario.TEMPLATE_ABREAST,) * 3,
    )

    def __init__(self, reference_mode: str = "continuous"):
        if reference_mode not in {"continuous", "hard", "nominal"}:
            raise ValueError("invalid reference mode")
        self.reference_mode = reference_mode
        super().__init__("cc_mdfp")

    def _sample_task_commands(self, batch: int):
        table = torch.tensor(
            self.TASK_PRESERVING_SEQUENCES, device=self.world.device
        )
        selected = table[
            torch.randint(0, len(table), (batch,), device=self.world.device)
        ]
        return torch.nn.functional.one_hot(
            selected, num_classes=self.N_TEMPLATES
        ).float()

    def _cc_mdfp_formation_state(
        self, team_center, task_command, corridor_center=None,
        corridor_direction=None, corridor_width=None,
    ):
        if self.reference_mode == "continuous":
            return super()._cc_mdfp_formation_state(
                team_center,
                task_command,
                corridor_center=corridor_center,
                corridor_direction=corridor_direction,
                corridor_width=corridor_width,
            )
        scale = torch.ones(team_center.shape[0], device=team_center.device)
        if self.reference_mode == "nominal":
            alpha = torch.zeros_like(scale)
            slots = self._weighted_local_slots(task_command, scale)
            return task_command, scale, alpha, slots

        center = self.corridor_center if corridor_center is None else corridor_center
        direction = (
            self.corridor_direction
            if corridor_direction is None
            else corridor_direction
        )
        width = (
            self.conservative_corridor_width
            if corridor_width is None
            else corridor_width
        )
        required_width = self._required_formation_width(
            team_center, task_command, center, direction, width
        )
        nominal_width = self._formation_footprint(task_command, scale)
        near_passage = self._geometry_column_weight(
            team_center, center, direction
        ) >= 0.5
        alpha = (near_passage & (required_width < nominal_width)).to(scale.dtype)
        column = torch.zeros_like(task_command)
        column[:, self.TEMPLATE_COLUMN] = 1.0
        weights = torch.where(alpha[:, None].bool(), column, task_command)
        slots = self._weighted_local_slots(weights, scale)
        return weights, scale, alpha, slots
