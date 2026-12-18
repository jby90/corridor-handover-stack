from research.capture_full_mission_reference_v1.controller import Proposal as FrozenProposal, CREATED
from research.handoff_preview_reference_v1.bridge import Bridge


class Proposal(FrozenProposal):
    def __init__(self, scenario, delegate, enabled, world):
        super().__init__(scenario, delegate, enabled, world)
        self.bridge = Bridge(self.E)

    def public_task(self):
        task = super().public_task()
        task['next_target'] = self.scenario.waypoint_positions[:, 2].detach().cpu().numpy().copy()
        return task
