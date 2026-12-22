import numpy as np
from research.shared_public_model_reference_v1.controller import Controller as Original
from research.shared_public_model_reference_v1.signals import PublicSignal, SharedDelegate
from research.mppi_execution_reference_v1.adapter import MppiProposal
from research.mppi_transfer_reference_v1.common import selected_config
from research.capture_full_mission_reference_v1.bridge import Bridge

CREATED = []


class Controller(Original):
    def __init__(self, *args, owner=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.owner = owner

    def command(self, context):
        answer, spread = super().command(context)
        if self.owner is None:
            return answer, spread
        return self.owner.bridge.modify(answer, self.signal.latest, frame=self.owner.calls,
                                        **self.owner.public_task()), spread


class Proposal(MppiProposal):
    def __init__(self, scenario, delegate, enabled, world):
        super().__init__(scenario, delegate, False, world)
        assert enabled
        self.enabled = True
        self.signal = PublicSignal(self.E)
        self.delegate = SharedDelegate(delegate, self.signal)
        self.bridge = Bridge(self.E)
        self.controller = Controller(self.E, selected_config(), known_healthy=False, signal=self.signal, owner=self)
        CREATED.append(self)

    def public_task(self):
        sc = self.scenario
        return dict(stage=sc.stage.detach().cpu().numpy().copy(),
            previous_stage=sc.stage_before.detach().cpu().numpy().copy(),
            distance=sc.center_distance.detach().cpu().numpy().copy(),
            command=sc._current_task_command().detach().cpu().numpy().copy(),
            direction=sc.corridor_direction.detach().cpu().numpy().copy())

    def __call__(self, intended):
        result = super().__call__(intended)
        self.bridge.commit(self.records[-1]['final'])
        return result
