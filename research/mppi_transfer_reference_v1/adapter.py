"""Only optimizer calibration changes; frozen causal proposal flow is reused."""
from research.mppi_execution_reference_v1.adapter import MppiProposal as OriginalProposal
from research.mppi_open_calibration_v1.controller import Controller
from research.mppi_transfer_reference_v1.common import selected_config

CREATED=[]


class CalibratedProposal(OriginalProposal):
    def __init__(self,scenario,delegate,enabled,world):
        super().__init__(scenario,delegate,False,world)
        self.enabled=bool(enabled)
        if enabled:
            self.controller=Controller(self.E,selected_config(),known_healthy=False)
        CREATED.append(self)
