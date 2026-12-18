from research.mppi_transfer_reference_v1.adapter import CalibratedProposal as Original
from research.gradient_mpc_reference_v1.controller import Controller
from research.gradient_mpc_reference_v1.common import selected_config

PRIOR=0.


class RefinedProposal(Original):
    def __init__(self,scenario,delegate,enabled,world):
        super().__init__(scenario,delegate,False,world)
        self.enabled=bool(enabled)
        if enabled:self.controller=Controller(self.E,selected_config(),known_healthy=False,prior=PRIOR)
