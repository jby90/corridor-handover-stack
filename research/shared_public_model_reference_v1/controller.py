from research.gradient_mpc_reference_v1.controller import Controller as Original
from research.mppi_execution_reference_v1.adapter import MppiProposal
from research.mppi_transfer_reference_v1.common import selected_config
from research.shared_public_model_reference_v1.signals import PublicSignal, SharedDelegate
import numpy as np

CREATED = []


class Controller(Original):
    def __init__(self, environments, *args, signal=None, **kwargs):
        super().__init__(environments, *args, **kwargs)
        self.signal = signal if signal is not None else PublicSignal(environments)
        self.model_inputs_verified = 0

    def command(self, context):
        updated = self.signal.transform(context)
        answer = super().command(updated)
        for key in ('gains', 'delays', 'cache', 'hold_probability', 'sigma'):
            actual = self.model.context[key].detach().cpu().numpy()
            np.testing.assert_array_equal(actual, np.asarray(updated[key]).astype(actual.dtype))
        self.model_inputs_verified += 1
        return answer


class Proposal(MppiProposal):
    def __init__(self, scenario, delegate, enabled, world):
        super().__init__(scenario, delegate, False, world)
        assert enabled
        self.enabled = True
        self.signal = PublicSignal(self.E)
        self.delegate = SharedDelegate(delegate, self.signal)
        self.controller = Controller(self.E, selected_config(), known_healthy=False, signal=self.signal)
        CREATED.append(self)
