import numpy as np

from research.public_model_validation_native_v1.common import ROOT
from research.fresh_scenario_control_reference_v1.controller import Controller as FreshController
from research.native_admission_reference_v1.controller import Proposal as NativeProposal

MODE = None
CREATED = []


class Controller(FreshController):
    def __init__(self,environments,*,signal,owner,validation):
        super().__init__(environments,samples=992,validation=validation)
        self.signal,self.owner = signal,owner
        self.model_inputs_verified = 0

    def command(self,context):
        updated = self.signal.transform(context)
        answer,spread = super().command(updated)
        for key in ('gains','delays','cache','hold_probability','sigma'):
            actual = self.model.context[key].detach().cpu().numpy()
            np.testing.assert_array_equal(actual,np.asarray(updated[key]).astype(actual.dtype))
        self.model_inputs_verified += 1
        return self.owner.bridge.modify(answer,self.signal.latest,frame=self.owner.calls,**self.owner.public_task()),spread


class Proposal(NativeProposal):
    def __init__(self,scenario,delegate,enabled,world):
        super().__init__(scenario,delegate,enabled,world)
        assert MODE in ('plain992','validated992')
        assert not self.signal.admission_enabled
        self.controller = Controller(self.E,signal=self.signal,owner=self,validation=MODE=='validated992')
        CREATED.append(self)
