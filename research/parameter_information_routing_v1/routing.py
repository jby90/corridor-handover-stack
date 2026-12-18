from contextlib import contextmanager

import numpy as np
import torch

from research.cold_start_parameter_information_v1.information import current_parameters, override_context, known_availability

FACTORS = dict(neither=(False, False), both=(True, True), upstream=(True, False), predictor=(False, True))


class Authority:
    def __init__(self, name):
        if name not in FACTORS:
            raise ValueError('Unknown routing arm')
        self.name = name
        self.U, self.M = FACTORS[name]
        self.root = self.signal = None
        self.phase = None
        self.controls, self.reader_rows, self.model_rows, self.tube_rows, self.private_rows = [], [], [], [], []

    def register(self, root, signal):
        if self.root is not None:
            raise RuntimeError('Only one actual root environment')
        self.root, self.signal = root, signal

    def frame(self):
        values = self.root.step_count.detach().cpu().numpy()
        if not np.all(values == values[0]):
            raise RuntimeError('Original synchronized clock required')
        return int(values[0])

    @contextmanager
    def control(self, scenario):
        if scenario is not self.root:
            yield
            return
        if self.phase is not None:
            raise RuntimeError('Nested root control')
        self.phase = 'upstream'
        self.controls.append(self.frame())
        try:
            yield
        finally:
            self.phase = None

    @contextmanager
    def outer(self, scenario):
        if scenario is not self.root:
            yield
            return
        if self.phase != 'upstream':
            raise RuntimeError('Outer proposal outside actual root pre_step')
        self.phase = 'outer'
        try:
            yield
        finally:
            self.phase = 'upstream'

    def tube_enabled(self, scenario):
        return scenario is self.root and self.phase == 'upstream' and self.U

    def read(self, site):
        admitted = ((site == 'upstream' and self.phase == 'upstream' and self.U)
                    or (site == 'model' and self.phase == 'outer' and self.M))
        if not admitted or self.root is None:
            raise RuntimeError('Private information outside admitted layer/phase')
        output = current_parameters(self.root.heterogeneous_channel, self.frame())
        e = len(output['gains'])
        self.private_rows.append(dict(frame=np.full(e, self.frame()),
            site=np.full(e, 0 if site == 'upstream' else 1), **output))
        return output

    def reader(self, scenario, estimated):
        if scenario is not self.root or self.phase is None:
            return estimated
        if self.phase not in ('upstream', 'outer'):
            raise RuntimeError('Unknown live root read phase')
        informed = self.phase == 'upstream' and self.U
        selected = estimated
        if informed:
            private = self.read('upstream')
            selected = (torch.as_tensor(private['gains'], device=estimated[0].device),
                        torch.as_tensor(private['delays'], device=estimated[1].device))
        e = len(estimated[0])
        self.reader_rows.append(dict(frame=np.full(e, self.frame()),
            phase=np.full(e, 0 if self.phase == 'upstream' else 1), informed=np.full(e, informed),
            estimated_gains=estimated[0].detach().cpu().numpy().copy(),
            estimated_delays=estimated[1].detach().cpu().numpy().copy(),
            selected_gains=selected[0].detach().cpu().numpy().copy(),
            selected_delays=selected[1].detach().cpu().numpy().copy()))
        return selected

    def transform(self, signal, context, original):
        output = original(signal, context)
        if signal is not self.signal:
            return output
        if self.phase != 'outer':
            raise RuntimeError('Root prediction outside outer phase')
        before = {k: np.array(output[k], copy=True) for k in ('gains', 'delays', 'hold_probability', 'sigma')}
        if self.M:
            output = override_context(output, self.read('model'))
            signal.latest = output
            for key in before:
                signal.records[-1][key] = np.array(output[key], copy=True)
        e = len(output['gains'])
        self.model_rows.append(dict(frame=np.full(e, self.frame()), informed=np.full(e, self.M),
            outer_context_gains=np.array(context['gains'], copy=True),
            outer_context_delays=np.array(context['delays'], copy=True),
            **{'before_'+k: value for k, value in before.items()},
            **{k: np.array(output[k], copy=True) for k in before}))
        return output


@contextmanager
def tube_availability(authority, scenario):
    with known_availability(scenario, authority.tube_enabled(scenario)):
        yield
