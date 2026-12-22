from contextlib import contextmanager

import numpy as np
import torch


def active_for(arm, frame):
    if arm not in ('reproduced', 'cold40', 'full600') or frame < 0:
        raise ValueError('Unknown information arm or invalid frame')
    return frame < {'reproduced': 0, 'cold40': 40, 'full600': 600}[arm]


def current_parameters(channel, frame):
    if channel.step_index != frame:
        raise RuntimeError('Private information time does not match root control')
    enabled = channel.enabled and frame >= channel.condition.onset_step
    gains, delays = channel.gains.detach().clone(), channel.delays.detach().clone()
    if not enabled:
        gains, delays = torch.ones_like(gains), torch.zeros_like(delays)
    if not torch.isfinite(gains).all() or (gains <= 0).any() or (gains > 1).any():
        raise ValueError('Unsupported physical gain')
    if (delays < 0).any() or (delays > 3).any():
        raise ValueError('Unsupported physical delay')
    failed = (gains < 1) | (delays > 0)
    return dict(gains=gains.cpu().numpy().copy(), delays=delays.cpu().numpy().copy(),
        hold_probability=np.where(failed.cpu().numpy(), channel.condition.hold_probability, 0.),
        sigma=np.where(failed.cpu().numpy(), channel.condition.noise_std, 0.))


def override_context(context, parameters):
    result = dict(context)
    for key in ('gains', 'delays', 'hold_probability', 'sigma'):
        value = np.asarray(parameters[key])
        if value.shape != np.asarray(context[key]).shape:
            raise ValueError('Information shape mismatch')
        result[key] = value.astype(np.asarray(context[key]).dtype).copy()
    np.testing.assert_array_equal(result['cache'], context['cache'])
    return result


@contextmanager
def known_availability(scenario, enabled):
    if not enabled:
        yield
        return
    original = scenario.capacity_identified
    scenario.capacity_identified = torch.ones_like(original)
    try:
        yield
    finally:
        scenario.capacity_identified = original


class Authority:
    def __init__(self, arm):
        active_for(arm, 0)
        self.arm, self.root, self.signal = arm, None, None
        self.in_control = False
        self.upstream_rows, self.signal_rows, self.tube_rows = [], [], []
        self.private_reads, self.root_controls = [], []

    def register(self, root, signal):
        if self.root is not None:
            raise RuntimeError('Only one actual root environment is allowed')
        self.root, self.signal = root, signal

    def frame(self):
        values = self.root.step_count.detach().cpu().numpy()
        if not np.all(values == values[0]):
            raise RuntimeError('Original synchronized root control clock required')
        return int(values[0])

    def enabled(self, scenario):
        return scenario is self.root and self.in_control and active_for(self.arm, self.frame())

    @contextmanager
    def control(self, scenario):
        if scenario is not self.root:
            yield
            return
        if self.in_control:
            raise RuntimeError('Nested real root control')
        self.in_control = True
        self.root_controls.append(self.frame())
        try:
            yield
        finally:
            self.in_control = False

    def read(self):
        if not self.enabled(self.root):
            raise RuntimeError('No private information outside admitted root control')
        answer = current_parameters(self.root.heterogeneous_channel, self.frame())
        self.private_reads.append(dict(frame=np.full(len(answer['gains']), self.frame()), **answer))
        return answer

    def upstream(self, scenario, estimated):
        if scenario is not self.root or not self.in_control:
            return estimated
        selected = estimated
        enabled = self.enabled(scenario)
        if enabled:
            private = self.read()
            selected = (torch.as_tensor(private['gains'], device=estimated[0].device),
                        torch.as_tensor(private['delays'], device=estimated[1].device))
        e = len(selected[0])
        self.upstream_rows.append(dict(frame=np.full(e, self.frame()), information_active=np.full(e, enabled),
            estimated_gains=estimated[0].detach().cpu().numpy().copy(),
            estimated_delays=estimated[1].detach().cpu().numpy().copy(),
            selected_gains=selected[0].detach().cpu().numpy().copy(),
            selected_delays=selected[1].detach().cpu().numpy().copy()))
        return selected

    def transform(self, signal, context, original):
        output = original(signal, context)
        if signal is not self.signal:
            return output
        if not self.in_control:
            raise RuntimeError('Root predictive signal outside root control')
        enabled = self.enabled(self.root)
        before = {k: np.array(output[k], copy=True) for k in ('gains', 'delays', 'hold_probability', 'sigma')}
        if enabled:
            output = override_context(output, self.read())
            signal.latest = output
            for key in before:
                signal.records[-1][key] = np.array(output[key], copy=True)
        e = len(output['gains'])
        self.signal_rows.append(dict(frame=np.full(e, self.frame()), information_active=np.full(e, enabled),
            **{'before_'+k: v for k, v in before.items()},
            **{k: np.array(output[k], copy=True) for k in before}))
        return output
