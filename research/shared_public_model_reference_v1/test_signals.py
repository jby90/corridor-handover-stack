import copy
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from research.shared_public_model_reference_v1.signals import PublicSignal, SharedDelegate, select_parameters


def context():
    z = np.zeros((1, 5, 2), np.float32)
    return dict(positions=z.copy(), velocities=z.copy(), queue=np.zeros((1, 5, 3, 2), np.float32),
        cache=z.copy(), gains=np.full((1, 5), .5, np.float32), delays=np.zeros((1, 5), int),
        target=np.zeros((1, 2)), slots=z.copy(), nominal=z.copy(),
        hold_probability=np.full((1, 5), .15), sigma=np.full((1, 5), .04),
        wall_centers=np.zeros((1, 13, 4, 2)), wall_angles=np.zeros((1, 13, 4)))


def test_no_private_extra_keys_and_no_input_mutation():
    c, state = context(), PublicSignal(1)
    before = {k: v.copy() for k, v in c.items()}
    state.transform(c)
    for k in c:
        np.testing.assert_array_equal(c[k], before[k])
    with pytest.raises(ValueError):
        PublicSignal(1).transform(dict(c, true_gains=np.ones((1, 5))))


def test_consecutive_own_queue_and_velocity_proxy():
    c, state = context(), PublicSignal(1)
    state.transform(c)
    c['queue'][:, :, -1] = .3
    c['velocities'][:] = .03
    out = state.transform(c)
    np.testing.assert_allclose(out['cache'], .3, atol=1e-7)
    assert state.observer.last_frame == 0
    c['queue'][:, :, -1] = .4
    with pytest.raises(AssertionError):
        state.transform(c)


def test_only_resolved_valid_public_parameters_are_substituted():
    c = context()
    lo, hi = np.ones((1, 5, 4)), np.zeros((1, 5, 4))
    lo[0, 0, 3], hi[0, 0, 3] = .375, .4375
    out = dict(lower=lo, upper=hi, healthy_possible=np.array([[False, True, True, True, True]]),
        certified_healthy=np.array([[False, True, False, False, False]]), inconsistent=np.array([False]))
    g, d, p, s, _, _ = select_parameters(c, out)
    assert g[0, 0] == .40625 and d[0, 0] == 3
    assert g[0, 1] == 1 and d[0, 1] == 0 and p[0, 1] == s[0, 1] == 0
    assert g[0, 2] == c['gains'][0, 2]
    out['inconsistent'][0] = True
    np.testing.assert_array_equal(select_parameters(c, out)[0], c['gains'])


class Scenario:
    def __init__(self):
        self.world = SimpleNamespace(device=torch.device('cpu'))

    def _compensation_parameters(self):
        return 'original'


class Delegate:
    def __init__(self, fail=False):
        self.scenario, self.fail = Scenario(), fail

    def __call__(self, intended):
        if self.fail:
            raise ValueError('test failure')
        return self.scenario._compensation_parameters()


@pytest.mark.parametrize('own', [False, True])
@pytest.mark.parametrize('fail', [False, True])
def test_temporary_root_binding_restores_exactly_even_on_exception(own, fail):
    delegate, signal = Delegate(fail), PublicSignal(1)
    if own:
        delegate.scenario._compensation_parameters = lambda: 'own-original'
    old = delegate.scenario._compensation_parameters
    signal.transform(context())
    wrapped = SharedDelegate(delegate, signal)
    if fail:
        with pytest.raises(ValueError):
            wrapped(None)
    else:
        gains, delays = wrapped(None)
        np.testing.assert_array_equal(gains.numpy(), signal.latest['gains'])
        np.testing.assert_array_equal(delays.numpy(), signal.latest['delays'])
    assert ('_compensation_parameters' in delegate.scenario.__dict__) == own
    assert delegate.scenario._compensation_parameters == old


def test_fork_deepcopy_returns_original_delegate_not_root_model_wrapper():
    wrapped = SharedDelegate(Delegate(), PublicSignal(1))
    fork = copy.deepcopy(wrapped)
    assert type(fork) is Delegate
    assert fork.scenario._compensation_parameters() == 'original'


def test_disabled_substitution_is_identity():
    c = context()
    out = PublicSignal(1, enabled=False).transform(c)
    for key in c:
        np.testing.assert_array_equal(c[key], out[key])
