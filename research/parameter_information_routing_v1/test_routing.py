import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from research.parameter_information_routing_v1.routing import Authority, FACTORS, tube_availability


class CurrentOnly:
    def __init__(self):
        self.gains = torch.tensor([[1., .4, 1., .4, 1.]])
        self.delays = torch.tensor([[0, 3, 0, 3, 0]])
        self.step_index, self.enabled = 0, True
        self.condition = SimpleNamespace(onset_step=0, hold_probability=.15, noise_std=.04)

    def __getattr__(self, key):
        raise AssertionError('Forbidden channel field '+key)


def fixture(name):
    a = Authority(name)
    sc = SimpleNamespace(step_count=torch.zeros(1, dtype=torch.long), heterogeneous_channel=CurrentOnly(),
                         capacity_identified=torch.zeros((1, 5), dtype=torch.bool))
    signal = SimpleNamespace(records=[], latest=None)
    a.register(sc, signal)
    estimate = (torch.ones((1, 5)), torch.zeros((1, 5), dtype=torch.long))
    context = dict(gains=np.ones((1, 5), np.float32), delays=np.zeros((1, 5), np.int64),
        hold_probability=np.full((1, 5), .15), sigma=np.full((1, 5), .04),
        cache=np.full((1, 5, 2), .12, np.float32), nominal=np.ones((1, 5, 2), np.float32))
    return a, sc, signal, estimate, context


def original(signal, ctx):
    signal.latest = ctx
    signal.records.append({k: np.array(v, copy=True) for k, v in ctx.items()})
    return ctx


def test_factor_map():
    assert set(FACTORS.values()) == {(False, False), (True, False), (False, True), (True, True)}
    with pytest.raises(ValueError):
        Authority('unknown')


def test_reset_no_privilege():
    a, sc, _, est, _ = fixture('both')
    assert a.reader(sc, est) is est and not a.tube_enabled(sc)
    with pytest.raises(RuntimeError):
        a.read('upstream')


def test_upstream_only_never_informs_outer():
    a, sc, signal, est, ctx = fixture('upstream')
    with a.control(sc):
        assert a.reader(sc, est)[0][0, 1] == .4
        with a.outer(sc):
            assert a.reader(sc, est) is est
            assert a.transform(signal, ctx, original) is ctx
    assert all((r['site'] == 0).all() for r in a.private_rows)


def test_predictor_only_keeps_upstream_estimated():
    a, sc, signal, est, ctx = fixture('predictor')
    with a.control(sc):
        assert a.reader(sc, est) is est and not a.tube_enabled(sc)
        with a.outer(sc):
            assert a.reader(sc, est) is est
            out = a.transform(signal, ctx, original)
            assert out['gains'][0, 1] == np.float32(.4)
    assert all((r['site'] == 1).all() for r in a.private_rows)


def test_combined_actual_model_and_cache():
    a, sc, signal, est, ctx = fixture('both')
    with a.control(sc):
        a.reader(sc, est)
        with a.outer(sc):
            assert a.reader(sc, est) is est
            out = a.transform(signal, ctx, original)
            assert out['cache'] is ctx['cache'] and out['nominal'] is ctx['nominal']
            for key in ('gains', 'delays', 'hold_probability', 'sigma'):
                np.testing.assert_array_equal(out[key], signal.records[-1][key])


def test_availability_joint_and_restore():
    a, sc, _, _, _ = fixture('upstream')
    previous = sc.capacity_identified
    with a.control(sc):
        with pytest.raises(ValueError):
            with tube_availability(a, sc):
                assert sc.capacity_identified.all()
                raise ValueError('test')
        assert sc.capacity_identified is previous
        with a.outer(sc):
            assert not a.tube_enabled(sc)


def test_fork_identity_excluded():
    a, sc, _, est, _ = fixture('both')
    clone = copy.copy(sc)
    with a.control(sc):
        assert a.reader(clone, est) is est and not a.tube_enabled(clone)
        with a.outer(clone):
            assert a.phase == 'upstream'


def test_phase_restoration_after_exception():
    a, sc, _, _, _ = fixture('both')
    with pytest.raises(ValueError):
        with a.control(sc):
            with a.outer(sc):
                raise ValueError('test')
    assert a.phase is None
    with pytest.raises(RuntimeError):
        with a.outer(sc):
            pass


def test_forbidden_layer_read_rejected():
    a, sc, _, _, _ = fixture('both')
    with a.control(sc):
        with pytest.raises(RuntimeError):
            a.read('model')
        with a.outer(sc):
            with pytest.raises(RuntimeError):
                a.read('upstream')
            with pytest.raises(RuntimeError):
                a.read('cache')


def test_current_only_channel_spy():
    a, sc, _, _, _ = fixture('both')
    with a.control(sc):
        output = a.read('upstream')
        np.testing.assert_array_equal(output['gains'], sc.heterogeneous_channel.gains)
        output['gains'][:] = 0
        assert sc.heterogeneous_channel.gains[0, 0] == 1.
