import numpy as np
import pytest
from scipy.special import log_ndtr
from research.coarsened_likelihood_reference_v1.observer import Observer, fresh_log_ratio_lower, log_factor


def point_fresh_log_ratio(x, null, alternative, sigma=.04):
    values = np.where(x == -1, log_ndtr((-1-alternative)/sigma)-log_ndtr((-1-null)/sigma),
                      np.where(x == 1, log_ndtr((alternative-1)/sigma)-log_ndtr((null-1)/sigma),
                               ((x-null)**2-(x-alternative)**2)/(2*sigma**2)))
    return float(values.sum())


def test_clipping_atom_is_tail_mass_not_interior_density():
    answer = fresh_log_ratio_lower(1., 1., .98, .98, .8)
    expected = log_ndtr((.8-1)/.04)-log_ndtr((.98-1)/.04)
    assert np.isclose(answer, expected)
    assert not np.isclose(answer, ((1-.98)**2-(1-.8)**2)/(2*.04**2))


def test_interval_bound_below_all_point_and_mean_ratios():
    for l, u in ((-.5, .2), (-1., -.7), (.7, 1.), (-1., 1.), (1., 1.), (-1., -1.)):
        bound = float(fresh_log_ratio_lower(l, u, -.3, .6, .2))
        for mu in np.linspace(-.3, .6, 17):
            for x in np.linspace(l, u, 31):
                assert bound <= point_fresh_log_ratio(np.array([x]), np.array([mu]), np.array([.2])) + 1e-11


def test_full_transition_dominates_coarsened_factor_including_held_corners():
    rng = np.random.default_rng(2026110304)
    for k in range(120):
        commands = rng.uniform(-1, 1, (1, 5, 4, 2))
        previous = rng.uniform(-.9, .9, (1, 5, 2))
        if k % 3 == 0:
            previous[0, 0] = [1., -1.]
        null = .35*commands[0, 0, 2]
        q = rng.uniform(-1, 1, (1, 5, 2))
        force = np.clip(.35*commands[:, :, 2]+rng.normal(0, .04, (1, 5, 2)), -1, 1)
        if k % 2 == 0:
            force[0, 0] = previous[0, 0]
        lo, hi = np.clip(force-.002, -1, 1), np.clip(force+.002, -1, 1)
        pl, pu = np.clip(previous-.002, -1, 1), np.clip(previous+.002, -1, 1)
        answer = log_factor(lo, hi, pl, pu, commands, np.array([.3]), np.array([.4]), q)[0, 0, 2, 0]
        if np.array_equal(force[0, 0], previous[0, 0]):
            if np.all(np.abs(force[0, 0]) == 1):
                tail = lambda mean: np.exp(np.where(force[0, 0] == 1, log_ndtr((mean-1)/.04),
                                                    log_ndtr((-1-mean)/.04)).sum())
                p = .15+.85*tail(null)
                alternative = .15+.85*tail(q[0, 0])
                exact = np.log(.5+.5*alternative/p)
            else:
                exact = 0.
        else:
            exact = np.logaddexp(np.log(.5), np.log(.5)+point_fresh_log_ratio(force[0, 0], null, q[0, 0]))
        assert answer <= exact+1e-11
        assert answer >= np.log(.5)-1e-12


def test_unknown_hold_cannot_produce_positive_factor_from_repetition():
    x = np.full((1, 5, 2), .2)
    commands = np.ones((1, 5, 4, 2))
    out = log_factor(x, x, x, x, commands, np.array([.8]), np.array([.9]), x)
    assert np.all(out <= 0.)


def test_finer_cells_cannot_weaken_cellwise_lower_wealth():
    rng = np.random.default_rng(2026110305)
    coarse, fine = Observer(1, cells=8), Observer(1, cells=16)
    history = []
    for t in range(25):
        history.append(rng.uniform(-.8, .8, (1, 5, 2)))
        force = .4*history[-1]+rng.normal(0, .04, (1, 5, 2))
        lo, hi = np.clip(force-2e-5, -1, 1), np.clip(force+2e-5, -1, 1)
        coarse.observe(t, lo, hi, np.stack(history), np.ones(1, bool))
        fine.observe(t, lo, hi, np.stack(history), np.ones(1, bool))
        assert np.all(fine.log_wealth.reshape(1, 5, 4, 8, 2) >= coarse.log_wealth[..., None]-1e-10)


def test_predictor_does_not_read_current_observation():
    a, b = Observer(1), Observer(1)
    command = np.ones((1, 1, 5, 2))*.5
    first = a.observe(0, np.zeros((1, 5, 2)), np.zeros((1, 5, 2)), command, np.ones(1, bool))
    second = b.observe(0, np.ones((1, 5, 2))*.8, np.ones((1, 5, 2))*.8, command, np.ones(1, bool))
    np.testing.assert_array_equal(first['predictor_gain'], second['predictor_gain'])
    np.testing.assert_array_equal(first['predictor_delay'], second['predictor_delay'])


def test_empty_cells_are_not_reset():
    observer = Observer(1)
    observer.rejected[:] = True
    out = observer.observe(0, np.full((1, 5, 2), .1), np.full((1, 5, 2), .1),
                           np.zeros((1, 1, 5, 2)), np.ones(1, bool))
    assert out['inconsistent'].all() and (out['lower'] > out['upper']).all()


def test_invalid_prefix_and_noise_are_rejected():
    with pytest.raises(ValueError):
        Observer(1, sigma=0.)
    with pytest.raises(ValueError):
        Observer(1).observe(1, np.zeros((1, 5, 2)), np.zeros((1, 5, 2)),
                            np.zeros((2, 1, 5, 2)), np.ones(1, bool))
