"""The formula for the worth of a law"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ceiling as C  # noqa: E402

K = np.geomspace(1e-3, 1e4, 40001)


@pytest.mark.parametrize('smooth,d', [(1.5, 2), (3.5, 2), (2.5, 3)])
@pytest.mark.parametrize('q', [1 / 3, 1 / 2, 2 / 3])
def test_identity_for_any_spectrum(smooth, d, q):
    S = (1 + K ** 2) ** (-smooth - d / 2) * (1 + .5 * np.sin(np.log(K)))                                # any shape will do
    e, w = (lambda n: C.spectrum(1 / n, S, K, d)), K ** (d - 1)
    for s in (0, .02, .3):
        for n in (30., 1e4):
            part = (1 - s) * S / q                                                                      # density of each component that stays free
            exact = s + q * np.trapezoid(w * part / n / (part + 1 / n), K) / np.trapezoid(w * S, K)
            assert np.isclose(exact, C.with_law(e, n, q, s), rtol=1e-9)


def test_turning_point_and_worth_follow_from_the_slope():
    b, q, s = .7, .5, .01
    e = lambda n: n ** -b                                                                               # noqa: E731
    n = np.geomspace(1, 1e6, 4001)
    law = C.with_law(e, n, q, s)
    turn = n[np.argmax(law > e(n))]
    assert np.isclose(e(turn) / s, C.multiple(q, b), rtol=.02)
    w = C.worth(n, law, e(n))
    i = np.searchsorted(n, 200.)
    assert np.isclose(1 / w[i], C.inverse_worth(s / e(n[i]), q, b), rtol=.02)
    assert np.isclose(C.multiple(.5, 1), 2) and np.isclose(C.multiple(1 / 3, 1), 1.5) and np.isclose(C.inverse_worth(0, 1 / 3, .6), 1 / 3)


def test_an_opened_law_keeps_its_worth():
    nu, d, q, s = 1.5, 2, .5, .05
    S, w = (1 + K ** 2) ** (-nu - d / 2), K ** (d - 1)
    b = 1 - d / (2 * nu + d)
    t = 1e-6
    a, c = (1 - s) * S / q, s * S / (1 - q)
    opened = (q * np.trapezoid(w * a * t / (a + t), K) + (1 - q) * np.trapezoid(w * c * t / (c + t), K)) / np.trapezoid(w * S, K)
    n = np.geomspace(1e4, 1e8, 400)
    same = np.exp(np.interp(-np.log(opened), -np.log([C.spectrum(1 / v, S, K, d) for v in n]), np.log(n)))      # sensors without the law for this error
    assert np.isclose(same / 1e6, C.lasting(q, s, b), rtol=.02)
    assert np.isclose(C.lasting(.5, 0, .6), 2)


@pytest.mark.parametrize('smooth', ['se', '1.5', '2.5', '3.5'])
def test_the_covariances_obey_their_laws(smooth):
    for d in (2, 3):
        r = np.random.default_rng(1)
        X, y, h = r.random((6, d)), r.random((1, d)), 1e-4
        flow, pull, free = C.parts(X, X, smooth)
        for Q in (flow, pull):
            assert np.allclose(np.diag(Q), 1) and np.linalg.eigvalsh(Q).min() > -1e-9
        q = (d - 1) / d
        assert np.allclose(q * flow + (1 - q) * pull, np.kron(free, np.eye(d)))
        move = lambda k, i: C.parts(X, y + h * np.eye(d)[i], smooth)[k] - C.parts(X, y - h * np.eye(d)[i], smooth)[k]   # noqa: E731
        assert np.abs(sum(move(0, i)[:, i] for i in range(d))).max() / (2 * h) < 1e-4 * np.abs(move(0, 0)[:, 0]).max() / (2 * h) + 1e-4        # no divergence
        assert np.abs(move(1, 0)[:, 1] - move(1, 1)[:, 0]).max() / (2 * h) < 1e-3                                                             # no curl


@pytest.mark.parametrize('law', list(C.LAWS))
def test_simulated_networks_come_near_the_ceiling(law):
    z = C.simulate(law, '2.5', .01, sizes=(60, 90, 135, 200, 300, 450), draws=4)
    e = np.array(z['exact'])
    w = C.worth(z['sizes'], e[:, 0], z['free'])
    assert .75 < np.nanmedian(w) * z['q'] < 1.12, w
    assert (np.diff(e, axis=1) > 0).all()                                                                # a larger leak costs more
    o, f = np.array(z['opened']), np.array(z['free'])
    assert (o <= e + 1e-12).all() and (o <= f[:, None] * 1.0001).all()                                   # the opened law is never behind either model
    told = np.array([C.opened(lambda n: np.exp(np.interp(np.log(n), np.log(z['sizes']), np.log(f))), 90, z['q'], s) for s in C.LEAKS])
    assert np.allclose(np.log(told[1:] / o[1, 1:]), 0, atol=.45)
