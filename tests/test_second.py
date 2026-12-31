"""The second law: covariances of wind and height, the trend, and the criteria on made-up curves"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import second  # noqa: E402
import secondjudge as J  # noqa: E402


def grid(step=.5):
    lat, lon = (a.ravel() for a in np.meshgrid(np.arange(40, 50.1, step), np.arange(0, 14.1, step), indexing='ij'))
    return lat, lon


def test_the_wind_of_the_covariance_is_the_derivative_of_the_height():
    lat, lon = np.array([45., 45., 45.]), np.array([10., 10.05, 9.95])
    K, m = second.joint(np.r_[lat, 45.05, 44.95, 47.], np.r_[lon, 10., 10., 13.], 1.), 6
    z = lambda i: K[2 * m + i]                                                                          # noqa: E731
    step = np.radians(.05) * second.laws.EARTH
    c = second.turn(45.)
    far = 2 * m + 5                                                                                     # covariance with the height of a distant place
    assert np.isclose(K[0, far], -c * (z(3)[far] - z(4)[far]) / (2 * step), rtol=1e-3)                   # east wind falls where the height rises to the north
    assert np.isclose(K[1, far], c * (z(1)[far] - z(2)[far]) / (2 * step * np.cos(np.radians(45))), rtol=1e-3)
    assert np.allclose(K, K.T) and np.linalg.eigvalsh(K).min() > -1e-6 * np.linalg.eigvalsh(K).max()


def test_the_trend_obeys_the_law():
    lat, lon = grid()
    B, m, n = second.trend(lat, lon), len(lat), len(np.unique(lon))
    rows, step, c = len(np.unique(lat)), np.radians(.5) * second.laws.EARTH, second.turn(lat).reshape(-1, n)
    for k in (0, 1):
        z, u, v = B[2 * m:, k].reshape(rows, n), B[:2 * m:2, k].reshape(rows, n), B[1:2 * m:2, k].reshape(rows, n)
        assert np.allclose(u[1:-1], (-c[:, :] * np.gradient(z, step, axis=0))[1:-1], rtol=2e-2, atol=2e-2 * np.abs(B[:2 * m, k]).max())
        across = step * np.cos(np.radians(lat)).reshape(rows, n)
        assert np.allclose(v[:, 1:-1], (c * np.gradient(z, axis=1) / across)[:, 1:-1], rtol=2e-2, atol=2e-2 * np.abs(B[:2 * m, k]).max())


def test_height_readings_alone_give_the_wind_of_a_balanced_field():
    r, lat, lon = np.random.default_rng(0), *grid(1.)
    K, m = second.joint(lat, lon, 1.), len(lat)
    f = np.linalg.cholesky(K + 1e-8 * np.diag(np.diag(K))) @ r.standard_normal(3 * m)
    p = r.permutation(m)
    tr, te = p[:60], p[60:]
    want, v = second.windtest.pairs(te), np.diag(K)[:2 * m].mean()
    _, q, _ = second.guess(lambda k: (second.joint(lat, lon, k), v), second.trend(lat, lon), ((.7, 1., 1.4), (0.,), (1e-6, 1e-4), (0., 1.)), 2 * m + tr, f[2 * m + tr], want, 2 * m)
    assert ((q - f[want]) ** 2).sum() / (f[want] ** 2).sum() < .1


def curves(turn, leak, sizes=J.N):
    free = 3 / sizes ** 1.2
    k = np.exp(np.interp(np.log(turn), np.log(sizes), np.log(free)))
    both = free / 2 + k / 2
    return np.stack([both * 1.05, free, both, both * 1.1, free * 4, np.minimum(free, both) * .9], 1), k


def test_the_judge_reads_a_known_turning_point():
    r, plan, fields = np.random.default_rng(1), [], {}
    for i, turn in enumerate((13., 25., 44., 72.)):
        m, k = curves(turn, None)
        plan.append(dict(level=500 - i, band='north', leak_balance=k / 1.5, leak_first=k / 2.4, errors=m.tolist()))
        fields[500 - i, 'north'] = m * np.exp(r.normal(0, .05, (60, *m.shape)))
    t, out = J.verdict(fields, plan)
    assert np.allclose(t.measured, [13, 25, 44, 72], rtol=.1) and np.allclose(t.multiple, 1.5, rtol=.1) and out['winner']['right'] == 1 and all(out['statements'].values())
    swapped = [z | dict(errors=np.array(z['errors'])[:, [0, 2, 1, 3, 4, 5]].tolist()) for z in plan]
    assert J.verdict(fields, swapped)[1]['winner']['right'] < .1


def test_exchange_rate():
    n = J.N
    m = np.stack([1 / n] * 6, 1)
    m[:, J.BOTH] = 1 / (2 * n)
    e = J.exchange(m)
    assert np.allclose(e[n <= 90], 2) and np.isnan(e[-1])
