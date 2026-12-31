"""What a law is worth, as a formula.

A field with m components obeys linear laws that fix r of them; q = (m - r) / m is the share that stays free. The laws leave out the share s of the variance. If e(n) is the relative
error of the model without the laws in a dense network of n sensors, then with the laws built in it is
    s + (1 - s) e(n (1 - s) / q),
for every spectrum, dimension and noise (theorem in the paper; `identity` checks it by quadrature). Without a leak the laws are worth 1 / q = m / (m - r) times the sensors.

python ceiling.py simulate LAW SMOOTH NOISE    expected errors of simulated networks, 8 to 2200 sensors at random places -> results/ceiling/
python ceiling.py systems                      wind, networks and balloons: leak over error, one over worth -> results/ceiling/systems.json
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np  # noqa: E402
from scipy.linalg import cho_factor, cho_solve  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results' / 'ceiling'
LAWS = {'flow-2d': (2, 1 / 2), 'flow-3d': (3, 2 / 3), 'potential-3d': (3, 1 / 3)}                       # dimension, share that stays free: no divergence in the plane and in space, no curl in space
SIZES, LEAKS, LENGTH, DRAWS = (8, 12, 18, 27, 40, 60, 90, 135, 200, 300, 450, 680, 1000, 1500, 2200), (0., .003, .01, .03, .1), .3, 90


# ---------------------------------------------------------------- the formula
def with_law(e, n, q, s=0.):
    """Relative error with the laws built in, from the error e(n) without them"""
    return s + (1 - s) * e(n * (1 - s) / q)


def opened(e, n, q, s):
    """Relative error with the laws opened by their own leak"""
    return (1 - s) * e(n * (1 - s) / q) + s * e(n * s / (1 - q))


def inverse_worth(leak_over_error, q, b):
    """One over worth where e falls as n^-b (small leak)"""
    return (leak_over_error + q ** b) ** (1 / b)


def multiple(q, b):
    """Error without the laws at the turning point, in units of the leak"""
    return 1 / (1 - q ** b)


def lasting(q, s, b):
    """Worth that a law opened by its own leak keeps in ever larger networks"""
    a = 1 - b
    return (q ** b * (1 - s) ** a + (1 - q) ** b * s ** a) ** (-1 / b)


def spectrum(tau, S, k, d):
    """Relative error of the best prediction of a field with spectral density S(k) in d dimensions from white noise of strength tau"""
    w = k ** (d - 1)
    return np.trapezoid(w * S * tau / (S + tau), k) / np.trapezoid(w * S, k)


# ---------------------------------------------------------------- simulated networks
def radial(smooth, r, length=LENGTH):
    """phi'(r)/r, phi''(r) and -phi''(0) of a covariance phi: 'se' or a Matern of order 1.5, 2.5, 3.5"""
    if smooth == 'se':
        e = np.exp(-r * r / 2 / length ** 2)
        return -e / length ** 2, -(1 - (r / length) ** 2) * e / length ** 2, 1 / length ** 2
    v = float(smooth)
    a = np.sqrt(2 * v) / length
    x = a * r
    e = np.exp(-x)
    if v == 1.5:
        return -a * a * e, -a * a * (1 - x) * e, a * a
    if v == 2.5:
        return -(a * a / 3) * (1 + x) * e, -(a * a / 3) * (1 + x - x * x) * e, a * a / 3
    if v == 3.5:
        p = 1 + x + x * x / 3
        return -(a * a / 5) * p * e, -(a * a / 5) * (p - x * x * (1 + x) / 3) * e, a * a / 5
    raise ValueError(smooth)


def parts(X, Y, smooth):
    """Covariances of a field without divergence and of one without curl, one unit of variance per component, and the scalar one of independent components"""
    n, m, d = len(X), len(Y), X.shape[1]
    z = X[:, None] - Y[None]
    r = np.sqrt((z ** 2).sum(-1))
    h = np.divide(z, r[..., None], out=np.zeros_like(z), where=r[..., None] > 0)
    p, s, v = radial(smooth, r)
    both = h[:, :, :, None] * h[:, :, None, :]
    hess = p[..., None, None] * (np.eye(d) - both) + s[..., None, None] * both
    hess[r == 0] = -v * np.eye(d)
    lap = np.where(r == 0, -d * v, (d - 1) * p + s)
    flow = (hess - lap[..., None, None] * np.eye(d)) / ((d - 1) * v)
    lay = lambda a: a.transpose(0, 2, 1, 3).reshape(n * d, m * d)                                       # noqa: E731
    return lay(flow), lay(-hess / v), -lap / (d * v)


def errors(law, smooth, noise, n, rng, targets=40):
    """Expected relative errors with the law and with the law opened by its leak (one per leak) and without it, for sensors and targets at random places. Every model knows length,
    smoothness and noise."""
    d, q = LAWS[law]
    X, Y = rng.random((n, d)), .2 + .6 * rng.random((targets, d))
    nn, tn = parts(X, X, smooth), parts(Y, X, smooth)
    i = 0 if law.startswith('flow') else 1                                                              # which part obeys the law; the other one is the leak
    c = cho_factor(nn[i] + noise * np.eye(n * d), lower=True, check_finite=False)
    W = cho_solve(c, tn[i].T, check_finite=False).T
    one = lambda k: (d * targets - 2 * (W * tn[k]).sum() + ((W @ nn[k]) * W).sum()) / (d * targets)     # noqa: E731
    keep, lose, own = one(i), one(1 - i), noise * (W * W).sum() / (d * targets)
    w = cho_solve(cho_factor(nn[2] + noise * np.eye(n), lower=True, check_finite=False), tn[2].T, check_finite=False).T
    free = 1 - 2 * (w * tn[2]).sum() / targets + ((w @ nn[2]) * w).sum() / targets + noise * (w * w).sum() / targets
    ajar = [keep + own]
    for s in LEAKS[1:]:
        A, B = (1 - s) * nn[i] + s * nn[1 - i], (1 - s) * tn[i] + s * tn[1 - i]                         # the true covariance: the error is what the best linear prediction leaves
        ajar.append(1 - (cho_solve(cho_factor(A + noise * np.eye(n * d), lower=True, check_finite=False), B.T, check_finite=False).T * B).sum() / (d * targets))
    return [(1 - s) * keep + s * lose + own for s in LEAKS], ajar, free


def simulate(law, smooth, noise, sizes=SIZES, draws=DRAWS, seed=0):
    rng, out = np.random.default_rng(seed), [[], [], []]
    for n in sizes:
        v = [errors(law, smooth, noise, n, rng) for _ in range(draws if n < 200 else max(3, draws // 3) if n < 1000 else max(3, draws // 9))]
        for k in range(3):
            out[k].append(np.exp(np.mean(np.log([a[k] for a in v]), 0)).tolist())
    return dict(law=law, smooth=smooth, noise=noise, q=LAWS[law][1], sizes=list(sizes), leaks=list(LEAKS), draws=draws, exact=out[0], opened=out[1], free=out[2])


def worth(n, law, free):
    """Sensors that the model without the law needs for the same error, over n; nan where the curve does not reach"""
    n, x, y = np.asarray(n, float), np.log(np.asarray(law, float)), np.log(np.minimum.accumulate(np.asarray(free, float)))
    return np.where((x <= y[0]) & (x >= y[-1]), np.exp(np.interp(-x, -y, np.log(n))) / n, np.nan)


# ---------------------------------------------------------------- everything that was measured
def systems():
    """[system, case, sensors, leak over error without the law, one over worth, slope of the learning curve]"""
    sys.path[:0] = [str(HERE), str(HERE / 'figures')]
    import balloonjudge
    import netjudge
    import windtest
    import worth_shown
    rows, expected = [], {(z['level'], z['band']): z for z in json.loads((windtest.OUT / 'expected.json').read_text())}

    def add(system, case, n, law, free, s, noise=0.):
        n, law, free = (np.asarray(v, float) for v in (n, law, free))
        w, e = worth(n, law, free), np.maximum((free - noise) / (1 - noise), 1e-9)
        rows.extend((system, case, float(a), float(s / b), float(1 / c)) for a, b, c in zip(n, e, w) if np.isfinite(c))
    for k, f in windtest.seen('measured').items():
        m = f.mean(0)
        add('wind', f'{k[0]} {k[1]}', windtest.SIZES, m[:, 0], m[:, 1], expected[k]['share'])
    for (level, band), g in netjudge.cases(worth_shown.NETS).groupby(level=[0, 1]):
        add('networks', f'{level} {band}', g.index.get_level_values('n'), g.exact, g.free, expected[level, band]['share'])
    fitted = {(z['region'], z['height']): z for z in json.loads((HERE / 'results/balloons/fitted.json').read_text())}
    for k, g in balloonjudge.verdict('even')[0].groupby(['region', 'height']):
        add('balloons', f'{k[0]} {k[1]}', g.n, g.law, g.free, fitted[k]['share'], fitted[k]['noise'] / (1 + fitted[k]['noise']))
    second = HERE / 'results/winds/second'
    if (second / 'measured-verdict.json').exists():
        import second as S
        leak = {(z['level'], z['band']): z['leak_balance'] for z in json.loads((second / 'expected-2022.json').read_text())}
        for k, f in S.seen('measured').items():
            m = f.mean(0)
            add('balance', f'{k[0]} {k[1]}', S.SIZES, m[:, 2], m[:, 1], leak[k])
    return rows


def rank(rows, name):
    """Rank correlation of leak over error and one over worth in one system"""
    x, y = (np.argsort(np.argsort(v)) for v in np.array([r[3:] for r in rows if r[0] == name]).T)
    return float(np.corrcoef(x, y)[0, 1])


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == 'simulate':
        law, smooth, noise = sys.argv[2], sys.argv[3], float(sys.argv[4])
        (OUT / f'{law}-{smooth}-{noise:g}.json').write_text(json.dumps(simulate(law, smooth, noise)) + '\n')
    else:
        r = systems()
        (OUT / 'systems.json').write_text(json.dumps(r) + '\n')
        for name in dict.fromkeys(v[0] for v in r):
            x, y = np.array([v[3:] for v in r if v[0] == name]).T
            near = x < 1
            a = np.linalg.lstsq(np.c_[np.ones(near.sum()), x[near]], y[near], rcond=None)[0]
            print(f'{name}: {len(x)} points, 1/worth = {a[0]:.2f} + {a[1]:.2f} leak/error below 1; rank correlation {rank(r, name):.2f}')
