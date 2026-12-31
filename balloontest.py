"""Real balloons at real stations: turning points computed from the odd months of 2026, measured in the even months.

Law and leak are those of `windtest.py`: horizontal wind neither spreads nor gathers; air that rises or sinks. For each region and height five numbers are fitted
on the odd months. They and the places of the stations give both learning curves and the turning point. The noise now contains the error of the balloons.

python balloontest.py fit | expect | try | run          try: odd months; run: even months
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

import balloons
import laws
import turning
from windtest import FINE, LENGTHS, ROUGH, SHARES, pairs

OUT = Path(__file__).with_name('results') / 'balloons'
SIZES, SPARE, EVERY, DRAWS = (8, 12, 18, 27, 40, 60, 90), 15, 4, 3
NOISE = (1e-3, 3e-3, .01, .02, .03, .05, .08, .12, .2, .3)
CASES = [(r, h) for r in balloons.REGIONS for h in balloons.HEIGHTS]


def winds(region, name):
    z = np.load(balloons.READ / f'{region.replace(" ", "-")}-{name}.npz')
    return z['W'][::EVERY], laws.sphere(z['lat'], z['lon'])


def here(W, k):
    """Stations that report at height k, day by day."""
    return [np.flatnonzero(np.isfinite(d[:, k, 0])) for d in W]


def sizes(who):
    """Sizes for which nine days in ten leave at least 15 stations to predict."""
    most = np.quantile([len(i) for i in who], .1) - SPARE
    return [n for n in SIZES if n <= most]


def fit(job):
    """The five numbers with the largest evidence over the odd months. Every field has its own strength."""
    region, height = job
    k, (W, S) = balloons.HEIGHTS.index(height), winds(region, 'odd')
    rng, data = np.random.default_rng(height), []
    for d, i in zip(W, here(W, k)):
        if len(i) >= 25:
            i = np.sort(rng.choice(i, min(80, len(i)), False))
            w = d[i, k].astype(float)
            data.append((i, (w - w.mean(0)).ravel()))
    if len(data) < 15:
        return dict(region=region, height=height, days=len(data))

    def evidence(A, B, share, noise):
        total, K = 0., (1 - share) * A + share * B
        for i, y in data:
            j = pairs(i)
            L = np.linalg.cholesky(K[np.ix_(j, j)] + noise * np.eye(len(j)))
            total -= len(y) * np.log((solve_triangular(L, y, lower=True, check_finite=False) ** 2).mean()) / 2 + np.log(np.diag(L)).sum()
        return total

    best = (-np.inf,)
    for shape in ROUGH:
        law = {v: laws.wind(S, S, v, shape) for v in (.5, .7, 1., 1.4, 2., 2.8, 4.)}
        leak = {v: laws.wind(S, S, v, shape, part='leak') for v in (.25, .35, .5, .7, 1., 1.4, 2.)}
        a, b, s, e = 1.4, 1., .1, .03
        while True:
            old = (a, b, s, e)
            a = max(law, key=lambda v: evidence(law[v], leak[b], s, e))
            b = max(leak, key=lambda v: evidence(law[a], leak[v], s, e))
            s = max(FINE, key=lambda v: evidence(law[a], leak[b], v, e))
            e = max(NOISE, key=lambda v: evidence(law[a], leak[b], s, v))
            if (a, b, s, e) == old:
                break
        ev = evidence(law[a], leak[b], s, e)
        if ev > best[0]:
            best = (ev, dict(length=a, leak_length=b, share=s, noise=e, shape=shape))
    return dict(region=region, height=height, days=len(data), evidence=best[0], **best[1])


def centred(C, tr):
    """Covariance of the winds after the mean of the training stations has been subtracted, east and north apart, as in the measurement."""
    A = np.eye(len(C))
    for c in (0, 1):
        A[np.ix_(np.arange(c, len(C), 2), tr[c::2])] -= 2 / len(tr)
    return A @ C @ A.T


def expected(z):
    """Learning curves of exact physics, of the prior without it and of the law with a fitted leak, from the five numbers and the stations alone."""
    if 'share' not in z:
        return z
    W, S = winds(z['region'], 'odd')
    who = here(W, balloons.HEIGHTS.index(z['height']))
    use, rng, rows = sizes(who), np.random.default_rng(1), []
    who = [i for i in who if len(i) >= max(use, default=0) + SPARE]
    law, leak = ([laws.wind(S, S, v, part=p) for v in LENGTHS] for p in ('closed', 'leak'))
    C = (1 - z['share']) * laws.wind(S, S, z['length'], z['shape']) + z['share'] * laws.wind(S, S, z['leak_length'], z['shape'], part='leak') + z['noise'] * np.eye(2 * len(S[0]))
    for d in rng.choice(len(who), 12):
        p = rng.permutation(who[d])
        for n in use:
            tr, te = pairs(p[:n]), pairs(p[n:n + 100])
            D = centred(C, tr)
            both = [turning.expect(f, D, tr, te)[1] for f in (law, [x + y for x, y in zip(law, leak)], [(1 - s) * x + s * y for x, y in zip(law, leak) for s in SHARES])]
            rows.append((n, *both))
    r = np.array(rows)
    m = np.array([r[r[:, 0] == n].mean(0) for n in use])
    return z | dict(stations=int(np.median([len(i) for i in who])), hurts=turning.crossing(m[:, 0], m[:, 1], m[:, 2]) if len(use) > 2 else None, curve=m.tolist())


def measure(job):
    """One region and height: errors of exact physics, of the prior without it and of the law with a leak, and the log Bayes factor for a leak."""
    region, height, name = job
    out = OUT / name / f'{region.replace(" ", "-")}-{height}.json'
    if out.exists():
        return
    k, (W, S) = balloons.HEIGHTS.index(height), winds(region, name)
    use = sizes(here(winds(region, 'odd')[0], k))
    law, leak = ([laws.wind(S, S, v, part=p) for v in LENGTHS] for p in ('closed', 'leak'))
    free, mixed = [x + y for x, y in zip(law, leak)], [(1 - s) * x + s * y for x, y in zip(law, leak) for s in SHARES]
    rows = []
    for d, i in enumerate(here(W, k)):
        if len(i) < max(use, default=1000) + SPARE:
            continue
        for draw in range(DRAWS):
            p = np.random.default_rng([height, d, draw]).permutation(i)
            for n in use:
                tr, te = p[:n], p[n:n + 100]
                Y = np.zeros((2 * len(S[0]), 1))
                Y[pairs(i), 0] = (W[d, i, k] - W[d, tr, k].mean(0)).ravel()
                a, b, c = (turning.predict(f, Y, pairs(tr), pairs(te)) for f in (law, free, mixed))
                t = Y[pairs(te)]
                rows.append((n, d, draw, *(float(((v[1] - t) ** 2).sum() / (t ** 2).sum()) for v in (a, b, c)), c[2]['averaged'] - a[2]['averaged']))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows))


def main(do):
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        if do == 'fit':
            (OUT / 'fitted.json').write_text(json.dumps(list(pool.map(fit, CASES)), indent=1))
        if do == 'expect':
            (OUT / 'expected.json').write_text(json.dumps(list(pool.map(expected, json.loads((OUT / 'fitted.json').read_text())))))
        if do in ('try', 'run'):
            jobs = [(r, h, 'even' if do == 'run' else 'odd') for r, h in CASES]
            for k, _ in enumerate(pool.map(measure, jobs), 1):
                print(k, 'of', len(jobs), flush=True)
    if do == 'expect':
        for z in json.loads((OUT / 'expected.json').read_text()):
            print({k: v for k, v in z.items() if k not in ('curve', 'evidence')})


if __name__ == '__main__':
    main(sys.argv[1])
