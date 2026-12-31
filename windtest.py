"""Wind at 17 heights: predict from one year, test on three others.

Law: horizontal wind neither spreads nor gathers. Leak: air that rises or sinks. For every height and latitude band five numbers are fitted on the days of 2022:
the share of the leak, the length scales of law and leak, the roughness and the noise. The learning curves of exact physics and of the prior without physics follow
from them and from the layout, and so do the two turning points: stations from which the leak is noticed, stations from which exact physics hurts.
2020, 2021 and 2023 measure them.

python windtest.py fit | expect | run | show
"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

import laws
import turning
import winds

OUT = Path(__file__).with_name('results') / 'winds'
BANDS = {'north': (30, 70), 'tropics': (-20, 20), 'south': (-70, -30)}
SECTORS = range(0, 360, 60)
SIZES = (5, 8, 12, 18, 27, 40, 60, 90, 135, 200, 300)
LENGTHS = (.25, .35, .5, .7, 1., 1.4, 2., 2.8)
SHARES = (.003, .01, .03, .1, .2, .35, .5)
NEED = 3.1
FIT, TEST = (2022,), (2020, 2021, 2023)
FINE, ROUGH = (.003, .006, .01, .02, .03, .045, .065, .1, .14, .2, .28, .4, .55), (.5, 1., 2.)


def days(years):
    """-> [(year, record)] of the days that are on disk with both components"""
    have = {v: {(int(p.stem.split('-')[1]), int(p.stem.split('-')[2])) for p in winds.HOME.glob(f'{v}-????-????.npy')} for v in 'uv'}
    return sorted(d for d in have['u'] & have['v'] if d[0] in years)


def patch(day, level, band, sector):
    """-> places and winds (east and north alternating) of one sector"""
    i = np.flatnonzero((winds.LAT >= BANDS[band][0]) & (winds.LAT <= BANDS[band][1]))
    j = np.flatnonzero((winds.LON >= sector) & (winds.LON < sector + 60))
    lat, lon = (a.ravel() for a in np.meshgrid(winds.LAT[i], winds.LON[j], indexing='ij'))
    w = np.stack([np.load(winds.HOME / f'{v}-{day[0]}-{day[1]:04d}.npy', mmap_mode='r')[level][np.ix_(i, j)].ravel() for v in 'uv'], 1).astype(float)
    return laws.sphere(lat, lon), w


def pairs(idx):
    return np.stack([2 * idx, 2 * idx + 1], 1).ravel()


def kernels(S, lengths=LENGTHS):
    return [laws.wind(S, S, v) for v in lengths], [laws.wind(S, S, v, part='leak') for v in lengths]


def fit(job):
    """The five numbers with the largest evidence over the days of the fitting year. Every field has its own strength."""
    level, band = job
    rng, data = np.random.default_rng(level), []
    for k, day in enumerate(days(FIT)):
        for sector in (0, 120, 240) if k % 2 else (60, 180, 300):
            S, w = patch(day, level, band, sector)
            i = np.sort(rng.choice(len(w), 80, False))
            data.append((tuple(a[i] for a in S), (w[i] - w[i].mean(0)).ravel()))

    def evidence(law, leak, share, noise):
        total = 0.
        for (_, y), A, B in zip(data, law, leak):
            L = np.linalg.cholesky((1 - share) * A + share * B + noise * np.eye(len(y)))
            total -= len(y) * np.log((solve_triangular(L, y, lower=True, check_finite=False) ** 2).mean()) / 2 + np.log(np.diag(L)).sum()
        return total

    best = (-np.inf,)
    for shape in ROUGH:
        law = {v: [laws.wind(S, S, v, shape) for S, _ in data] for v in (.7, 1., 1.4, 2., 2.8, 4.)}
        leak = {v: [laws.wind(S, S, v, shape, part='leak') for S, _ in data] for v in (.25, .35, .5, .7, 1., 1.4, 2.)}
        a, b, s, e = 1.4, 1., .1, 1e-3                                                # one number after the other until nothing changes
        while True:
            old = (a, b, s, e)
            a = max(law, key=lambda v: evidence(law[v], leak[b], s, e))
            b = max(leak, key=lambda v: evidence(law[a], leak[v], s, e))
            s = max(FINE, key=lambda v: evidence(law[a], leak[b], v, e))
            e = max((1e-5, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2), key=lambda v: evidence(law[a], leak[b], s, v))
            if (a, b, s, e) == old:
                break
        ev = evidence(law[a], leak[b], s, e)
        if ev > best[0]:
            best = (ev, dict(length=a, leak_length=b, share=s, noise=e, shape=shape))
    return dict(level=int(winds.LEVELS[level]), band=band, evidence=best[0], **best[1])


def expected(z):
    """Turning points from the three fitted numbers and the layout alone."""
    S, _ = patch(days(FIT)[0], 0, z['band'], 0)
    N, rng, rows = len(S[0]), np.random.default_rng(1), []
    law, leak = kernels(S)
    C = (1 - z['share']) * laws.wind(S, S, z['length'], z['shape']) + z['share'] * laws.wind(S, S, z['leak_length'], z['shape'], part='leak') + z['noise'] * np.eye(2 * N)
    for n in SIZES:
        for _ in range(3 if n < 200 else 1):
            p = rng.permutation(N)
            tr, te = pairs(p[:n]), pairs(p[n:n + 100])
            a, b = turning.expect(law, C, tr, te), turning.expect([x + y for x, y in zip(law, leak)], C, tr, te)
            rows.append((n, a[1], b[1], -.5 * np.linalg.slogdet(C[np.ix_(tr, tr)])[1] - a[0]))
    return z | summary(rows)


def summary(rows):
    r = np.array(rows)
    m = np.array([r[r[:, 0] == n].mean(0) for n in SIZES if (r[:, 0] == n).any()])
    g = np.maximum(m[:, 3], 1e-9)
    seen = 0. if g[0] > NEED else (float(np.exp(np.interp(np.log(NEED), np.log(np.maximum.accumulate(g)), np.log(m[:, 0])))) if g.max() > NEED else np.inf)
    return dict(hurts=turning.crossing(m[:, 0], m[:, 1], m[:, 2]), noticed=seen, curve=m.round(9).tolist())


def measure(job):
    """One height, band and day: errors of both priors and the log Bayes factor for a leak, in three sectors."""
    level, band, day, where = job
    out = OUT / where / f'{winds.LEVELS[level]}-{band}-{day[0]}-{day[1]}.json'
    if out.exists():
        return
    rows = []
    for sector in SECTORS[::2]:
        S, w = patch(day, level, band, sector)
        law, leak = kernels(S)
        free, mixed = [x + y for x, y in zip(law, leak)], [(1 - s) * x + s * y for x, y in zip(law, leak) for s in SHARES]
        p = np.random.default_rng([level, *day, sector]).permutation(len(w))
        for n in SIZES:
            tr, te = p[:n], p[n:n + 100]
            mean = w[tr].mean(0)
            Y = (w - mean).ravel()[:, None]
            a, b = (turning.predict(f, Y, pairs(tr), pairs(te)) for f in (law, free))
            gain = turning.predict(mixed, Y, pairs(tr), pairs(te), True)[2]['averaged'] - a[2]['averaged'] if n <= 90 else np.nan
            t = Y[pairs(te)]
            rows.append((n, float(((a[1] - t) ** 2).sum() / (t ** 2).sum()), float(((b[1] - t) ** 2).sum() / (t ** 2).sum()), gain, sector))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows))


def seen(where):
    """-> {(height, band): array fields x sizes x (error of the law, error without it, log Bayes factor)}"""
    out = {}
    for p in sorted((OUT / where).glob('*.json')):
        level, band = p.stem.split('-')[:2]
        r = np.array(json.loads(p.read_text()), float)
        out.setdefault((int(level), band), []).extend(r[r[:, 4] == s][:, 1:4] for s in np.unique(r[:, 4]))
    return {k: np.array(v) for k, v in out.items()}


def show(expect, fields):
    n = np.array(SIZES)
    print('height band | fields | turning point measured, expected | errors of the law and without it at 12, 40, 135 stations: measured | expected | alarm at 12, 27, 60')
    for z in expect:
        f = fields.get((z['level'], z['band']))
        if f is None:
            continue
        m, c, k = f.mean(0), np.array(z['curve']), [2, 5, 8]
        print(f"{z['level']:5d} {z['band']:8s} {len(f):4d} | {turning.crossing(n, m[:, 0], m[:, 1]):6.1f} {z['hurts']:6.1f} |", *(f'{m[i, 0]:.3f}/{m[i, 1]:.3f}' for i in k), '|', *(f'{c[i, 1]:.3f}/{c[i, 2]:.3f}' for i in k), '|', (f[:, [2, 4, 6], 2] > np.log(20)).mean(0).round(2))


def main(do, *levels):
    use = [int(v) for v in levels if v.isdigit()] or list(range(17))
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as pool:
        if do == 'fit':
            z = list(pool.map(fit, [(k, b) for k in use for b in BANDS]))
            (OUT / 'fitted.json').write_text(json.dumps(z, indent=1))
            for r in z:
                print(r)
        if do == 'expect':
            z = list(pool.map(expected, json.loads((OUT / 'fitted.json').read_text())))
            (OUT / 'expected.json').write_text(json.dumps(z))
            for r in z:
                print({k: (round(v, 1) if k in ('hurts', 'noticed') else v) for k, v in r.items() if k != 'curve'})
        if do in ('run', 'try'):                                                        # try: days of the fitting year
            jobs = [(k, b, d, 'measured' if do == 'run' else 'tried') for d in (days(TEST)[::2] if do == 'run' else days(FIT)[::4]) for k in use for b in BANDS]
            for k, _ in enumerate(pool.map(measure, jobs), 1):
                if k % 50 == 0:
                    print(k, 'of', len(jobs), flush=True)
        if do == 'show':
            show(json.loads((OUT / 'expected.json').read_text()), seen(levels[0]))


if __name__ == '__main__':
    main(*sys.argv[1:])
