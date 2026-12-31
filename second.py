"""A second law and a second instrument: geostrophic balance ties the wind to the height of the pressure surface.

Law: wind = (g/f) r x grad z, with the Coriolis parameter f. It fixes two of the three components (east wind, north wind, height), where 'air neither spreads nor
gathers' fixes one of two. Leak: the ageostrophic wind. A station reads the wind, the height, or both.

python second.py share             share of the wind that the law leaves out, in the maps of 2022
python second.py try | run [level ...]
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np  # noqa: E402
from scipy.linalg import LinAlgError, cholesky, solve_triangular  # noqa: E402

import heights  # noqa: E402
import laws  # noqa: E402
import turning  # noqa: E402
import windtest  # noqa: E402
import winds  # noqa: E402

G, SPIN = 9.80665, 7.2921e-5
SIZES, LENGTHS, SECTORS = (5, 8, 12, 18, 27, 40, 60, 90, 135, 200), (.5, .7, 1., 1.4, 2., 2.8, 4.), range(0, 360, 60)
WIND_NOISE, HEIGHT_NOISE, TRENDS = (1e-3, 3e-3, .01, .03, .1, .3, 1., 3.), (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, .1), (0., 1., 10., 100.)
SHARES, LEAKS, OUT = (.03, .1, .3), (.35, 1.), windtest.OUT / 'second'


def turn(lat):
    """g / f in (m/s) per (m per thousand kilometres)"""
    return G / (2 * SPIN * np.sin(np.radians(lat))) / 1e6


def patch(day, level, band, sector):
    """-> latitudes, longitudes, wind (east, north) and height of one sector"""
    i = np.flatnonzero((winds.LAT >= windtest.BANDS[band][0]) & (winds.LAT <= windtest.BANDS[band][1]))
    j = np.flatnonzero((winds.LON >= sector) & (winds.LON < sector + 60))
    lat, lon = (a.ravel() for a in np.meshgrid(winds.LAT[i], winds.LON[j], indexing='ij'))
    pick = lambda home, v: np.load(home / f'{v}-{day[0]}-{day[1]:04d}.npy', mmap_mode='r')[level][np.ix_(i, j)].ravel().astype(float)  # noqa: E731
    return lat, lon, np.stack([pick(winds.HOME, v) for v in 'uv'], 1), pick(heights.HOME, 'z')


def balanced(day, level):
    """Wind of the law on the whole grid, from differences of the height -> east, north; and the wind of the map"""
    z = np.load(heights.HOME / f'z-{day[0]}-{day[1]:04d}.npy')[level].astype(float)
    c, step, across = turn(np.where(winds.LAT == 0, np.nan, winds.LAT))[:, None], np.radians(2.5) * laws.EARTH, np.cos(np.radians(winds.LAT))[:, None]
    north, east = np.full_like(z, np.nan), (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / (2 * step * np.maximum(across, 1e-3))
    north[1:-1] = (z[:-2] - z[2:]) / (2 * step)
    return np.stack([-c * north, c * east]), np.stack([np.load(winds.HOME / f'{v}-{day[0]}-{day[1]:04d}.npy')[level] for v in 'uv']).astype(float)


def joint(lat, lon, length, shape=1.):
    """Covariance of (wind of the law, height) over all places, for a height of unit variance. Order: winds (east, north alternating), then heights."""
    x, e, n = laws.sphere(lat, lon)
    d, c = x[:, None] - x[None], turn(lat)
    s = (d ** 2).sum(-1) / 2
    p, q = laws.radial(s, length, shape)
    away = np.stack([-n, e], 1) * c[:, None, None]                                                    # the wind is the derivative of z in this direction
    left, right = np.einsum('iak,ijk->iaj', away, d), np.einsum('jbk,ijk->ijb', away, d)
    ww = np.einsum('iak,jbk->iajb', away, away) * p[:, None, :, None] - left[:, :, :, None] * right[:, None] * q[:, None, :, None]
    m, K = len(x), np.empty((3 * len(x), 3 * len(x)))
    K[:2 * m, :2 * m] = ww.reshape(2 * m, 2 * m)
    K[:2 * m, 2 * m:] = (-left * p[:, None]).reshape(2 * m, m)                                        # cov(d z(x), z(y))
    K[2 * m:, :2 * m] = K[:2 * m, 2 * m:].T
    K[2 * m:, 2 * m:] = (1 + s / (shape * length ** 2)) ** -shape
    return K


def trend(lat, lon):
    """A height that is constant or rises evenly to the east or north, and the wind that belongs to it: columns of a design, heights of unit variance"""
    x, e, n = laws.sphere(lat, lon)
    c, mid = turn(lat), x.mean(0)
    up = mid / np.linalg.norm(mid)
    a = np.cross([0., 0., 1.], up)
    axes = np.stack([a / np.linalg.norm(a), np.cross(up, a / np.linalg.norm(a))], 1)                   # east and north in the middle of the sector
    wind = np.concatenate([(np.stack([-n, e], 1) * c[:, None, None] @ axes).reshape(2 * len(x), 2), np.zeros((2 * len(x), 1))], 1)
    height = np.column_stack([(x - mid) @ axes, np.ones(len(x))])
    return np.vstack([wind, height]) / np.sqrt((height ** 2).mean(0))


def evidence(K, B, rows, Y, extra, steady):
    """Evidence of the readings Y (rows of the joint field) for K + trend + noise at the best amplitude -> evidence, weights"""
    C = K[np.ix_(rows, rows)] + steady * B[rows] @ B[rows].T
    C[np.diag_indices_from(C)] += extra
    try:
        L = cholesky(C, lower=True, check_finite=False)
    except LinAlgError:
        return -np.inf, None
    z, m = solve_triangular(L, Y, lower=True, check_finite=False), len(rows)
    return -m / 2 * np.log((z ** 2).sum() / m) - np.log(np.diag(L)).sum(), solve_triangular(L.T, z, lower=False, check_finite=False)


def guess(family, B, grids, rows, Y, want, m):
    """family(k) -> covariance and the variance of its wind for setting k. grids: settings, noise of the winds, noise of the heights, strength of the trend.
    One number after the other is moved to the largest evidence until nothing changes. -> evidence, prediction of the wanted rows, settings"""
    of_wind, seen = rows < m, {}

    def at(i):
        if i not in seen:
            K, v = family(grids[0][i[0]])
            seen[i] = evidence(K, B, rows, Y, np.where(of_wind, grids[1][i[1]] * v, grids[2][i[2]]), grids[3][i[3]])
        return seen[i][0]
    i = tuple(len(g) // 2 for g in grids)
    while True:
        old = i
        for k, g in enumerate(grids):
            i = max((i[:k] + (j,) + i[k + 1:] for j in range(len(g))), key=at)
        if i == old:
            break
    K, _ = family(grids[0][i[0]])
    return seen[i][0], (K[np.ix_(want, rows)] + grids[3][i[3]] * B[want] @ B[rows].T) @ seen[i][1], tuple(g[j] for g, j in zip(grids, i))


def measure(job):
    """One height, belt and day in three sectors: error of the wind at unseen places without a law, with the first law, and with the second one from winds, heights or both"""
    level, band, day, where = job
    out = OUT / where / f'{winds.LEVELS[level]}-{band}-{day[0]}-{day[1]}.json'
    if out.exists():
        return
    rows = []
    for sector in SECTORS[::2]:
        lat, lon, w, z = patch(day, level, band, sector)
        N, S = len(w), laws.sphere(lat, lon)
        law, leak = windtest.kernels(S)
        free, B = [a + b for a, b in zip(law, leak)], trend(lat, lon)
        K = {v: joint(lat, lon, v) for v in LENGTHS}
        of = {v: np.diag(k)[:2 * N].mean() for v, k in K.items()}                                      # variance of the wind for a height of unit variance
        rest = {v: (laws.wind(S, S, v) + laws.wind(S, S, v, part='leak')) / 2 for v in LEAKS}          # wind outside the law: any direction, no height

        def opened(k):
            J = K[k[0]].copy()
            J[:2 * N, :2 * N] += k[1] / (1 - k[1]) * of[k[0]] * rest[k[2]]
            return J, of[k[0]]
        p, full = np.random.default_rng([level, *day, sector]).permutation(N), np.concatenate([w.ravel(), z])
        for n in SIZES:
            tr, te = p[:n], p[n:n + 100]
            mean, W, H, want = w[tr].mean(0), windtest.pairs(tr), 2 * N + tr, windtest.pairs(te)
            Y = (w - mean).ravel()[:, None]
            t = Y[want, 0]
            off = lambda q: float(((q - t) ** 2).sum() / (t ** 2).sum())                                # noqa: E731
            got = [off(turning.predict(f, Y, W, want)[1][:, 0]) for f in (law, free)]
            level_z = z[tr].mean()
            for rows_in, noises in ((np.concatenate([W, H]), (WIND_NOISE, HEIGHT_NOISE)), (W, (WIND_NOISE, (0.,))), (H, ((0.,), HEIGHT_NOISE))):
                Z = full[rows_in] - np.where(rows_in >= 2 * N, level_z, 0)
                q = guess(lambda v: (K[v], of[v]), B, (LENGTHS, *noises, TRENDS), rows_in, Z, want, 2 * N)[1]
                got.append(off(q - np.tile(mean, len(te))))
            both = np.concatenate([W, H])
            Z = full[both] - np.where(both >= 2 * N, level_z, 0)
            ev, q, how = guess(opened, B, ([(a, s, b) for a in LENGTHS for s in SHARES for b in LEAKS], (1e-4, 1e-3, 1e-2), HEIGHT_NOISE, TRENDS), both, Z, want, 2 * N) if n <= 90 else (0, None, None)
            got.append(off(q - np.tile(mean, len(te))) if q is not None else np.nan)
            rows.append((n, *got, sector))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows))


NAMES = ('air neither spreads nor gathers', 'no law', 'balance, winds and heights', 'balance, winds', 'balance, heights', 'balance opened, winds and heights')


def seen(where):
    out = {}
    for p in sorted((OUT / where).glob('*.json')):
        level, band = p.stem.split('-')[:2]
        r = np.array(json.loads(p.read_text()), float)
        out.setdefault((int(level), band), []).extend(r[r[:, -1] == s][:, 1:-1] for s in np.unique(r[:, -1]))
    return {k: np.array(v) for k, v in out.items()}


def share(years=(2022,)):
    """Share of the wind that the law leaves out: variance of (wind - wind of the law) over the variance of the wind, both without the mean of the sector"""
    rows = []
    for k, level in enumerate(winds.LEVELS):
        for band, (south, north) in windtest.BANDS.items():
            i, top, bottom = np.flatnonzero((winds.LAT >= south) & (winds.LAT <= north) & (winds.LAT != 0)), 0., 0.
            for day in windtest.days(years):
                if not (heights.HOME / f'z-{day[0]}-{day[1]:04d}.npy').exists():
                    continue
                g, w = balanced(day, k)
                for sector in SECTORS:
                    j = np.flatnonzero((winds.LON >= sector) & (winds.LON < sector + 60))
                    a, b = ((q[:, i][:, :, j]).reshape(2, -1) for q in (w, w - g))
                    top, bottom = top + ((b - b.mean(1, keepdims=True)) ** 2).sum(), bottom + ((a - a.mean(1, keepdims=True)) ** 2).sum()
            rows.append(dict(level=int(level), band=band, share=top / bottom))
    return rows


if __name__ == '__main__':
    if sys.argv[1] == 'share':
        OUT.mkdir(parents=True, exist_ok=True)
        z = share()
        (OUT / 'share-2022.json').write_text(json.dumps(z, indent=1))
        for r in z:
            print(r)
    else:
        use = [int(v) for v in sys.argv[2:]] or list(range(17))
        pick = windtest.days(windtest.TEST)[::2] if sys.argv[1] == 'run' else windtest.days(windtest.FIT)[::4]
        jobs = [(k, b, d, 'measured' if sys.argv[1] == 'run' else 'tried') for d in pick for k in use for b in ('north', 'south')]
        with ProcessPoolExecutor(6) as pool:
            for k, _ in enumerate(pool.map(measure, jobs), 1):
                if k % 10 == 0:
                    print(k, 'of', len(jobs), flush=True)
