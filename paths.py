"""What an error of the wind map means on the ground: where does an air parcel go?

The wind of a height is rebuilt from n stations with the exact law and without it, as in `windtest.py` (same fields, same stations, same choice of the length scale). Parcels start inside
the sector and drift for twelve hours in the wind of that moment, once in the true wind and once in the rebuilt one. Measured: the distance between the two end points in kilometres,
and the error of the wind in metres per second.

python paths.py run | show
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import laws
import turning
import winds
import windtest

OUT = Path(__file__).with_name('results') / 'winds' / 'paths.json'
HOURS, STEP = 12, .5
RADIUS = 6371.                                                                      # kilometres
SIZES = windtest.SIZES


def rebuild(S, w, tr, to, part):
    """Wind at the places `to` from the readings at the places `tr`, by the prior with the largest evidence. part: 'closed' (exact law) or 'free'."""
    A = tuple(a[tr] for a in S)
    mean = w[tr].mean(0)
    Y = (w[tr] - mean).ravel()
    kernel = (lambda P, Q, v: laws.wind(P, Q, v)) if part == 'closed' else (lambda P, Q, v: laws.wind(P, Q, v) + laws.wind(P, Q, v, part='leak'))
    best = (-np.inf,)
    for v in windtest.LENGTHS:
        lam, U = np.linalg.eigh(kernel(A, A, v))
        ev, _, noise = turning.settings(lam, (U.T @ Y) ** 2)
        if ev > best[0]:
            best = (ev, v, U @ ((U.T @ Y) / (np.maximum(lam, 0) + noise)))
    return (kernel(to, A, best[1]) @ best[2]).reshape(-1, 2) + mean


def between(grid, lat0, lon0, step, lat, lon):
    """Bilinear value of a map (rows go south from lat0, columns east from lon0)"""
    r, c = np.clip((lat0 - lat) / step, 0, grid.shape[0] - 1.001), np.clip((lon - lon0) / step, 0, grid.shape[1] - 1.001)
    i, j = r.astype(int), c.astype(int)
    a, b = (r - i)[..., None], (c - j)[..., None]
    return (1 - a) * ((1 - b) * grid[i, j] + b * grid[i, j + 1]) + a * ((1 - b) * grid[i + 1, j] + b * grid[i + 1, j + 1])


def drift(grid, lat0, lon0, step, lat, lon, hours=HOURS):
    """Places of the parcels every half hour in a wind that stays as it is (fourth-order Runge-Kutta)."""
    def speed(p):
        w = between(grid, lat0, lon0, step, p[..., 0], p[..., 1])
        return np.stack([np.degrees(w[..., 1] * 3.6 / RADIUS), np.degrees(w[..., 0] * 3.6 / RADIUS / np.cos(np.radians(p[..., 0])))], -1)
    p = [np.stack([lat, lon], -1).astype(float)]
    for _ in range(round(hours / STEP)):
        q = p[-1]
        a = speed(q)
        b = speed(q + STEP / 2 * a)
        c = speed(q + STEP / 2 * b)
        p.append(q + STEP / 6 * (a + 2 * b + 2 * c + speed(q + STEP * c)))
    return np.array(p)


def apart(p, q):
    """Distance on the sphere in kilometres"""
    a, b = np.radians(p), np.radians(q)
    return 2 * RADIUS * np.arcsin(np.sqrt(np.sin((a[..., 0] - b[..., 0]) / 2) ** 2 + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin((a[..., 1] - b[..., 1]) / 2) ** 2))


def region(day, level, band, sector):
    """Rows and columns of the sector, and its wind (rows x columns x 2)"""
    i = np.flatnonzero((winds.LAT >= windtest.BANDS[band][0]) & (winds.LAT <= windtest.BANDS[band][1]))
    S, w = windtest.patch(day, level, band, sector)
    return S, w, w.reshape(len(i), -1, 2), winds.LAT[i][0]


def one(job):
    """One height, belt and day, three sectors: error of the wind at the 100 places of the test and distance of the end points, for every number of stations"""
    level, band, day = job
    rows = []
    for sector in windtest.SECTORS[::2]:
        S, w, true, top = region(day, level, band, sector)
        p = np.random.default_rng([level, *day, sector]).permutation(len(w))             # the stations of the test
        la, lo = (v.ravel() for v in np.meshgrid(np.arange(top - 10, top - 31, -5.), np.arange(sector + 15, sector + 44, 5.), indexing='ij'))
        end = drift(true, top, sector, 2.5, la, lo)[-1]
        for n in SIZES:
            tr, te = p[:n], p[n:n + 100]
            row = [n]
            for part in ('closed', 'free'):
                g = rebuild(S, w, tr, S, part)
                e = drift(g.reshape(true.shape), top, sector, 2.5, la, lo)[-1]
                row += [float(np.sqrt(((g[te] - w[te]) ** 2).sum(1).mean())), float(apart(e, end).mean())]
            rows.append(row + [sector])
    return dict(level=int(winds.LEVELS[level]), band=band, day=list(day), rows=rows)


def read():
    """-> {(height, belt): fields x sizes x (wind error with the law, path error with the law, the same two without it)}"""
    out = {}
    for z in json.loads(OUT.read_text()):
        r = np.array(z['rows'])
        out.setdefault((z['level'], z['band']), []).extend(r[r[:, 5] == s][:, 1:5] for s in np.unique(r[:, 5]))
    return {k: np.array(v) for k, v in out.items()}


def main(do='show'):
    if do == 'run':
        days = windtest.days(windtest.TEST)[::2]
        jobs = [(k, b, d) for d in days for k in range(17) for b in windtest.BANDS]
        with ProcessPoolExecutor(8) as pool:
            z = list(pool.map(one, jobs, chunksize=4))
        OUT.write_text(json.dumps(z))
    m = {k: v.mean(0) for k, v in read().items()}
    print('height belt | stations: wind error (m/s) law, free; end of a 12-hour path off by (km) law, free')
    for k in ((500, 'north'), (500, 'tropics'), (500, 'south'), (300, 'north'), (1000, 'north')):
        print(k, ' '.join(f'{n}: {a[0]:.1f}/{a[2]:.1f} {a[1]:.0f}/{a[3]:.0f};' for n, a in zip(SIZES, m[k])))
    a = np.array(list(m.values()))
    print('all cases, ratio law/free (geometric mean): wind', np.exp(np.log(a[:, :, 0] / a[:, :, 2]).mean(0)).round(2), 'paths', np.exp(np.log(a[:, :, 1] / a[:, :, 3]).mean(0)).round(2))


if __name__ == '__main__':
    main(*sys.argv[1:])
