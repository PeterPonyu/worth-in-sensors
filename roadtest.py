"""Traffic on two freeway sections with a ramp in the middle: the usual test case of physics-informed traffic estimation.

Law: vehicles neither join nor leave, so flow and density follow from one cumulative count. Leak: the ramps.
Sensors are random cells of 100 ft x 10 s that report flow and density (Edie's definitions); other cells are predicted.

python roadtest.py show us-101           where vehicles join and leave
python roadtest.py run us-101            learning curves, with and without the law, and with one ramp whose place is not known
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import laws
import roads
import turning

OUT = Path(__file__).with_name('results') / 'roads'
DX, DT, FOOT = 100, 10, .3048
SIZES = (6, 9, 13, 19, 28, 40, 60, 90, 130, 190, 280, 400)
LENGTHS, STRETCH = (30., 60., 120., 240., 480.), (3., 6., 12.)
WEIGHTS, MINUTES = (.1, .3, 1., 3.), 300.
WINDOW = 600                                                                                # seconds


def vehicles(site):
    t = pd.concat([pd.read_csv(p) for p in sorted((roads.HOME / site).glob('?-*.csv')) if p.stat().st_size > 100], ignore_index=True).drop_duplicates()
    t['s'] = t.global_time // 1000
    t = t.sort_values(['s', 'lane_id', 'local_y'])
    t = t[~(t.groupby(['s', 'lane_id']).local_y.diff() < 4)]                                 # the same vehicle under two numbers where two recordings overlap
    t['s'] -= t.s.min()
    return t


def fields(t, lanes, x0, x1):
    """Flow in vehicles per second and density in vehicles per metre. -> arrays time x distance, cell centres (metres, seconds)"""
    t = t[t.lane_id.isin(lanes) & (t.local_y >= x0) & (t.local_y < x1)]
    i, j = (t.s // DT).to_numpy(), ((t.local_y - x0) // DX).to_numpy(int)
    shape = int(i.max()) + 1, (x1 - x0) // DX
    area = DX * FOOT * DT
    k, q = np.zeros(shape), np.zeros(shape)
    np.add.at(k, (i, j), 1 / area)
    np.add.at(q, (i, j), t.v_vel.to_numpy() * FOOT / area)
    return q, k, (x0 + DX * (np.arange(shape[1]) + .5)) * FOOT, DT * (np.arange(shape[0]) + .5)


SITES = {'us-101': dict(lanes=(1, 2, 3, 4, 5), x0=100, x1=2100), 'i-80': dict(lanes=(1, 2, 3, 4, 5, 6), x0=100, x1=1600)}


def windows(site):
    q, k, x, s = fields(vehicles(site), **SITES[site])
    n = WINDOW // DT
    busy = np.flatnonzero(k.sum(1) > .5 * np.median(k.sum(1)))
    for a in range(busy[0] + 6, busy[-1] - 6 - n + 1, n):
        X = np.stack(np.meshgrid(x, s[a:a + n]), -1).reshape(-1, 2)
        yield a, X, np.stack([q[a:a + n], k[a:a + n]], -1).reshape(-1, 2)


def job(p):
    site, a, X, F, draw = p
    rng, rows = np.random.default_rng([a, draw]), []
    order = rng.permutation(len(X))
    for n in SIZES:
        tr, te = order[:n], order[-300:]
        use = np.concatenate([tr, te])
        i, o = np.arange(2 * n), np.arange(2 * n, 2 * (n + len(te)))
        mean, Z = F[tr].mean(0), X[use]
        best = {}
        for c in STRETCH:
            Y = ((F[use] - mean) / [c, 1.]).ravel()[:, None]
            law = [laws.road(Z, Z, v, c) for v in LENGTHS]
            free = [K + laws.road(Z, Z, v, c, part='leak') for K, v in zip(law, LENGTHS)]
            back = -n * np.log(c)                                                            # the flow was divided by c: change of variables in the likelihood
            for name, family in (('closed', law), ('free', free)):
                ev, f, z = turning.predict(family, Y, i, o)
                if name not in best or ev + back > best[name][0]:
                    best[name] = (ev + back, f.reshape(-1, 2) * [c, 1.] + mean, dict(c=c, length=LENGTHS[z['setting']]), z['noise'])
        z = best['closed'][2]
        c, K = z['c'], laws.road(Z, Z, z['length'], z['c'])
        Y = ((F[use] - mean) / [c, 1.]).ravel()[:, None]
        for x in np.arange(100, 2100, 100) * FOOT + 1:
            if not (Z[:n, 0] < x).any() or not (Z[:n, 0] > x).any():
                continue
            ev, f, w = turning.predict([K + w * laws.ramp(Z, Z, x, MINUTES, 1.) for w in WEIGHTS], Y, i, o)
            if 'found ramp' not in best or ev - n * np.log(c) > best['found ramp'][0]:
                best['found ramp'] = (ev - n * np.log(c), f.reshape(-1, 2) * [c, 1.] + mean, dict(place=x / FOOT, weight=WEIGHTS[w['setting']]), w['noise'])
        T, size = F[te], F.var(0)
        for name, (ev, f, z, noise) in best.items():
            e = ((f - T) ** 2).mean(0) / size
            rows.append(dict(window=int(a), draw=draw, n=n, prior=name, flow=float(e[0]), density=float(e[1]), error=float(e.mean()), evidence=float(ev), noise=float(noise), **z))
    return rows


def main(do, site):
    if do == 'show':
        t = vehicles(site)
        for lane, g in t.groupby('lane_id'):
            print(f'lane {lane}: {g.vehicle_id.nunique()} vehicles between {g.local_y.min():.0f} and {g.local_y.max():.0f} ft')
        q, k, x, s = fields(t, **SITES[site])
        m = k.sum(1) > .5 * np.median(k.sum(1))
        print('mean flow by distance (vehicles per hour):', (3600 * q[m].mean(0)).round(0).astype(int).tolist())
        print('spread of flow and density over cells:', q[m].std().round(3), k[m].std().round(4), 'means', q[m].mean().round(3), k[m].mean().round(4))
        return
    jobs = [(site, a, X, F, d) for a, X, F in windows(site) for d in range(4)]
    with ProcessPoolExecutor(8) as pool:
        rows = [r for part in pool.map(job, jobs) for r in part]
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / f'{site}.csv', index=False)
    print(t.groupby(['n', 'prior'])[['error', 'flow', 'density']].mean().unstack().round(3).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:])
