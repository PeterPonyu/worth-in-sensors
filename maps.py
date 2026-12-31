"""From how many stations on does a law built into a network cost more than it gives? Read off the maps of an earlier year. No network is trained.

1. The kernel of a network says how its value at one place moves when training changes it at another: the average over 32 random starts, nothing learned.
2. Kernel regression with it runs on all 150 fields of 2022, for 8 to 135 stations, with the law built in and without it.
3. The number of stations at which the two curves of errors cross is the forecast.

python maps.py small        -> results/winds/maps-small.json     two hidden layers, 96 units, 48 waves
python maps.py large        -> results/winds/maps-large.json     three hidden layers, 256 units, 128 waves
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.func import jacrev, vmap

import nets
import nets_years
import turning
import windtest

SIZES, STARTS, DRAWS, CORES = (8, 12, 18, 27, 40, 60, 90, 135), 32, 3, 8


def kernel(s, kind, band, scale, starts=STARTS):
    """Covariance of the wind between all places of a belt, as this kind of network sees it. Every weight counts with its gradient."""
    S, _ = windtest.patch(windtest.days(windtest.FIT)[0], 0, band, 0)
    x, c = nets.flat(S)
    X, d, K = torch.tensor(x - x.mean(0), dtype=torch.float32, device=nets.GPU), np.repeat(c, 2), 0.
    for seed in range(starts):
        gen = torch.Generator(nets.GPU).manual_seed(seed)
        B = torch.randn(1, 2, s['waves'], device=nets.GPU, generator=gen) * scale
        w = nets_years.start(s, 1, 1 if kind == 'exact' else 2, gen)
        for j in vmap(jacrev(lambda w, p: nets_years.wind(kind, w, B, p[None, None])[0, 0]), (None, 0))(w, X):
            j = j.reshape(2 * len(X), -1)
            K = K + (j @ j.T).double() / starts
    K = K.cpu().numpy() / np.outer(d, d)                                                              # the networks learn the wind times the cosine of the latitude
    return K / np.trace(K) * len(K)


def fields(years, level, band):
    """All fields of the years, centred and with unit strength: values x fields"""
    out = []
    for day in windtest.days(years):
        for sector in windtest.SECTORS:
            _, w = windtest.patch(day, level, band, sector)
            w = w - w.mean(0)
            out.append((w / np.sqrt((w ** 2).mean())).ravel())
    return np.array(out).T


def errors(family, Y, tr, te):
    """Relative error of kernel regression for every field, each with the setting of the largest evidence"""
    m = np.stack([Y[tr[::2]].mean(0), Y[tr[1::2]].mean(0)])                                           # the mean wind at the stations, as the networks remove it
    A, T, best = Y[tr] - np.tile(m, (len(tr) // 2, 1)), Y[te] - np.tile(m, (len(te) // 2, 1)), None
    for K in family:
        lam, U = np.linalg.eigh(K[np.ix_(tr, tr)])
        lam, Z, G = np.maximum(lam, 0), U.T @ A, K[np.ix_(te, tr)] @ U
        for r in turning.NOISE * lam.mean():
            q = lam + r
            ev = -len(tr) / 2 * np.log((Z ** 2 / q[:, None]).mean(0)) - np.log(q).sum() / 2
            e = ((G @ (Z / q[:, None]) - T) ** 2).sum(0) / (T ** 2).sum(0)
            best = (ev, e) if best is None else (np.maximum(best[0], ev), np.where(ev > best[0], e, best[1]))
    return best[1].mean()


def case(job):
    level, band, own = job
    Y, (S, _) = fields(windtest.FIT, level, band), windtest.patch(windtest.days(windtest.FIT)[0], 0, band, 0)
    law, leak = windtest.kernels(S)
    out = dict(level=int(windtest.winds.LEVELS[level]), band=band, fields=Y.shape[1])
    for name, two in (('own kernel', own), ('smooth priors', (law, [a + b for a, b in zip(law, leak)]))):
        e = []
        for n in SIZES:
            p = [np.random.default_rng([n, r]).permutation(len(Y) // 2) for r in range(DRAWS)]
            e.append(np.mean([[errors(f, Y, windtest.pairs(q[:n]), windtest.pairs(q[n:n + 100])) for f in two] for q in p], 0))
        e = np.array(e)
        out[name] = dict(turn=turning.crossing(SIZES, e[:, 0], e[:, 1]), exact=e[:, 0].tolist(), free=e[:, 1].tolist())
    return out


def main(shape, cells=nets_years.CELLS, starts=STARTS, out=windtest.OUT):
    s = nets_years.SHAPES[shape]
    own = {b: tuple([kernel(s, k, b, v, starts) for v in nets.SCALES] for k in ('exact', 'free')) for b in {b for _, b in cells}}
    with ProcessPoolExecutor(CORES) as pool:
        R = list(pool.map(case, [(k, b, own[b]) for k, b in cells]))
    (out / ('maps-%s.json' % shape)).write_text(json.dumps(dict(shape=shape, sizes=SIZES, years=windtest.FIT, starts=starts, cases=R)))
    for r in R:
        print('%5d %-8s forecast %6.1f stations, smooth priors %6.1f' % (r['level'], r['band'], r['own kernel']['turn'], r['smooth priors']['turn']))


if __name__ == '__main__':
    main(sys.argv[1])
