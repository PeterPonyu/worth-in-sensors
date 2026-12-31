"""How many days of maps does the calculation need? The turning point of neural networks from 25, 8, 3 or 1 day of the maps of 2022.

The five fitted numbers are replaced by the maps themselves (all sectors of a day). Kernel regression runs on them with (a) the smooth priors of the wind test
and (b) the network's own kernel. No network is trained and nothing measured in 2020, 2021 or 2023 enters the forecast; the networks' measured turning points are the reference.

python archive.py            forecast from the maps of 2022
python archive.py same       the same calculation on 2020, 2021 and 2023: how well could kernels imitate the networks at best?
python archive.py days=3     only three days of 2022, evenly spread: how much archive does the forecast need?
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import network_kernel as nk
from network_kernel import OUT, SIZES, laws, turning, windtest

DRAWS = 3
FEW = next((int(a[5:]) for a in sys.argv if a.startswith('days=')), None)


def maps(years, level, band):
    """All fields of the years, centred and with unit strength: values x fields."""
    out, days = [], windtest.days(years)
    for day in [days[i] for i in np.unique(np.linspace(0, len(days) - 1, FEW or len(days)).round().astype(int))]:
        for sector in range(0, 360, 60):
            _, w = windtest.patch(day, level, band, sector)
            w = w - w.mean(0)
            out.append((w / np.sqrt((w ** 2).mean())).ravel())
    return np.array(out).T


def errors(family, Y, tr, te):
    """Relative error of kernel regression for every field, each with the setting of the largest evidence."""
    m = np.stack([Y[tr[::2]].mean(0), Y[tr[1::2]].mean(0)])                                         # the mean wind at the stations, as the networks remove it
    A, T, best = Y[tr] - np.tile(m, (len(tr) // 2, 1)), Y[te] - np.tile(m, (len(te) // 2, 1)), None
    for K in family:
        lam, U = np.linalg.eigh(K[np.ix_(tr, tr)])
        lam, Z, G = np.maximum(lam, 0), U.T @ A, K[np.ix_(te, tr)] @ U
        size = lam.mean()
        for r in turning.NOISE * size:
            q = lam + r
            ev = -len(tr) / 2 * np.log((Z ** 2 / q[:, None]).mean(0)) - np.log(q).sum() / 2
            e = ((G @ (Z / q[:, None]) - T) ** 2).sum(0) / (T ** 2).sum(0)
            best = (ev, e) if best is None else (np.maximum(best[0], ev), np.where(ev > best[0], e, best[1]))
    return best[1].mean()


def case(job):
    level, band, K, years = job
    Y, (S, _) = maps(years, level, band), windtest.patch(windtest.days(windtest.FIT)[0], 0, band, 0)
    law, leak = windtest.kernels(S)
    fam = {'smooth priors': (law, [a + b for a, b in zip(law, leak)]), **{f'own kernel, {v}': tuple([K[f'{band}-{k}-{v}-{s}'] for s in (.5, 1.)] for k in ('exact', 'free')) for v in ('plain', 'even')}}
    N, out = len(S[0]), {}
    for name, two in fam.items():
        e = []
        for n in SIZES:
            p = [np.random.default_rng([n, r]).permutation(N) for r in range(DRAWS)]
            e.append(np.mean([[errors(f, Y, windtest.pairs(q[:n]), windtest.pairs(q[n:n + 100])) for f in two] for q in p], 0))
        e = np.array(e)
        out[name] = dict(turn=turning.crossing(SIZES, e[:, 0], e[:, 1]), exact=e[:, 0].tolist(), free=e[:, 1].tolist())
    return dict(level=int(windtest.winds.LEVELS[level]), band=band, fields=Y.shape[1], **out)


def show(R, words):
    import pandas as pd
    real = pd.read_csv(windtest.OUT / 'nets-2020-2021-2023-turns.csv').set_index(['level', 'band'])
    t = pd.DataFrame({k: {(r['level'], r['band']): r[k]['turn'] for r in R} for k in R[0] if isinstance(R[0][k], dict)})
    t['networks'], t['five numbers'] = real.exact, real.expected
    t = t.clip(SIZES[0], SIZES[-1])
    print(words, '| fields per case', {r['fields'] for r in R})
    for c in t.columns.drop('networks'):
        f = np.log2(t[c] / t.networks)
        print(f'  {c:18s} within a factor of two {np.mean(np.abs(f) <= 1):.2f} | rank {t[c].corr(t.networks, "spearman"):.2f} | median log2 {f.median():+.2f}')
    return t


if __name__ == '__main__':
    years = windtest.TEST if 'same' in sys.argv else windtest.FIT
    K = nk.kernels()
    jobs = [(k, b, {a: v for a, v in K.items() if a.startswith(b + '-')}, years) for k in range(17) for b in windtest.BANDS]
    with ProcessPoolExecutor(8) as pool:
        R = list(pool.map(case, jobs))
    name = f'archive-{"-".join(map(str, years))}' + (f'-days{FEW}' if FEW else '')
    (OUT / f'{name}.json').write_text(json.dumps(R))
    show(R, f'maps of {years}').to_csv(OUT / f'{name}.csv')
