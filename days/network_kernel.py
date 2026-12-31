"""The kernel of the untrained network, with and without the law, and the turning point that it gives.

The kernel says how the output at one place moves when training changes the output at another (neural tangent kernel at the start, averaged over 32 random starts).
`plain`: every weight moves by its gradient. `even`: every layer moves equally far, closer to what Adam does. Nothing measured enters; the truth is the covariance fitted on 2022.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import laws, turning, windtest                                                                      # noqa: E401,E402

OUT, SIZES, STARTS = Path(__file__).with_name('results'), (8, 12, 18, 27, 40, 60, 90, 135), 32


def kernels():
    import torch
    from torch.func import jacrev, vmap
    import nets
    out = {}
    for band in windtest.BANDS:
        S, _ = windtest.patch(windtest.days(windtest.FIT)[0], 0, band, 0)
        x, c = nets.flat(S)
        X, d = torch.tensor(x - x.mean(0), dtype=torch.float32, device=nets.GPU), np.repeat(c, 2)
        for kind in ('exact', 'free'):
            for scale in nets.SCALES:
                K = {'plain': 0., 'even': 0.}
                for seed in range(STARTS):
                    gen = torch.Generator(nets.GPU).manual_seed(seed)
                    B = torch.randn(1, 2, nets.FEATURES, device=nets.GPU, generator=gen) * scale
                    w = nets.start(1, 1 if kind == 'exact' else 2, gen)
                    J = vmap(jacrev(lambda w, p: nets.wind(kind, w, B, p[None, None])[0][0, 0]), (None, 0))(w, X)
                    for j in J:
                        j = j.reshape(2 * len(X), -1)
                        G = (j @ j.T).double()
                        K['plain'] = K['plain'] + G / STARTS
                        K['even'] = K['even'] + G / (j.double() ** 2).mean().sqrt() / STARTS
                for v, G in K.items():
                    G = G.cpu().numpy() / np.outer(d, d)                                             # the networks learn wind times the cosine of the latitude
                    out[f'{band}-{kind}-{v}-{scale}'] = G / np.trace(G) * len(G)
    return out


def case(job):
    z, K = job
    S, _ = windtest.patch(windtest.days(windtest.FIT)[0], 0, z['band'], 0)
    N = len(S[0])
    C = (1 - z['share']) * laws.wind(S, S, z['length'], z['shape']) + z['share'] * laws.wind(S, S, z['leak_length'], z['shape'], part='leak') + z['noise'] * np.eye(2 * N)
    rows = {}
    for v in ('plain', 'even'):
        fam = {k: [K[f'{z["band"]}-{k}-{v}-{s}'] for s in (.5, 1.)] for k in ('exact', 'free')}
        e = {k: [] for k in fam}
        for n in SIZES:
            q = []
            for r in range(3):
                p = np.random.default_rng([n, r]).permutation(N)
                tr, te = windtest.pairs(p[:n]), windtest.pairs(p[n:n + 100])
                q.append([turning.expect(fam[k], C, tr, te)[1] for k in ('exact', 'free')])
            for k, a in zip(('exact', 'free'), np.mean(q, 0)):
                e[k].append(a)
        rows[v] = dict(turn=turning.crossing(SIZES, e['exact'], e['free']), **e)
    return dict(level=z['level'], band=z['band'], **rows)


def show():
    import pandas as pd
    R = json.loads((OUT / 'network-kernel.json').read_text())
    real = pd.read_csv(windtest.OUT / 'nets-2020-2021-2023-turns.csv').set_index(['level', 'band'])
    t = real[['exact', 'expected']].copy()
    for v in ('plain', 'even'):
        t[v] = pd.Series({(r['level'], r['band']): r[v]['turn'] for r in R})
    t = t.clip(SIZES[0], SIZES[-1])
    for c, words in (('expected', 'Gaussian prior'), ('plain', 'own kernel, plain'), ('even', 'own kernel, even')):
        f = np.log2(t[c] / t.exact)
        print(f'{words:18s} within a factor of two {np.mean(np.abs(f) <= 1):.2f} | rank {t[c].corr(t.exact, "spearman"):.2f} | median log2 {f.median():+.2f}')
    print(t.round(0).to_string())


if __name__ == '__main__':
    if sys.argv[1:] != ['show']:
        OUT.mkdir(exist_ok=True)
        K = kernels()
        fitted = json.loads((windtest.OUT / 'fitted.json').read_text())
        with ProcessPoolExecutor(8) as pool:
            R = list(pool.map(case, [(z, {k: v for k, v in K.items() if k.startswith(z['band'] + '-')}) for z in fitted]))
        (OUT / 'network-kernel.json').write_text(json.dumps(R))
    show()
