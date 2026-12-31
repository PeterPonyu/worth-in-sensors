"""The map: for wind on a sphere and a leak of a given share, where exact physics starts to hurt and where the leak shows.   python map.py"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import laws
import turning

SIZES = (4, 6, 9, 13, 19, 28, 40, 60, 90, 130, 190, 280)
LENGTHS = (.35, .5, .7, 1., 1.4, 2.)
NEED = 3.1                          # nats: a likelihood-ratio test at 5 % then finds the leak in about 80 % of cases


def job(p):
    share, length, noise, seed = p
    rng = np.random.default_rng(seed)
    m = max(SIZES) + 100
    lat, lon = np.degrees(np.arcsin(rng.uniform(np.sin(np.radians(30)), np.sin(np.radians(70)), m))), rng.uniform(0, 50, m)
    S = laws.sphere(lat, lon)
    law = {v: laws.wind(S, S, v) for v in LENGTHS}
    leak = {v: laws.wind(S, S, v, part='leak') for v in LENGTHS}
    C = (1 - share) * laws.wind(S, S, length) + share * laws.wind(S, S, length, part='leak') + noise * np.eye(2 * m)
    te, out = np.arange(2 * max(SIZES), 2 * m), []
    for n in SIZES:
        tr = np.arange(2 * n)
        a = turning.expect(list(law.values()), C, tr, te)
        b = turning.expect([law[v] + leak[v] for v in LENGTHS], C, tr, te)
        lam = np.linalg.eigvalsh(C[np.ix_(tr, tr)])
        out.append(dict(n=n, closed=a[1], free=b[1], gain=float(-.5 * np.log(lam).sum() - a[0])))
    return dict(share=share, length=length, noise=noise, seed=seed, rows=out)


if __name__ == '__main__':
    P = [(s, v, e, k) for s in (.003, .01, .03, .1, .3) for v in (.7, 1.4) for e in (.001, .01, .1) for k in range(2)]
    with ProcessPoolExecutor(8) as pool:
        out = list(pool.map(job, P))
    Path(__file__).with_name('results').joinpath('map-wind.json').write_text(json.dumps(out))
    print('share length noise | noticed from | exact physics hurts from | errors with 4, 19, 60, 280 stations')
    for s in (.003, .01, .03, .1, .3):
        for v in (.7, 1.4):
            for e in (.001, .01, .1):
                z = [r for r in out if (r['share'], r['length'], r['noise']) == (s, v, e)]
                a, b = (np.mean([[q[k] for q in r['rows']] for r in z], 0) for k in ('closed', 'free'))
                g = np.mean([[q['gain'] for q in r['rows']] for r in z], 0)
                seen = np.exp(np.interp(np.log(NEED), np.log(np.maximum(g, 1e-9)), np.log(SIZES))) if g[-1] > NEED else np.inf
                print(f'{s:5g} {v:4g} {e:6g} | {seen:6.1f} | {turning.crossing(SIZES, a, b):7.1f} | closed {a[0]:.2f} {a[4]:.2f} {a[7]:.3f} {a[-1]:.3f}   free {b[0]:.2f} {b[4]:.2f} {b[7]:.3f} {b[-1]:.3f}')
    sys.stdout.flush()
