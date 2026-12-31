"""The learning curves that theory expects, from a pilot of a few microphones.

If the sound is an echo field plus one source, with a known share of the source and of the noise, the mean error of any linear prediction follows from
covariances alone. So does the evidence a prior can expect, and with it the settings it would choose. Where the curves of `closed` and `generic` cross is
the number of microphones at which exact physics stops paying.

python expect.py furnished [pilot]     pilot: share and noise from that many microphones (default: all of them)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import fields
from curves import BANDS, DRAWS, OUT, SIZES


def truth(R, s, ks, w, noise):
    """Covariance between all places, per frequency: echoes, the source, and noise on the diagonal. Mean energy one."""
    D, out = fields.dist(R, R), []
    for k in ks:
        g = fields.point(R, s, k)
        g = g / np.sqrt((np.abs(g) ** 2).mean())
        C = (fields.closed(D, k) + w * np.outer(g, g.conj())) / (1 + w)
        out.append(C + noise * np.eye(len(R)))
    return out


def curve(K, Kt, C, tr, te):
    """K, Kt, C: one per frequency. -> best expected evidence per value, expected error with those settings"""
    n, F = len(tr), len(C)
    E = [np.linalg.eigh(k) for k in K] if len(K) == F else [np.linalg.eigh(K[0])] * F
    lam = np.array([np.maximum(e, 0) for e, _ in E])
    Y2 = np.array([np.einsum('ij,ij->j', U, (C[f][np.ix_(tr, tr)] @ U)).real for f, (_, U) in enumerate(E)])
    ev, amp, noise = fields.best_noise(lam, np.maximum(Y2, 1e-12))
    top = bottom = 0.
    for f in range(F):
        B = np.linalg.solve(K[f % len(K)] + noise * np.eye(n), Kt[f % len(K)].T).T
        c = C[f]
        e = np.diag(c)[te].real - 2 * np.einsum('ij,ji->i', B, c[np.ix_(tr, te)]).real + np.einsum('ij,jk,ik->i', B, c[np.ix_(tr, tr)], B).real
        top, bottom = top + e.sum(), bottom + np.diag(c)[te].real.sum()
    return ev / (n * F), top / bottom


def expected(R, s, ks, w, noise, sizes, rest, test, draws, seed):
    C, rng, rows = truth(R, s, ks, w, noise), np.random.default_rng(seed), []
    D = fields.dist(R, R)
    for n in sizes:
        for _ in range(draws if n < len(rest) else 1):
            tr = rng.choice(rest, n, False)
            a, b = np.ix_(tr, tr), np.ix_(test, tr)
            ev, err = curve([fields.closed(D[a], k) for k in ks], [fields.closed(D[b], k) for k in ks], C, tr, test)
            rows.append(dict(n=n, prior='closed', error=err, evidence=ev))
            best = max((curve([fields.smooth(D[a], v)], [fields.smooth(D[b], v)], C, tr, test) for v in fields.LENGTH), key=lambda r: r[0])
            rows.append(dict(n=n, prior='generic', error=best[1], evidence=best[0]))
    return rows


def job(what):
    room, c, band, pilot = what
    a = np.load(OUT / f'{room}.npz')
    hz = BANDS[band]
    ks, P, R, s = fields.waves(hz), a[f'P{c}'][:, np.isin(a['hz'], hz)], a[f'R{c}'], a[f's{c}']
    p = np.random.default_rng(int(c) * 10000 + band).permutation(len(R))                # the same split as in curves.py
    test, rest = p[:len(R) // 5], p[len(R) // 5:]
    use = rest[:pilot] if pilot else rest
    D = fields.dist(R[use], R[use])
    _, _, z = fields.fit_source(D, D[:1], P[use] / np.sqrt((np.abs(P[use]) ** 2).mean(0)), ks, R[use], R[use[:1]], s)
    sizes = [n for n in SIZES if n < len(rest)] + [len(rest)]
    rows = expected(R, s, ks, z['weight'], z['noise'], sizes, rest, test, 4, int(c))
    return dict(position=int(c), band=band, weight=z['weight'], noise=z['noise'], pilot=pilot, rows=rows)


def main(room, pilot=0):
    a = np.load(OUT / f'{room}.npz')
    jobs = [(room, int(c), b, int(pilot)) for c in a['positions'] for b in BANDS]
    with ProcessPoolExecutor(8) as pool:
        out = list(pool.map(job, jobs))
    (OUT / f'{room}-expected-{pilot or "all"}.json').write_text(json.dumps(out))


if __name__ == '__main__':
    main(*sys.argv[1:])
