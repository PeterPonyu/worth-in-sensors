"""Rooms: what one found source adds when every microphone is used. Five folds; the source is searched for with 64 of the training microphones, nobody tells where it is.

python worth.py furnished
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import fields
from curves import BANDS, OUT
from turns import FOLDS, STEPS


def job(what):
    import scan
    room, c, band = what
    out = OUT / f'{room}-worth' / f'{c}-{band}.json'
    if out.exists():
        return out.stem
    a = np.load(OUT / f'{room}.npz')
    hz = BANDS[band]
    P, R, ks = a[f'P{c}'][:, np.isin(a['hz'], hz)], a[f'R{c}'], fields.waves(hz)
    rng = np.random.default_rng([int(c), band, 1])
    fold, total = rng.permutation(len(R)) % FOLDS, {}
    for f in range(FOLDS):
        test, tr = np.flatnonzero(fold == f), rng.permutation(np.flatnonzero(fold != f))
        size = np.sqrt((np.abs(P[tr]) ** 2).mean(0))
        Y, Z, D, T = P[tr] / size, P[test] / size, fields.dist(R[tr], R[tr]), fields.dist(R[test], R[tr])
        s = scan.find(R[tr[:64]], Y[:64], ks, STEPS[band])[0]
        for name, (_, p, _) in dict(closed=fields.fit_closed(D, T, Y, ks), generic=fields.fit_generic(D, T, Y, ks), found=fields.fit_source(D, T, Y, ks, R[tr], R[test], s)).items():
            total[name] = total.get(name, 0.) + float((np.abs(p - Z) ** 2).sum())
        total['energy'] = total.get('energy', 0.) + float((np.abs(Z) ** 2).sum())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(position=int(c), band=band, microphones=len(R), **total)))
    return out.stem


if __name__ == '__main__':
    room, only = sys.argv[1], sys.argv[2:]
    a = np.load(OUT / f'{room}.npz')
    jobs = sorted(((room, int(c), b) for c in a['positions'] if not only or str(c) in only for b in STEPS), key=lambda j: -len(a[f'R{j[1]}']))
    with ProcessPoolExecutor(8) as pool:
        for k, name in enumerate(pool.map(job, jobs), 1):
            print(name, k, 'of', len(jobs), flush=True)
