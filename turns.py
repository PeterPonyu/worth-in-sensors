"""Rooms: the number of microphones from which exact physics is worse than a smooth prior, measured on every microphone and predicted from a small pilot.

Measured: five folds, so that every microphone is tested; six random orders of the others in each. Predicted: PILOT microphones give, without knowing the
loudspeaker, the place of the source, its share and the noise; the two learning curves then follow from covariances. No test value and no other microphone is used.

python turns.py furnished [positions]
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import fields
from curves import BANDS, OUT
from expect import expected

SIZES = (6, 8, 11, 16, 23, 32, 45, 64, 90, 128, 180, 256)
FOLDS, ORDERS, PILOT, PILOTS = 5, 6, 24, 3
STEPS = {63: (.4, .15, .05), 125: (.4, .15, .05), 250: (.4, .15, .05), 500: (.2, .08, .04)}


def job(what):
    import scan
    room, c, band = what
    out = OUT / f'{room}-turns' / f'{c}-{band}.json'
    if out.exists():
        return out.stem
    a = np.load(OUT / f'{room}.npz')
    hz = BANDS[band]
    P, R, ks = a[f'P{c}'][:, np.isin(a['hz'], hz)], a[f'R{c}'], fields.waves(hz)
    rng = np.random.default_rng([int(c), band])
    fold = rng.permutation(len(R)) % FOLDS
    sizes = [n for n in SIZES if n <= (fold > 0).sum()]
    rows = []
    for f in range(FOLDS):
        test, rest = np.flatnonzero(fold == f), np.flatnonzero(fold != f)
        for d in range(ORDERS):
            order = rng.permutation(rest)
            for n in sizes:
                tr = order[:n]
                size = np.sqrt((np.abs(P[tr]) ** 2).mean(0))
                Y, Z = P[tr] / size, P[test] / size
                D, T = fields.dist(R[tr], R[tr]), fields.dist(R[test], R[tr])
                for name, (ev, p, _) in (('closed', fields.fit_closed(D, T, Y, ks)), ('generic', fields.fit_generic(D, T, Y, ks))):
                    rows.append((n, f, d, name, float((np.abs(p - Z) ** 2).sum()), float((np.abs(Z) ** 2).sum()), float(ev)))
    guess = []
    for _ in range(PILOTS):
        use = rng.permutation(len(R))[:PILOT]
        Y, D = P[use] / np.sqrt((np.abs(P[use]) ** 2).mean(0)), fields.dist(R[use], R[use])
        s, gain, inside = scan.find(R[use], Y, ks, STEPS[band])
        _, _, z = fields.fit_source(D, D[:1], Y, ks, R[use], R[use[:1]], s)
        test, rest = np.flatnonzero(fold == 0), np.flatnonzero(fold != 0)
        curve = expected(R, s, ks, z['weight'], z['noise'], sizes, rest, test, 3, int(c))
        guess.append(dict(gain=gain, inside=inside, weight=z['weight'], noise=z['noise'], off=float(np.linalg.norm(s - a[f's{c}'])),
                          rows=[(r['n'], r['prior'], r['error']) for r in curve]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(position=int(c), band=band, microphones=len(R), measured=rows, guess=guess)))
    return out.stem


if __name__ == '__main__':
    room, only = sys.argv[1], sys.argv[2:]
    a = np.load(OUT / f'{room}.npz')
    jobs = sorted(((room, int(c), b) for c in a['positions'] if not only or str(c) in only for b in STEPS), key=lambda j: -len(a[f'R{j[1]}']))
    with ProcessPoolExecutor(8) as pool:
        for k, name in enumerate(pool.map(job, jobs), 1):
            print(name, k, 'of', len(jobs), flush=True)
