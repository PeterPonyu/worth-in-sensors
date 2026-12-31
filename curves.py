"""Learning curves in a measured room: how does the error fall with the number of microphones, with and without physics?

python curves.py sound furnished            the spectra of all recordings at 40 frequencies, saved once
python curves.py run furnished [position]   random sets of microphones from 8 upwards, a fifth of all microphones is always held out
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / 'enclosed-source-rooms'), str(HERE / 'first-room')]
import fields  # noqa: E402

BANDS = {63: np.arange(49, 78, 4.), 125: np.arange(112, 141, 4.), 250: np.arange(236, 265, 4.), 500: np.arange(486, 515, 4.), 1000: np.arange(986, 1015, 4.)}
SIZES = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
DRAWS, WHOLE, FADE = 8, 1., .05
OUT = HERE / 'results/curves'


def sound(room):
    """Pressure of every recording at every frequency, with the start time and the window of the first room test."""
    import measure_corrected as first
    import rooms
    tx, rx, keep = rooms.positions(room)
    z = json.loads((HERE / f'enclosed-source-rooms/results/centre-{room}.json').read_text())
    hz, t0, a = np.concatenate(list(BANDS.values())), z['start_ms'] / 1e3, {}
    for c, i in keep.items():
        fs, H = first.load(rooms.ROOMS[room]['home'] / 'wav', i)
        P = []
        for h in H:
            t = np.arange(len(h)) / fs - t0
            w = np.where((t >= -.002) & (t < WHOLE - FADE), 1., np.where((t >= WHOLE - FADE) & (t < WHOLE), .5 + .5 * np.cos(np.pi * (t - WHOLE + FADE) / FADE), 0.))
            j = np.where(w > 0)[0]
            P.append((h[j] * w[j]) @ np.exp(2j * np.pi * np.outer(t[j], hz)))
        a |= {f'P{c}': np.array(P), f'R{c}': rx[i], f's{c}': tx[i, 4:].mean(0) + first.turn(tx[i[0], :4]) @ np.array(z['offset_m']), f'i{c}': i}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f'{room}.npz', hz=hz, positions=np.array(list(keep)), **a)


def job(what):
    room, c, band = what
    out = OUT / room / f'{c}-{band}.json'
    if out.exists():
        return out.stem
    import scan
    a = np.load(OUT / f'{room}.npz')
    hz = BANDS[band]
    P, R, s = a[f'P{c}'][:, np.isin(a['hz'], hz)], a[f'R{c}'], a[f's{c}']
    rng = np.random.default_rng(int(c) * 10000 + band)
    p = rng.permutation(len(R))
    test, rest = p[:len(R) // 5], p[len(R) // 5:]
    steps = (.4, .15, .05) if band <= 250 else (.2, .08, .04)
    find = (lambda R, Y, ks: scan.find(R, Y, ks, steps)[0]) if band <= 500 else None
    rows = []
    for n in (*[v for v in SIZES if v < len(rest)], len(rest)):
        for d in range(DRAWS if n < len(rest) else 1):
            tr = rng.choice(rest, n, False)
            size = np.sqrt((np.abs(P[tr]) ** 2).mean(0))
            Y, Z = P[tr] / size, P[test] / size
            for name, (ev, mean, z) in fields.predict(R[tr], R[test], Y, hz, s, find, both=n <= 128).items():
                rows.append(dict(n=n, draw=d, prior=name, error=float((np.abs(mean - Z) ** 2).sum() / (np.abs(Z) ** 2).sum()), evidence=float(ev), **{k: float(v) for k, v in z.items()}))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows))
    return out.stem


def main(do, room, *only):
    if do == 'sound':
        return sound(room)
    a = np.load(OUT / f'{room}.npz')
    jobs = [(room, int(c), b) for c in a['positions'] if not only or str(c) in only for b in BANDS]
    jobs.sort(key=lambda j: -len(a[f'R{j[1]}']))
    with ProcessPoolExecutor(8) as pool:
        for k, name in enumerate(pool.map(job, jobs), 1):
            print(name, k, 'of', len(jobs), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
