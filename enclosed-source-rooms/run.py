"""One room, start to finish: sound at 112 to 140 Hz, predicted at microphones that were held out, by three priors.

python run.py centre furnished                      where the sound really comes from (fitted to arrival times only)
python run.py all    furnished|empty|sim-empty ...  every position, eight at a time; finished ones are skipped
python run.py score  furnished|empty|sim-empty ...  the tables and the rule

Priors: exact physics (solutions without a source), generic (smooth fields), physics + source (exact physics and one point source at the
loudspeaker), physics + found source (the same, but the position comes from scan.py and the training microphones alone).
The priors and the signal processing are those of the first room test, imported unchanged. sim-ROOM uses the room's real positions and made-up echoes.
"""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'first-room')]
import measure_corrected as first  # noqa: E402
import rooms  # noqa: E402
import scan  # noqa: E402
from t2 import ELL, _predict, _search, boot, dist  # noqa: E402

FREQS, SPEED, PRIORS, FOUND = first.FREQS, 343., ('exact physics', 'generic', 'physics + source'), 'physics + found source'
WAVES = 2 * np.pi * np.array(FREQS) / SPEED
GAP, LEAST, ANGLES = .15, 24, np.radians(np.arange(0, 360, 60))
RESULTS = HERE / 'results'


def fit(R, P, train, test, s):
    """Every frequency on its own. -> per prior: squared error, energy, how many of the test values lie in the 95 % interval, fitted noise, count."""
    out, m = {n: np.zeros(4) for n in PRIORS}, len(train)
    D, r = dist(R, R), np.linalg.norm(R - s, axis=1)
    smooth = [np.exp(-D ** 2 / (2 * v * v)) for v in ELL]
    parts = [np.linalg.eigh(K[np.ix_(train, train)]) for K in smooth]
    one = np.ones(len(test))
    for b, hz in enumerate(FREQS):
        k, y = 2 * np.pi * hz / SPEED, P[train, b]
        K0, g = np.sinc(k * D / np.pi), np.exp(1j * k * r) / r
        g = g / math.sqrt((np.abs(g[train]) ** 2).mean())
        lam, U = np.linalg.eigh(K0[np.ix_(train, train)])
        lam, made = np.maximum(lam, 0), {}
        _, q, e, _ = _search(lam, np.abs(U.T @ y) ** 2, m)
        made['exact physics'] = (*_predict(K0[np.ix_(train, train)], K0[np.ix_(test, train)], one, y, q, e), q * e)
        c = [_search(np.maximum(v, 0), np.abs(V.T @ y) ** 2, m) for v, V in parts]
        j = int(np.argmax([z[0] for z in c]))
        _, q, e, _ = c[j]
        made['generic'] = (*_predict(smooth[j][np.ix_(train, train)], smooth[j][np.ix_(test, train)], one, y, q, e), q * e)
        gt, yt = U.T @ g[train], U.T @ y
        _, q, e, w = _search(lam, np.abs(yt) ** 2, m, np.abs(gt) ** 2, gt.conj() * yt)
        K = (K0 + w * np.outer(g, g.conj())) / (1 + w)
        made['physics + source'] = (*_predict(K[np.ix_(train, train)], K[np.ix_(test, train)], (1 + w * np.abs(g[test]) ** 2) / (1 + w), y, q, e), q * e)
        for n, (mean, v, noise) in made.items():
            e2 = np.abs(mean - P[test, b]) ** 2
            out[n] += e2.sum(), (np.abs(P[test, b]) ** 2).sum(), (e2 <= -math.log(.05) * (v + noise)).sum(), noise * len(test)
    return out


def summary(parts, count):
    """Sums over the held-out groups -> error in dB, coverage and fitted noise in per cent."""
    t = {n: sum(p[n] for p in parts) for n in parts[0]}
    return {n: dict(error=10 * math.log10(v[0] / v[1]), covers=100 * v[2] / count, noise=100 * v[3] / v[1]) for n, v in t.items()}


def held_out(R, P, s, groups, enclosed=False):
    """Leave one group of microphones out at a time. `enclosed`: only where the loudspeaker still stands among the rest, and with a source search."""
    parts, count = [], 0
    for g in np.unique(groups):
        train, test = np.where(groups != g)[0], np.where(groups == g)[0]
        if len(train) >= LEAST and (not enclosed or rooms.inside(R[train], s)):
            parts.append(fit(R, P, train, test, s))
            if enclosed:
                parts[-1][FOUND] = fit(R, P, train, test, scan.find(R[train], P[train], WAVES)[0])['physics + source']
            count += len(test) * len(FREQS)
    return (summary(parts, count) if parts else None), len(parts)


def fitted_noise(R, P, s):
    """Noise, in per cent of the energy, that each prior needs for all the microphones it is given."""
    i = np.arange(len(R))
    return {n: 100 * v[3] / v[1] for n, v in fit(R, P, i, i, s).items()}


def warnings(R, P, s):
    """Everything a user could look at, for one set of microphones. `off`: how far the found source is from the loudspeaker, in metres."""
    x, gain, among = scan.find(R, P, WAVES)
    return dict(noise=fitted_noise(R, P, s), gain=gain, among=among, off=float(np.linalg.norm(x - s)))


def sides(R, P, s, seed):
    """The same number of microphones on both sides of the loudspeaker, and on one side only: what would a user see?"""
    X, rng, out = R - s, np.random.default_rng(seed), []
    for a in ANGLES:                                                          # y points up, so the dividing planes are vertical
        h = X @ np.array([np.cos(a), 0, np.sin(a)])
        near, far = np.where(h >= GAP)[0], np.where(h <= -GAP)[0]
        n = len(near)
        if n < LEAST or len(far) < n // 2:
            continue
        for _ in range(20):
            both = np.concatenate([rng.choice(near, n - n // 2, False), rng.choice(far, n // 2, False)])
            if rooms.inside(X[both], np.zeros(3)):
                out.append(dict(microphones=n, enclosed=warnings(R[both], P[both], s), one_side=warnings(R[near], P[near], s)))
                break
    return out


def simulated(R, s, box, seed, echo=.8, noise=1e-3):
    """Echoes in a shoebox room (image sources), microphones off by 0.5 dB, a little noise."""
    lo, hi = box
    L, n, rng = hi - lo, np.arange(-6, 7), np.random.default_rng(seed)
    G, P = np.array(np.meshgrid(n, n, n, indexing='ij')).reshape(3, -1).T, np.zeros((len(R), len(FREQS)), complex)
    for u in np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T:
        size = echo ** (np.abs(G - u) + np.abs(G)).sum(1)
        m = size > 1e-3
        d = dist(R, (lo + (1 - 2 * u) * (s - lo) + 2 * G * L)[m])
        for b, f in enumerate(FREQS):
            P[:, b] += (size[m] / d * np.exp(2j * np.pi * f / SPEED * d)).sum(1)
    P = P * 10 ** (rng.normal(0, .5, (len(R), 1)) / 20)
    return P + math.sqrt((np.abs(P) ** 2).mean() * noise / 2) * (rng.normal(size=P.shape) + 1j * rng.normal(size=P.shape)), 100 * noise


def recorded(room, ids, R, s, start):
    """-> pressure at every microphone, background noise in per cent of the energy, misfit of the arrival times in ms."""
    fs, H = first.load(rooms.ROOMS[room]['home'] / 'wav', ids)
    late = np.array([first.arrival(h, fs) for h in H]) - np.linalg.norm(R - s, axis=1) / SPEED - start
    P = np.array([first.spectrum(h, fs, start, first.WHOLE, first.FADE) for h in H])
    tail = np.array([first.spectrum(h, fs, start + first.TAIL, first.LAST, first.FADE) for h in H])
    scale = (first.WHOLE - .625 * first.FADE) / (first.LAST - .625 * first.FADE)
    return P, 100 * float((np.abs(tail) ** 2).sum() / (np.abs(P) ** 2).sum()) * scale, 1e3 * float(np.median(np.abs(late)) * 1.4826)


def position(job):
    what, c = job
    path = RESULTS / what / f'{c}.json'
    if path.exists():
        return c
    made_up, room = what.startswith('sim-'), what.removeprefix('sim-')
    tx, rx, keep = rooms.positions(room)
    i = keep[c]
    R, s = rx[i], tx[i, 4:].mean(0)
    if made_up:
        every = np.vstack([rx, tx[:, 4:]])
        P, background = simulated(R, s, (every.min(0) - .35, every.max(0) + .35), int(c))
        misfit = 0.
    else:
        z = json.loads((RESULTS / f'centre-{room}.json').read_text())
        s = s + first.turn(tx[i[0], :4]) @ np.array(z['offset_m'])
        P, background, misfit = recorded(room, i, R, s, z['start_ms'] / 1e3)
    P = P / np.sqrt((np.abs(P) ** 2).mean(0))
    placed, used = held_out(R, P, s, i // rooms.PLACED, enclosed=True)
    single, _ = held_out(R, P, s, np.random.default_rng(0).permutation(len(i)) % 5)
    out = dict(position=int(c), microphones=len(i), placements=len(np.unique(i // rooms.PLACED)), placements_used=used, background=background, misfit_ms=misfit,
               placements_held_out=placed, single_held_out=single, sides=sides(R, P, s, int(c)))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(out))
    tmp.rename(path)
    return c


def centre(room):
    """A fixed offset in the loudspeaker's own frame and one start time, for all positions of a room."""
    tx, rx, keep = rooms.positions(room)
    z = first.fit(rooms.ROOMS[room]['home'] / 'wav', tx, rx, keep)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f'centre-{room}.json').write_text(json.dumps(z, indent=1))
    print(f'{room}: sound comes from {np.linalg.norm(z["offset_m"]):.2f} m beside the listed point, start {z["start_ms"]:.2f} ms; '
          f'odd and even positions give {z["odd_positions"]} and {z["even_positions"]}')


def main(do, *names):
    if do == 'centre':
        return [centre(n) for n in names]
    for what in names:
        if do == 'all':
            _, _, keep = rooms.positions(what.removeprefix('sim-'))
            if what == 'sim-empty':                                           # a third of the positions is enough to plan with
                keep = {c: keep[c] for c in sorted(keep)[::3]}
            with ProcessPoolExecutor(8) as pool:
                for k, c in enumerate(pool.map(position, [(what, c) for c in sorted(keep, key=lambda c: -len(keep[c]))]), 1):
                    print(f'{what}: position {c} done ({k} of {len(keep)})', flush=True)
        elif do == 'score':
            import score
            score.show(what)


if __name__ == '__main__':
    main(*sys.argv[1:])
