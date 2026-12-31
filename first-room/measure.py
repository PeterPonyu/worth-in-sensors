"""The furnished room, with the loudspeaker centre as listed. usage: measure.py WAV_FOLDER OUT.json [ids...]
Arrival times are checked against distances first; then the held-out errors of the three priors, for the whole response and for the first 30 ms."""
import sys, json; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); from t2 import *; from scipy.io import wavfile
FREQS = np.arange(112, 141, 4.); WHOLE, FADE, EARLY = 1., .05, .03

def arrival(h, fs):
    """First time the response exceeds 10 % of its largest value within the first 100 ms after the noise-only start."""
    a = np.abs(h[:int(.25 * fs)]); return np.argmax(a >= .1 * a.max()) / fs

def spectrum(h, fs, t0, length, fade):
    """Pressure at FREQS with the e^{+ikr} sign, from t0 (emission) for `length` seconds with a cosine fade-out."""
    t = np.arange(len(h)) / fs - t0; w = np.where((t >= -.002) & (t < length - fade), 1., np.where((t >= length - fade) & (t < length), .5 + .5 * np.cos(np.pi * (t - length + fade) / fade), 0.)); i = np.where(w > 0)[0]
    return (h[i] * w[i]) @ np.exp(2j * np.pi * np.outer(t[i], FREQS))

def load(folder, ids):
    H = []
    for k in ids: fs, h = wavfile.read(Path(folder) / f'{k:06d}.wav'); h = h.astype(float) if h.ndim == 1 else h[:, 0].astype(float); H.append(h / (32768. if abs(h).max() > 4 else 1.))
    return fs, H

def position(folder, ids, R, s):
    """-> quality numbers and evaluate() results of one loudspeaker position."""
    fs, H = load(folder, ids); r = np.linalg.norm(R - s, axis=1); lag = np.array([arrival(h, fs) for h in H]) - r / C; runs = np.concatenate([[0], np.cumsum(np.diff(ids) != 1)]); med = {u: np.median(lag[runs == u]) for u in np.unique(runs)}; t0 = np.array([med[u] for u in runs]); left = lag - t0
    q = dict(microphones=len(ids), recordings=len(med), emission_ms=[round(1e3 * v, 2) for v in med.values()][:12], arrival_misfit_ms=round(1e3 * float(np.median(np.abs(left)) * 1.4826), 3), nearest_m=round(float(r.min()), 2))
    P = np.array([spectrum(h, fs, t, WHOLE, FADE) for h, t in zip(H, t0)]); E = np.array([spectrum(h, fs, t, EARLY, .005) for h, t in zip(H, t0)]); tail = np.array([spectrum(h, fs, t + 1.7, WHOLE, FADE) for h, t in zip(H, t0)])
    q['background_share'] = float((np.abs(tail) ** 2).sum() / (np.abs(P) ** 2).sum()); return q, evaluate(R, P, s, FREQS), evaluate(R, E, s, FREQS)

def verdict(J):
    use = [j for j in J if j['quality']['arrival_misfit_ms'] <= .5]; drop = [j['position'] for j in J if j not in use]; print(f'{len(use)} of {len(J)} positions pass the arrival-time check; dropped: {drop}'); V = {}
    for part, title in (('whole', 'measured room, whole response'), ('early', 'measured room, first 30 ms')):
        rows = [j[part] for j in use]; summary(rows, title); dB = lambda n: np.array([10 * math.log10(r[n]['error']) for r in rows]); a, b, c = (boot(dB(x) - dB(y)) for x, y in (('exact physics', 'generic'), ('physics + source', 'generic'), ('physics + source', 'exact physics')))
        cov = np.mean([r['exact physics']['cover_total'] for r in rows]); V[part] = dict(worse=bool(a[1] > 0), source_closes=bool(b[1] <= 0 and c[2] < 0), overconfident=bool(cov < .8)); ratio = np.array([r['exact physics']['noise_share'] / r['physics + source']['noise_share'] for r in rows]); print('   booked as noise: exact physics fits %.1f times the noise that physics + source fits (median; range %.1f-%.1f)' % (np.median(ratio), ratio.min(), ratio.max()))
    print('   background noise in the recordings: %.3f %% of the energy (median)' % (100 * np.median([j['quality']['background_share'] for j in use]))); w = V['whole']; print('   whole response', w, '| first 30 ms', V['early'])

if __name__ == '__main__':
    from fetch_room import groups
    if sys.argv[1] == 'score': verdict(sorted((json.loads(p.read_text()) for p in Path(sys.argv[2]).glob('*.json')), key=lambda j: j['position'])); sys.exit()
    folder, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(exist_ok=True, parents=True); tx, rx, keep = groups()
    for c in [int(x) for x in sys.argv[3:]] or list(keep): i = keep[c]; q, w, e = position(folder, i, rx[i], tx[i, 4:].mean(0)); (out / f'{c}.json').write_text(json.dumps(dict(position=int(c), quality=q, whole=w, early=e))); print(c, q, {n: round(10 * math.log10(v['error']), 1) for n, v in w.items()}, flush=True)
