"""The furnished room with the loudspeaker centre and the start time taken from the arrival times.
usage: measure_corrected.py fit WAV_FOLDER CENTRE.json | measure_corrected.py run WAV_FOLDER CENTRE.json OUT_FOLDER [position ids...]   (score with measure.py score OUT_FOLDER)"""
import warnings; warnings.filterwarnings('ignore'); import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); from measure import *
from scipy.optimize import least_squares; from scipy.spatial.transform import Rotation

TAIL, LAST = 1.02, .45      # the files end at 1.5 s: noise is read from their last 0.45 s and scaled to the 1 s window, so leftover reverberation counts as noise
def turn(q): return Rotation.from_quat(q).as_matrix()      # real part last, as the dataset's README states

def fit(folder, tx, rx, keep):
    """One offset in the loudspeaker's own frame for all positions, then one start time for all recordings."""
    D = []
    for c, i in keep.items(): fs, H = load(folder, i); D.append((c, tx[i, 4:].mean(0), turn(tx[i[0], :4]), rx[i], np.array([arrival(h, fs) for h in H]), i // 36))
    def lags(v): return [a - np.linalg.norm(r - s - R @ v, axis=1) / C for _, s, R, r, a, _ in D]
    def res(v): return np.concatenate([1e3 * (e - np.median(e)) for e in lags(v)])
    f = lambda pick: least_squares(lambda v: res(v)[pick], np.zeros(3), loss='soft_l1', f_scale=.1).x; size = [len(d[4]) for d in D]; where = np.repeat(np.arange(len(D)), size); v = f(np.full(sum(size), True)); L = lags(v); t0 = float(np.median(np.concatenate(L)))
    blocks = np.array([np.median(e[d[5] == b]) for e, d in zip(L, D) for b in np.unique(d[5])]); spread = lambda L: [round(1e3 * float(np.median(np.abs(e - np.median(e)))) * 1.4826, 3) for e in L]
    return dict(offset_m=v.round(4).tolist(), odd_positions=f(where % 2 == 1).round(3).tolist(), even_positions=f(where % 2 == 0).round(3).tolist(), start_ms=round(1e3 * t0, 3), block_start_ms=(1e3 * blocks).round(2).tolist(), misfit_listed_ms=spread(lags(np.zeros(3))), misfit_corrected_ms=spread(L), recordings_off_by_half_ms=round(float((np.abs(np.concatenate(L) - t0) > 5e-4).mean()), 4))

def position(folder, ids, R, s, t0):
    """As in measure.py, with one start time for every recording and the check done against it."""
    fs, H = load(folder, ids); r = np.linalg.norm(R - s, axis=1); left = np.array([arrival(h, fs) for h in H]) - r / C - t0
    P = np.array([spectrum(h, fs, t0, WHOLE, FADE) for h in H]); E = np.array([spectrum(h, fs, t0, EARLY, .005) for h in H]); tail = np.array([spectrum(h, fs, t0 + TAIL, LAST, FADE) for h in H])
    q = dict(microphones=len(ids), arrival_misfit_ms=round(1e3 * float(np.median(np.abs(left)) * 1.4826), 3), late_arrivals=round(float((left > 5e-4).mean()), 3), nearest_m=round(float(r.min()), 2), seconds=round(min(map(len, H)) / fs, 2), background_share=float((np.abs(tail) ** 2).sum() / (np.abs(P) ** 2).sum()) * (WHOLE - .625 * FADE) / (LAST - .625 * FADE))
    return q, evaluate(R, P, s, FREQS), evaluate(R, E, s, FREQS)

if __name__ == '__main__':
    from fetch_room import groups
    folder, cj = sys.argv[2], Path(sys.argv[3]); tx, rx, keep = groups()
    if sys.argv[1] == 'fit': c = fit(folder, tx, rx, keep); cj.write_text(json.dumps(c, indent=1)); print(json.dumps(c)); sys.exit()
    c = json.loads(cj.read_text()); out = Path(sys.argv[4]); out.mkdir(exist_ok=True, parents=True)
    for k in [int(x) for x in sys.argv[5:]] or list(keep):
        i = keep[k]; s = tx[i, 4:].mean(0) + turn(tx[i[0], :4]) @ np.array(c['offset_m']); q, w, e = position(folder, i, rx[i], s, c['start_ms'] / 1e3); (out / f'{k}.json').write_text(json.dumps(dict(position=int(k), quality=q, whole=w, early=e))); print(k, q, {n: round(10 * math.log10(x['error']), 1) for n, x in w.items()}, flush=True)
