"""Shared code of the furnished room: predict the sound pressure at held-out microphones around a loudspeaker that stands among them.
Three priors: 'exact physics' (source-free solutions of the wave equation), 'generic' (smooth fields), 'physics + source' (exact physics plus one point source at the known loudspeaker position)."""
import math, sys
import numpy as np
C = 343.; ETA = 10. ** np.arange(-4, 1.6, .5); ELL = (.2, .3, .45, .7, 1., 1.5, 2.2); W = (.03, .1, .3, 1., 3., 10., 100.)
dist = lambda a, b: np.sqrt(np.maximum(((a[:, None] - b[None]) ** 2).sum(-1), 0))

def _search(lam, Y2, M, gg=None, gy=None):
    """Maximum evidence over the noise ratio (and the source weight), amplitude profiled out, from an eigendecomposition. -> (log evidence, amplitude, noise ratio, weight)"""
    best = (-np.inf,)
    for w in ((0.,) if gg is None else W):
        for e in ETA:
            q = lam + e * (1 + w); quad = (Y2 / q).sum(); det = np.log(q).sum()
            if w: h = 1 + w * (gg / q).sum(); quad -= w * abs((gy / q).sum()) ** 2 / h; det += math.log(h)
            s = (1 + w) * quad / M; ev = -M * math.log(s) - det + M * math.log(1 + w)
            if ev > best[0]: best = (ev, s, e, w)
    return best

def _predict(K, Kt, prior, y, q, e):
    """Posterior mean and field variance at the held-out microphones for a chosen kernel."""
    A = np.linalg.solve(K + e * np.eye(len(y)), np.column_stack([y, Kt.conj().T])); return Kt @ A[:, 0], q * np.maximum(prior - np.real((Kt * A[:, 1:].T).sum(1)), 1e-12)

def evaluate(R, P, s, freqs, folds=5, seed=0):
    """R: microphones (M x 3), P: pressures (M x bins), s: loudspeaker. 5-fold hold-out over microphones; each bin on its own.
    -> per prior: error (squared error / energy), coverage of the 95 % interval for the field alone, the same with the model's own noise added, fitted noise share of the energy."""
    M = len(R); f = np.random.default_rng(seed).permutation(M) % folds; acc = {}; D = dist(R, R); r = np.linalg.norm(R - s, axis=1); P = P / np.sqrt((np.abs(P) ** 2).mean(0)); Kg = [np.exp(-D ** 2 / (2 * l * l)) for l in ELL]
    for i in range(folds):
        tr, te = np.where(f != i)[0], np.where(f == i)[0]; m = len(tr); G = [np.linalg.eigh(K[np.ix_(tr, tr)]) for K in Kg]
        for b, hz in enumerate(freqs):
            k = 2 * np.pi * hz / C; y = P[tr, b]; K0 = np.sinc(k * D / np.pi); g = np.exp(1j * k * r) / r; g = g / math.sqrt((np.abs(g[tr]) ** 2).mean()); lam, U = np.linalg.eigh(K0[np.ix_(tr, tr)]); lam = np.maximum(lam, 0); fit = {}
            _, q, e, _ = _search(lam, np.abs(U.T @ y) ** 2, m); fit['exact physics'] = (*_predict(K0[np.ix_(tr, tr)], K0[np.ix_(te, tr)], np.ones(len(te)), y, q, e), q * e)
            c = [_search(np.maximum(l, 0), np.abs(V.T @ y) ** 2, m) for l, V in G]; j = int(np.argmax([z[0] for z in c])); _, q, e, _ = c[j]; fit['generic'] = (*_predict(Kg[j][np.ix_(tr, tr)], Kg[j][np.ix_(te, tr)], np.ones(len(te)), y, q, e), q * e)
            gt, yt = U.T @ g[tr], U.T @ y; _, q, e, w = _search(lam, np.abs(yt) ** 2, m, np.abs(gt) ** 2, gt.conj() * yt); Kw = (K0 + w * np.outer(g, g.conj())) / (1 + w)
            fit['physics + source'] = (*_predict(Kw[np.ix_(tr, tr)], Kw[np.ix_(te, tr)], (1 + w * np.abs(g[te]) ** 2) / (1 + w), y, q, e), q * e)
            for name, (mu, v, nv) in fit.items():
                e2 = np.abs(mu - P[te, b]) ** 2; z = -math.log(.05); acc.setdefault(name, []).append((e2.sum(), (np.abs(P[te, b]) ** 2).sum(), (e2 <= z * v).sum(), (e2 <= z * (v + nv)).sum(), len(te), nv * len(te), v.sum()))
    out = {}
    for name, a in acc.items(): a = np.array(a).sum(0); out[name] = dict(error=a[0] / a[1], cover_field=a[2] / a[4], cover_total=a[3] / a[4], noise_share=a[5] / a[1], claimed=a[6] / a[1])
    return out

def boot(x, B=20_000, seed=0):
    x = np.asarray(x, float); m = x[np.random.default_rng(seed).integers(0, len(x), (B, len(x)))].mean(1); return x.mean(), *np.quantile(m, [.025, .975])

def summary(rows, title):
    """rows: list of evaluate() results, one per loudspeaker position."""
    dB = lambda n: np.array([10 * math.log10(r[n]['error']) for r in rows]); print(f'{title}: {len(rows)} positions')
    for n in rows[0]: print(f"   {n:17s} error {dB(n).mean():6.2f} dB | interval covers {100 * np.mean([r[n]['cover_field'] for r in rows]):.0f} % (field), {100 * np.mean([r[n]['cover_total'] for r in rows]):.0f} % (with its own noise term) | fitted noise {100 * np.mean([r[n]['noise_share'] for r in rows]):.1f} % of the energy")
    for a, b in (('exact physics', 'generic'), ('physics + source', 'generic'), ('physics + source', 'exact physics')): m, l, h = boot(dB(a) - dB(b)); print(f'   {a} minus {b}: {m:+.2f} dB [{l:+.2f}, {h:+.2f}], worse at {int((dB(a) > dB(b)).sum())} of {len(rows)}')
    sys.stdout.flush()
