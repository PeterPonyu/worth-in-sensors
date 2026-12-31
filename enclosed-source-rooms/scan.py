"""Is there a source among the microphones, and where? Nothing but the recordings and the microphone positions is used.

For every point of a grid that reaches beyond the microphones: how much does one point source there raise the evidence of the exact-physics prior,
summed over the frequencies? The best point is the found source. The alarm goes off when the gain is large and the point lies among the microphones.
"""

import numpy as np
from scipy.spatial import Delaunay

from t2 import ETA, W, _search, dist

STEPS, BEYOND, CLEAR, KEEP = (.4, .15, .05), .8, .1, 3                        # metres: grid steps, how far the grid reaches past the microphones, distance kept from each; best points kept for a closer look
PAIRS = np.array([(w, e) for w in W for e in ETA])


def grid(R, step, centre=None, reach=None):
    lo, hi = (R.min(0) - BEYOND, R.max(0) + BEYOND) if centre is None else (centre - reach, centre + reach)
    X = np.stack(np.meshgrid(*(np.arange(a, b + step / 2, step) for a, b in zip(lo, hi)), indexing='ij'), -1).reshape(-1, 3)
    return X[dist(X, R).min(1) > CLEAR]


def gains(R, P, X, waves):
    """Gain in log evidence for a source at each point of X, per frequency with its own strength. -> sum over the frequencies"""
    m, r, D, total = len(R), dist(R, X), dist(R, R), np.zeros(len(X))
    for b, k in enumerate(waves):
        lam, U = np.linalg.eigh(np.sinc(k * D / np.pi))
        lam, y = np.maximum(lam, 0), U.T @ P[:, b]
        none = _search(lam, np.abs(y) ** 2, m)[0]
        g = np.exp(1j * k * r) / r
        g = U.T @ (g / np.sqrt((np.abs(g) ** 2).mean(0)))
        w = PAIRS[:, 0]
        inv = 1 / (lam + (PAIRS[:, 1] * (1 + w))[:, None])                   # one row per pair of source weight and noise ratio
        h = 1 + w[:, None] * (inv @ np.abs(g) ** 2)
        gy = g.conj() * y[:, None]
        quad = (inv @ np.abs(y) ** 2)[:, None] - w[:, None] * ((inv @ gy.real) ** 2 + (inv @ gy.imag) ** 2) / h
        ev = -m * np.log((1 + w)[:, None] * quad / m) + np.log(inv).sum(1)[:, None] - np.log(h) + (m * np.log(1 + w))[:, None]
        total += ev.max(0) - none
    return total


def find(R, P, waves, steps=STEPS):
    """-> position of the best source, gain in log evidence per microphone, does it lie among the microphones?"""
    X = grid(R, steps[0])
    v = gains(R, P, X, waves)
    for wide, step in zip(steps, steps[1:]):
        best = X[np.argsort(-v)[:KEEP]]
        X = np.unique(np.vstack([best, *(grid(R, step, x, wide * .75) for x in best)]).round(6), axis=0)
        v = gains(R, P, X, waves)
    x = X[np.argmax(v)]
    return x, float(v.max() / len(R)), bool(Delaunay(R - x).find_simplex(np.zeros(3)) >= 0)
