"""Five ways to predict a sound field at places without a microphone, all with the same machinery (complex Gaussian processes, settings by maximum evidence).

closed            every field that obeys the wave equation with nothing inside the region (exact physics)
generic           every smooth field, no physics
closed + smooth   exact physics plus a smooth remainder: the usual way to allow for a wrong model (Kennedy and O'Hagan 2001)
closed + source   exact physics plus one point source at the loudspeaker
closed + found    the same, but the place is found from the training microphones alone

All frequencies of a band share their settings; amplitudes are profiled out.
"""
import math

import numpy as np

SPEED = 343.
NOISE = 10. ** np.arange(-4, 1.6, .5)
LENGTH = (.1, .2, .3, .45, .7, 1., 1.5, 2.2)
WEIGHT = (.03, .1, .3, 1., 3., 10., 100.)
MIX = (.1, .3, 1., 3., 10.)


def dist(a, b):
    return np.sqrt(np.maximum(((a[:, None] - b[None]) ** 2).sum(-1), 0))


def waves(hz):
    return 2 * np.pi * np.asarray(hz, float) / SPEED


def closed(D, k):
    return np.sinc(k * D / np.pi)


def smooth(D, length):
    return np.exp(-D ** 2 / (2 * length ** 2))


def point(R, s, k):
    """Field of a point source at s."""
    r = np.linalg.norm(R - s, axis=1)
    return np.exp(1j * k * r) / r


def best_noise(lam, Y2):
    """lam, Y2: frequencies x n, eigenvalues and energies along the eigenvectors. -> evidence, amplitude, noise ratio"""
    q = lam[None] + NOISE[:, None, None]
    m = Y2.size
    amp = (Y2[None] / q).sum((1, 2)) / m
    ev = -m * np.log(amp) - np.log(q).sum((1, 2))
    i = int(np.argmax(ev))
    return ev[i], amp[i], NOISE[i]


def solve(K, Kt, y, noise):
    return Kt @ np.linalg.solve(K + noise * np.eye(len(y)), y)


def fit_closed(D, T, Y, ks):
    K = [closed(D, k) for k in ks]
    E = [np.linalg.eigh(v) for v in K]
    lam = np.array([np.maximum(v, 0) for v, _ in E])
    Y2 = np.array([np.abs(U.T @ Y[:, f]) ** 2 for f, (_, U) in enumerate(E)])
    ev, amp, noise = best_noise(lam, Y2)
    return ev, np.stack([solve(K[f], closed(T, k), Y[:, f], noise) for f, k in enumerate(ks)], 1), dict(noise=noise * amp)


def fit_generic(D, T, Y, ks):
    best = (-np.inf,)
    for v in LENGTH:
        K = smooth(D, v)
        lam, U = np.linalg.eigh(K)
        ev, amp, noise = best_noise(np.tile(np.maximum(lam, 0), (len(ks), 1)), np.abs(U.T @ Y).T ** 2)
        if ev > best[0]:
            best = (ev, amp, noise, v, K)
    ev, amp, noise, v, K = best
    return ev, solve(K, smooth(T, v), Y, noise), dict(noise=noise * amp, length=v)


def fit_both(D, T, Y, ks):
    best = (-np.inf,)
    C = [closed(D, k) for k in ks]
    for v in LENGTH:
        S = smooth(D, v)
        for w in MIX:
            E = [np.linalg.eigh((c + w * S) / (1 + w)) for c in C]
            lam = np.array([np.maximum(e, 0) for e, _ in E])
            ev, amp, noise = best_noise(lam, np.array([np.abs(U.T @ Y[:, f]) ** 2 for f, (_, U) in enumerate(E)]))
            if ev > best[0]:
                best = (ev, amp, noise, v, w)
    ev, amp, noise, v, w = best
    out = [solve((C[f] + w * smooth(D, v)) / (1 + w), (closed(T, k) + w * smooth(T, v)) / (1 + w), Y[:, f], noise) for f, k in enumerate(ks)]
    return ev, np.stack(out, 1), dict(noise=noise * amp, length=v, weight=w)


def fit_source(D, T, Y, ks, R, Rt, s):
    G, Gt = (np.stack([point(x, s, k) for k in ks], 1) for x in (R, Rt))
    size = np.sqrt((np.abs(G) ** 2).mean(0))
    G, Gt = G / size, Gt / size
    C = [closed(D, k) for k in ks]
    E = [np.linalg.eigh(c) for c in C]
    lam = np.array([np.maximum(e, 0) for e, _ in E])
    Yt = np.array([U.T @ Y[:, f] for f, (_, U) in enumerate(E)])
    Gu = np.array([U.T @ G[:, f] for f, (_, U) in enumerate(E)])
    m, best = Yt.size, (-np.inf,)
    for w in WEIGHT:
        q = lam[None] + (NOISE * (1 + w))[:, None, None]
        h = 1 + w * (np.abs(Gu) ** 2 / q).sum(2)
        quad = (np.abs(Yt) ** 2 / q).sum((1, 2)) - (w * np.abs((Gu.conj() * Yt / q).sum(2)) ** 2 / h).sum(1)
        amp = (1 + w) * quad / m
        ev = -m * np.log(amp) - np.log(q).sum((1, 2)) - np.log(h).sum(1) + m * math.log(1 + w)
        i = int(np.argmax(ev))
        if ev[i] > best[0]:
            best = (ev[i], amp[i], NOISE[i], w)
    ev, amp, noise, w = best
    out = [solve((C[f] + w * np.outer(G[:, f], G[:, f].conj())) / (1 + w), (closed(T, k) + w * np.outer(Gt[:, f], G[:, f].conj())) / (1 + w), Y[:, f], noise) for f, k in enumerate(ks)]
    return ev, np.stack(out, 1), dict(noise=noise * amp, weight=w)


def predict(R, Rt, Y, hz, s=None, find=None, both=True):
    """-> {prior: (evidence per value, predictions, settings)}. Y: microphones x frequencies, each frequency with unit energy."""
    ks, D, T = waves(hz), dist(R, R), dist(Rt, R)
    out = {'closed': fit_closed(D, T, Y, ks), 'generic': fit_generic(D, T, Y, ks)}
    if both:
        out['closed + smooth'] = fit_both(D, T, Y, ks)
    if s is not None:
        out['closed + source'] = fit_source(D, T, Y, ks, R, Rt, s)
    if find is not None:
        out['closed + found'] = fit_source(D, T, Y, ks, R, Rt, find(R, Y, ks))
    return {n: (ev / Y.size, p, z) for n, (ev, p, z) in out.items()}
