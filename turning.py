"""When does a wrong law start to hurt, and when could one have known?

Everything here follows from covariances: the true one (law + leak + noise) and those of the priors. No measured value enters.
"""
import numpy as np

NOISE = 10. ** np.arange(-4, 1.6, .5)


def settings(lam, energy, m=1):
    """Best noise ratio for a prior with eigenvalues lam, given the energy along each eigenvector (measured or expected, summed over m fields). -> evidence, amplitude, noise"""
    q = np.maximum(lam, 0)[None] + NOISE[:, None]
    n = len(lam)
    amp = (energy[None] / q).sum(1) / (n * m)
    ev = -n * m * np.log(amp) - m * np.log(q).sum(1)
    i = int(np.argmax(ev))
    return ev[i] / 2, amp[i], NOISE[i]


def table(lam, energy, m=1):
    """Log evidence for every noise ratio, the strength integrated out (up to a constant that is the same for all priors)."""
    q = np.maximum(lam, 0)[None] + NOISE[:, None]
    return -len(lam) * m / 2 * np.log((energy[None] / q).sum(1) / (len(lam) * m)) - m / 2 * np.log(q).sum(1)


def averaged(tables):
    """Evidence averaged over all settings with equal weights. The ratio of two of these is a Bayes factor: above 20 with probability at most .05 if the law holds."""
    t = np.concatenate([np.ravel(v) for v in tables])
    return float(np.logaddexp.reduce(t) - np.log(len(t)))


def expect(family, C, tr, te):
    """family: covariances over all sensors, one per setting. C: the true covariance, noise included. tr, te: rows of the values that are given and wanted.
    -> evidence and mean squared error that the prior can expect, with the setting it would choose"""
    best = (-np.inf,)
    Ctr = C[np.ix_(tr, tr)]
    for K in family:
        lam, U = np.linalg.eigh(K[np.ix_(tr, tr)])
        ev, amp, noise = settings(lam, np.maximum(np.einsum('ij,ij->j', U, Ctr @ U), 1e-12))
        if ev > best[0]:
            best = (ev, noise, K)
    ev, noise, K = best
    B = np.linalg.solve(K[np.ix_(tr, tr)] + noise * np.eye(len(tr)), K[np.ix_(tr, te)]).T
    err = np.diag(C)[te] - 2 * np.einsum('ij,ji->i', B, C[np.ix_(tr, te)]) + np.einsum('ij,jk,ik->i', B, Ctr, B)
    return ev, float(err.mean() / np.diag(C)[te].mean())


def predict(family, Y, tr, te, only_evidence=False):
    """The same with measured values: Y holds one field per column. -> evidence, predictions, settings and the averaged evidence"""
    best, tables = (-np.inf,), []
    for k, K in enumerate(family):
        lam, U = np.linalg.eigh(K[np.ix_(tr, tr)])
        energy = ((U.T @ Y[tr]) ** 2).sum(1)
        tables.append(table(lam, energy, Y.shape[1]))
        ev, amp, noise = settings(lam, energy, Y.shape[1])
        if ev > best[0]:
            best = (ev, noise, K, k, amp)
    ev, noise, K, k, amp = best
    z = dict(setting=k, noise=noise * amp, amplitude=amp, averaged=averaged(tables))
    return ev, None if only_evidence else K[np.ix_(te, tr)] @ np.linalg.solve(K[np.ix_(tr, tr)] + noise * np.eye(len(tr)), Y[tr]), z


def crossing(n, a, b):
    """First size from which `a` stays worse than `b`, log-linear between sizes. 0: worse from the start; inf: not within these sizes."""
    n, d = np.asarray(n, float), np.log(np.asarray(a, float) / np.asarray(b, float))
    better = np.flatnonzero(d <= 0)
    if not len(better):
        return 0.
    k = better[-1]
    return np.inf if k == len(n) - 1 else float(np.exp(np.log(n[k]) - d[k] / (d[k + 1] - d[k]) * np.log(n[k + 1] / n[k])))
