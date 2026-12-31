"""What a law is worth in sensors, from a few archived maps.   python law_worth.py maps.npz
maps.npz: lat, lon (degrees, one value per place), wind (maps x places x 2, east and north)."""
import sys
import numpy as np

SIZES, NOISE = (8, 12, 18, 27, 40, 60, 90, 135), 10. ** np.arange(-4, 1.6, .5)

def covariance(lat, lon, length, law):
    """Wind of a smooth stream function (law) or of a smooth velocity potential (its leak)."""
    a, b = np.radians(lat), np.radians(lon)
    up = np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], 1)
    east = np.stack([-np.sin(b), np.cos(b), 0 * b], 1)
    north, x = np.cross(up, east), 6.371 * up                       # thousand kilometres
    way = np.stack([-north, east] if law else [east, north], 1)     # derivatives of the potential
    d = x[:, None] - x[None]
    s = 1 + (d ** 2).sum(-1) / (2 * length ** 2)
    left, right = np.einsum('iak,ijk->iaj', way, d), np.einsum('jbk,ijk->ijb', way, d)
    K = np.einsum('iak,jbk->iajb', way, way) / s[:, None, :, None] ** 2
    K = K - 2 / length ** 2 * left[..., None] * right[:, None] / s[:, None, :, None] ** 3
    return K.reshape(2 * len(x), 2 * len(x))

def error(family, Y, near, far):
    """Mean squared error at the places `far` from readings at `near`; evidence chooses the setting."""
    i, j = ((2 * p[:, None] + np.arange(2)).ravel() for p in (near, far))
    mean = np.stack([Y[i[k::2]].mean(0) for k in (0, 1)])
    A, T = Y[i] - np.tile(mean, (len(near), 1)), Y[j] - np.tile(mean, (len(far), 1))
    top, err = np.full(Y.shape[1], -np.inf), np.zeros(Y.shape[1])
    for K in family:
        lam, U = np.linalg.eigh(K[np.ix_(i, i)])
        lam, Z, G = np.maximum(lam, 0), U.T @ A, K[np.ix_(j, i)] @ U
        for r in NOISE * lam.mean():
            q = lam + r
            ev = -len(i) / 2 * np.log((Z ** 2 / q[:, None]).mean(0)) - np.log(q).sum() / 2
            e = ((G @ (Z / q[:, None]) - T) ** 2).sum(0) / (T ** 2).sum(0)
            top, err = np.maximum(top, ev), np.where(ev > top, e, err)
    return err.mean()

def curves(lat, lon, wind, lengths=(.25, .35, .5, .7, 1., 1.4, 2., 2.8)):
    law, leak = ([covariance(lat, lon, v, k) for v in lengths] for k in (True, False))
    w = wind - wind.mean(1, keepdims=True)
    Y = (w / np.sqrt((w ** 2).mean((1, 2), keepdims=True))).reshape(len(w), -1).T
    out = []
    for n in (n for n in SIZES if n <= len(lat) - 20):
        P = [np.random.default_rng([n, k]).permutation(len(lat)) for k in range(3)]
        out.append((n, *(np.mean([error(f, Y, p[:n], p[n:n + 100]) for p in P])
                         for f in (law, [a + b for a, b in zip(law, leak)]))))
    return np.array(out).T

if __name__ == '__main__':
    with np.load(sys.argv[1]) as z:
        n, exact, free = curves(z['lat'], z['lon'], z['wind'])
    best = np.minimum.accumulate(free)
    same = np.exp(np.interp(np.log(exact), np.log(best)[::-1], np.log(n)[::-1]))
    for k in range(len(n)):
        edge = 'more than ' if exact[k] < best.min() else 'less than ' if exact[k] > best.max() else ''
        print(f'{n[k]:4.0f} sensors: error {exact[k]:.3f} with the law, {free[k]:.3f} without; '
              f'the law is worth {edge}{same[k] / n[k]:.2f} times the sensors')
