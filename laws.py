"""Four conservation laws as Gaussian priors, each with the leak that breaks it.

A `closed` prior contains only fields that obey the law with nothing entering or leaving inside the region. `leak` is what an unseen source adds.
`free` is the prior without physics: the same smoothness, no law. Every function returns covariances between two sets of sensors, both components included.
"""
import numpy as np

EARTH = 6.371                                                                       # thousand kilometres


def radial(s, length, shape):
    """Rational quadratic function of s = r^2 / 2, as used for a potential. -> minus its first derivative, its second derivative"""
    b = 1 + s / (shape * length ** 2)
    return b ** (-shape - 1) / length ** 2, (shape + 1) / shape * b ** (-shape - 2) / length ** 4


# ------------------------------------------------------------ horizontal wind: air neither rises nor sinks

def sphere(lat, lon):
    """-> places, and the directions east and north there"""
    a, b = np.radians(lat), np.radians(lon)
    up = np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1)
    east = np.stack([-np.sin(b), np.cos(b), 0 * b], -1)
    return EARTH * up, east, np.cross(up, east)


def wind(A, B, length, shape=1., part='closed'):
    """Covariance of (east, north) wind between places A and B (from `sphere`). closed: stream function; leak: velocity potential."""
    (x, e, n), (y, f, m) = A, B
    d = x[:, None] - y[None]
    p, q = radial((d ** 2).sum(-1) / 2, length, shape)
    left = np.stack([-n, e], 1) if part == 'closed' else np.stack([e, n], 1)      # direction in which the potential is differentiated, per component
    right = np.stack([-m, f], 1) if part == 'closed' else np.stack([f, m], 1)
    dl, dr = np.einsum('iak,ijk->iaj', left, d), np.einsum('jbk,ijk->ijb', right, d)
    K = np.einsum('iak,jbk->iajb', left, right) * p[:, None, :, None] - dl[:, :, :, None] * dr[:, None] * q[:, None, :, None]
    return K.reshape(2 * len(x), 2 * len(y)) * length ** 2                          # variance one per component


# ------------------------------------------------------------ a road: vehicles neither join nor leave

def road(A, B, length, stretch=1., shape=1., part='closed'):
    """Covariance of (flow, density) between points (distance, time), in units where a wave of speed `stretch` is diagonal. closed: vehicles are conserved."""
    d = (A[:, None] - B[None]) * np.array([1., stretch])
    p, q = radial((d ** 2).sum(-1) / 2, length, shape)
    left = np.array([[0., 1.], [-1., 0.]]) if part == 'closed' else np.eye(2)
    dl = d @ left.T
    K = (left @ left.T)[None, :, None, :] * p[:, None, :, None] - dl.transpose(0, 2, 1)[:, :, :, None] * dl[:, None] * q[:, None, :, None]
    return K.reshape(2 * len(A), 2 * len(B)) * length ** 2


def ramp(A, B, place, minutes, stretch=1.):
    """Extra flow behind a ramp at `place`: the same at every point downstream, changing slowly in time."""
    k = np.exp(-((A[:, None, 1] - B[None, :, 1]) * stretch) ** 2 / (2 * minutes ** 2)) * np.outer(A[:, 0] > place, B[:, 0] > place)
    out = np.zeros((2 * len(A), 2 * len(B)))
    out[::2, ::2] = k
    return out
