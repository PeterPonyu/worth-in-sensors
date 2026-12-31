"""Harm must show: a wrong law cannot predict badly for long without leaving evidence against itself.

Let the truth be any Gaussian vector and the law any other Gaussian model of it, sensors read one after the other. With t_i the smallest possible squared error for
reading i, e_i the squared error of the law and v_i the error the law expects of itself,

    expected log evidence for the truth over the law  =  1/2 sum [ log(v_i / t_i) + e_i / v_i - 1 ]  >=  1/2 sum log(e_i / t_i),

because log v + e / v is smallest at v = e. Nothing about the region, the sensors or the physics enters.
"""
import numpy as np


def steps(C, K):
    """Truth C and model K (both with their noise), readings in order. -> evidence per reading, excess log error per reading"""
    L, M = np.linalg.cholesky(C), np.linalg.cholesky(K)
    t, v = np.diag(L) ** 2, np.diag(M) ** 2
    e = v * (np.linalg.solve(M, L) ** 2).sum(1)                       # the model's prediction errors are v^(1/2) times the whitened readings
    return .5 * (np.log(v / t) + e / v - 1), .5 * np.log(e / t)


def readings(factor, alarm=.05, weight=1.):
    """Largest number of readings for which a law may be `factor` worse in squared error before its alarm (level `alarm`) is due"""
    return 2 * np.log(1 / (alarm * weight)) / np.log(factor)
