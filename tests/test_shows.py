import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import laws
import shows


def test_harm_never_exceeds_the_evidence():
    rng = np.random.default_rng(0)
    for k in range(200):                                              # any two covariances at all
        n = int(rng.integers(2, 40))
        A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n + 3)) * rng.uniform(.1, 3)
        C, K = A @ A.T + .1 * np.eye(n), B @ B.T + .01 * np.eye(n)
        gain, harm = shows.steps(C, K)
        assert np.isclose(gain.sum(), .5 * (np.trace(np.linalg.solve(K, C)) - n + np.linalg.slogdet(K)[1] - np.linalg.slogdet(C)[1]))      # the usual divergence
        assert (gain >= harm - 1e-9).all() and (harm > -1e-9).all()


def test_errors_are_those_of_the_prediction():
    rng = np.random.default_rng(1)
    S = laws.sphere(rng.uniform(30, 60, 12), rng.uniform(0, 40, 12))
    K = laws.wind(S, S, .8) + .02 * np.eye(24)
    C = .9 * laws.wind(S, S, .8) + .1 * laws.wind(S, S, .8, part='leak') + .02 * np.eye(24)
    _, harm = shows.steps(C, K)
    i = 17
    b = np.linalg.solve(K[:i, :i], K[:i, i])
    best = C[i, i] - C[i, :i] @ np.linalg.solve(C[:i, :i], C[:i, i])
    assert np.isclose(harm[i], .5 * np.log((C[i, i] - 2 * b @ C[:i, i] + b @ C[:i, :i] @ b) / best))


def test_harm_must_show_for_other_distributions_too():
    """Readings that are mixtures of Laplace variables, far from normal: the evidence is still at least the harm (THEORY.md)."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        n = 6
        A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n))
        C, K = A @ A.T, B @ B.T + .1 * np.eye(n)
        z = rng.laplace(scale=.5 ** .5, size=(400_000, n))                                  # variance one
        y = z @ A.T
        log_p = (-np.abs(z) / .5 ** .5 - np.log(2 * .5 ** .5)).sum(1) - np.linalg.slogdet(A)[1]
        log_q = -.5 * ((y @ np.linalg.inv(K)) * y).sum(1) - .5 * np.linalg.slogdet(2 * np.pi * K)[1]
        _, harm = shows.steps(C, K)
        gain = log_p - log_q
        assert gain.mean() + 4 * gain.std() / len(gain) ** .5 > harm.sum()
        assert gain.mean() > shows.steps(C, K)[0].sum() - 4 * gain.std() / len(gain) ** .5    # and at least what a normal truth would give
