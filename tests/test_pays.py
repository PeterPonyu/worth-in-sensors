"""The program for readers: it gives the saved numbers of the wind study again, and the right answer when the truth is known."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
import laws  # noqa: E402
import pays  # noqa: E402

SAVED = HERE.parents[1] / 'days/results/archive-2022-days3.json'


def grid():
    lat, lon = (a.ravel() for a in np.meshgrid(np.arange(30, 70.1, 5), np.arange(0, 60, 5), indexing='ij'))
    return lat, lon, laws.sphere(lat, lon)


def drawn(K, maps=12, seed=0):
    lam, U = np.linalg.eigh(K)
    x = U @ (np.sqrt(np.maximum(lam, 0))[:, None] * np.random.default_rng(seed).normal(size=(len(K), maps)))
    return x.T.reshape(maps, -1, 2)


@pytest.mark.parametrize('level, band', [(500, 'north'), (1000, 'tropics'), (200, 'south')])
def test_same_numbers_as_the_study(level, band):
    try:
        lat, lon, maps = pays.example(level, band)
    except (FileNotFoundError, IndexError):
        pytest.skip('the wind maps are not on this machine')
    z = pays.wind(lat, lon, maps)
    old = next(c for c in json.loads(SAVED.read_text()) if (c['level'], c['band']) == (level, band))['smooth priors']
    assert maps.shape[0] == 18
    np.testing.assert_allclose(z['law'], old['exact'], rtol=1e-6)
    np.testing.assert_allclose(z['free'], old['free'], rtol=1e-6)
    assert z['up_to'] == pytest.approx(old['turn'], rel=1e-6)


def test_a_field_that_obeys_the_law_and_one_that_does_not():
    lat, lon, S = grid()
    obeys = pays.wind(lat, lon, drawn(laws.wind(S, S, .5)), sizes=(8, 18, 40))
    breaks = pays.wind(lat, lon, drawn(laws.wind(S, S, .5, part='leak')), sizes=(8, 18, 40))
    assert np.isinf(obeys['up_to']) and (obeys['law'] < obeys['free']).all() and (obeys['worth'][:2] > 1.1).all()
    assert breaks['up_to'] < 8 and (breaks['law'] > breaks['free']).all()


def test_what_is_printed(capsys):
    z = dict(up_to=68.2, sizes=np.array([8, 60]), law=np.array([.4, .1]), free=np.array([.6, .11]), worth=np.array([1.3, np.inf]))
    pays.tell(z)
    out = capsys.readouterr().out
    assert 'up to about 68 stations' in out and '1.30 times the stations' in out and 'more than 1.0' in out
    pays.tell(z | dict(up_to=np.inf))
    assert 'at every size tried (up to 60 stations)' in capsys.readouterr().out
    pays.tell(z | dict(up_to=0.))
    assert 'leads from 8 stations on' in capsys.readouterr().out
