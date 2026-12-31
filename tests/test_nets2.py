"""The networks of any shape on made-up wind: same numbers as `nets.py`, and criteria that can be met and missed. A minute on two cores, no graphics card needed."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import maps
import mapsjudge
import nets
import nets_years
import windtest

torch.set_num_threads(2)
CPU = torch.device('cpu')


@pytest.fixture()
def made_up(tmp_path, monkeypatch):
    """Smooth random wind for three days of 2020 and of 2022"""
    home, rng = tmp_path / 'wind', np.random.default_rng(0)
    home.mkdir()
    lat, lon = np.radians(windtest.winds.LAT)[:, None], np.radians(windtest.winds.LON)[None]
    for year in (2020, 2022):
        for t in (0, 60, 120):
            for v in 'uv':
                a = sum(rng.normal(size=(17, 1, 1)) * np.cos(k * lon + rng.uniform(0, 6)) * np.cos(m * lat + rng.uniform(0, 6)) for k in range(1, 7) for m in range(1, 7))
                np.save(home / f'{v}-{year}-{t:04d}.npy', a.astype(np.float32))
    out = tmp_path / 'results'
    out.mkdir()
    (out / 'fitted.json').write_text((windtest.OUT / 'fitted.json').read_text())
    monkeypatch.setattr(windtest.winds, 'HOME', home)
    monkeypatch.setattr(windtest, 'OUT', out)
    monkeypatch.setattr(nets, 'GPU', CPU)
    return out


def test_same_networks_as_in_the_first_test(made_up, monkeypatch):
    cells = [(3, 'north'), (9, 'tropics')]
    monkeypatch.setattr(nets, 'STEPS', 25)
    s = dict(nets_years.SHAPES['small'], steps=25)
    nets.run((2020,), cells, 2, 'x', (8, 60), ('exact', 'free', 'open'))
    old = pd.DataFrame(json.loads((made_up / 'nets-x.json').read_text()))
    F = nets.fields((2020,), cells, 2)
    new = pd.DataFrame(sum((nets_years.errors(s, F, n) for n in (8, 60)), []))
    key = ['level', 'band', 'record', 'sector', 'n', 'net']
    a, b = old.set_index(key).sort_index(), new.set_index(key).sort_index()
    assert len(a) == 24 and a.index.equals(b.index)
    assert np.allclose(a.error, b.error, rtol=2e-3) and np.allclose(a.scale, b.scale) and np.allclose(a.decay, b.decay)
    assert (b.held > 0).all()


def test_forecast_is_the_one_of_the_design(made_up, monkeypatch):
    folder = HERE / 'days'
    if not folder.exists():
        pytest.skip('the programs of days/ are not here')
    sys.path.insert(0, str(folder))
    for name in ('network_kernel', 'archive'):
        spec = importlib.util.spec_from_file_location(name, folder / f'{name}.py')
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    nk, ar = sys.modules['network_kernel'], sys.modules['archive']
    monkeypatch.setattr(nk, 'STARTS', 1)
    monkeypatch.setattr(windtest, 'BANDS', {'north': windtest.BANDS['north']})
    for m, names in ((nk, ('SIZES',)), (ar, ('SIZES',)), (maps, ('SIZES',))):
        monkeypatch.setattr(m, names[0], (8, 27, 90))
    K = nk.kernels()
    own = tuple([maps.kernel(nets_years.SHAPES['small'], k, 'north', v, 1) for v in nets.SCALES] for k in ('exact', 'free'))
    for k, two in zip(('exact', 'free'), own):
        for v, G in zip((.5, 1.), two):
            assert np.allclose(G, K[f'north-{k}-plain-{v}'], atol=1e-5)
    a, b = ar.case((4, 'north', K, (2022,))), maps.case((4, 'north', own))
    for old, new in (('own kernel, plain', 'own kernel'), ('smooth priors', 'smooth priors')):
        assert np.allclose(a[old]['exact'], b[new]['exact'], rtol=1e-4) and np.allclose(a[old]['free'], b[new]['free'], rtol=1e-4)


def test_files_from_beginning_to_end(made_up, monkeypatch, capsys):
    cells = [(2, 'south'), (11, 'south')]
    for shape in ('small', 'large'):
        monkeypatch.setitem(nets_years.SHAPES, shape, dict(nets_years.SHAPES[shape], steps=3, width=8, waves=4, sizes=(8, 27)))
    monkeypatch.setattr(maps, 'SIZES', (8, 27))
    monkeypatch.setattr(maps, 'CORES', 2)
    for shape in ('small', 'large'):
        maps.main(shape, cells, 1, made_up)
        nets_years.run(shape, None, (2020,), 1, made_up / 'nets-2', cells)
    assert sorted(p.name for p in (made_up / 'nets-2').iterdir()) == ['large-008.json', 'large-027.json', 'small-008.json', 'small-027.json']
    t = {s: mapsjudge.rows(made_up / 'nets-2', s) for s in ('small', 'large')}
    told = {s: mapsjudge.told(made_up / f'maps-{s}.json') for s in t}
    table, v = mapsjudge.judge(t['small'], told['small'], told['small'], t['large'], told['large'])
    assert len(table) == 2 and set(table.index) == {(850, 'south'), (100, 'south')} and np.isfinite(table).all().all()
    capsys.readouterr()
    nets_years.run('small', [8], (2020,), 1, made_up / 'nets-2', cells)
    assert 'is there' in capsys.readouterr().out


def test_deeper_networks_obey_the_law(monkeypatch):
    monkeypatch.setattr(nets, 'GPU', CPU)
    s = dict(nets_years.SHAPES['large'], width=32, waves=8)
    gen = torch.Generator(CPU).manual_seed(0)
    w, B = [p.double() for p in nets_years.start(s, 1, 1, gen)], torch.randn(1, 2, 8, dtype=torch.double)
    x = torch.randn(1, 5, 2, dtype=torch.double)
    f = lambda p: nets_years.wind('exact', w, B, p[None, None])[0, 0]                                    # noqa: E731
    for p in x[0]:
        J = torch.autograd.functional.jacobian(f, p)
        assert abs(J[0, 0] + J[1, 1]) < 1e-10 and J.abs().max() > 1e-4


def made_rows(turn, sizes, fields=4, noise=.0, opened=.95, seed=0):
    rng, out = np.random.default_rng(seed), []
    for (level, band), at in turn.items():
        for n in sizes:
            free, gap = n ** -.5, (n / at) ** .6
            for i in range(fields):
                e = dict(exact=free * gap, free=free, open=opened * free * min(1, gap))
                for k, v in e.items():
                    out.append(dict(level=level, band=band, year=2018, record=i, sector=0, n=n, net=k, error=v * np.exp(noise * rng.normal()), held=v * np.exp(2 * rng.normal())))
    return pd.DataFrame(out)


def test_judge_says_yes_and_no():
    rng = np.random.default_rng(1)
    turn = pd.Series({(k, b): float(np.exp(rng.uniform(np.log(9), np.log(120)))) for k in range(17) for b in windtest.BANDS})
    small, large = made_rows(turn, nets_years.SHAPES['small']['sizes']), made_rows(turn, nets_years.SHAPES['large']['sizes'])
    t, v = mapsjudge.judge(small, turn, turn * 0 + 30, large, turn)
    assert np.allclose(t.measured, turn.reindex(t.index), rtol=.03)
    assert all(v[k]['met'] for k in v if k[0] in '1234') and abs(v['2 decision']['forecast']) < 1e-9 < v['2 decision']['a fifth of the stations']
    t, v = mapsjudge.judge(made_rows(turn, nets_years.SHAPES['small']['sizes'], opened=1.05), turn * 3, turn, large, turn * 3)
    assert not any(v[k]['met'] for k in v if k[0] in '134')
