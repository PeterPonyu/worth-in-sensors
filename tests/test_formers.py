"""Transformers and archives of wind maps, tried on made-up years. A minute on two cores, no graphics card needed."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.io import netcdf_file

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import archive_maps as am
import fieldformer as ff
import formerjudge
import maps
import nets
import windtest

torch.set_num_threads(2)
TINY = dict(width=16, heads=2, deep=1, cross=1, steps=4, rate=1e-3)


def smooth(rng, days):
    lat, lon = np.radians(windtest.winds.LAT)[:, None], np.radians(windtest.winds.LON)[None]
    a = np.zeros((days, 17, 73, 144), np.float32)
    for k in range(1, 5):
        for m in range(1, 5):
            a += 4 * rng.normal(size=(days, 17, 1, 1)) * np.cos(k * lon + rng.uniform(0, 6)) * np.cos(m * lat + rng.uniform(0, 6))
    return a


@pytest.fixture()
def made_up(tmp_path, monkeypatch):
    """Years of 14 days instead of 365"""
    rng = np.random.default_rng(0)
    (tmp_path / 'store').mkdir()
    for y in am.YEARS:
        np.save(tmp_path / 'store' / f'{y}.npy', np.stack([smooth(rng, 14) for _ in 'uv'], 1).astype(np.float16) if y in (2014, 2015, 2016, 2017, 2024, 2025) else np.zeros((1, 2, 17, 73, 144), np.float16))
    out = tmp_path / 'results'
    out.mkdir()
    (out / 'fitted.json').write_text((windtest.OUT / 'fitted.json').read_text())
    for a, b, c in ((am, 'HOME', tmp_path), (windtest, 'OUT', out), (ff, 'OUT', out / 'formers'), (ff, 'STORE', tmp_path / 'store'), (ff, 'GPU', torch.device('cpu')), (ff, 'LOOK', 2), (ff, 'LOOKS', (8, 27)), (ff, 'PER_CASE', 2),
                    (ff, 'BATCH', 4), (am, 'SIZES', (8, 27)), (am, 'CORES', 2), (am, 'ARCHIVE', {'12 days': ((2016,), 3), '18 years': ((2014, 2015, 2016), 1)})):
        monkeypatch.setattr(a, b, c)
    monkeypatch.setitem(ff.SHAPES, 'base', TINY)
    return tmp_path


def test_both_kinds_of_files_are_read(tmp_path):
    a = smooth(np.random.default_rng(1), 365)
    packed = np.round((a - 5) / .01).astype(np.int16)
    axes = dict(level=windtest.winds.LEVELS.astype('f4'), lat=windtest.winds.LAT.astype('f4'), lon=windtest.winds.LON.astype('f4'))
    old, new = tmp_path / 'uwnd.1999.nc', tmp_path / 'vwnd.1999.nc'
    with netcdf_file(str(old), 'w') as f:
        for k, v in dict(axes, time=np.arange(365.)).items():
            f.createDimension(k, len(v))
            f.createVariable(k, 'f4', (k,))[:] = v
        x = f.createVariable('uwnd', 'i2', ('time', 'level', 'lat', 'lon'))
        x[:] = packed
        x.scale_factor, x.add_offset, x.missing_value = .01, 5., np.int16(32766)
    with h5py.File(new, 'w') as f:
        for k, v in axes.items():
            f[k] = v
        x = f.create_dataset('vwnd', data=packed, compression='gzip', compression_opts=1)
        x.attrs.update(scale_factor=np.float32([.01]), add_offset=np.float32([5]), missing_value=np.int16([32766]))
    for p in (old, new):
        assert np.allclose(am.raw(p), a, atol=.006)
    with h5py.File(new, 'r+') as f:
        f['vwnd'][3, 2, 1, 0] = 32766
    with pytest.raises(ValueError):
        am.raw(new)


def test_same_fields_everywhere(made_up, monkeypatch, tmp_path):
    a, home = np.load(made_up / 'store' / '2016.npy').astype(float), tmp_path / 'wind'
    home.mkdir()
    for v, k in (('u', 0), ('v', 1)):
        np.save(home / f'{v}-2016-0003.npy', a[3, k].astype(np.float32))
    monkeypatch.setattr(windtest.winds, 'HOME', home)
    m, M = ff.Maps((2016,)), am.patches((2016,), 6, 'south')
    x, c, w = m.fields(torch.tensor([3]), torch.tensor([6 * 3 + 2]), torch.tensor([24 * 4]))
    S, old = windtest.patch((2016, 3), 6, 'south', 240)
    X, C = nets.flat(S)
    assert np.allclose(w[0], old, atol=1e-3) and np.allclose(c[0], C) and np.allclose(x[0], X - X.mean(0), atol=1e-4)
    z = old - old.mean(0)
    assert np.allclose(M[:, 3 * 6 + 4], (z / np.sqrt((z ** 2).mean())).ravel(), atol=1e-3)
    assert np.allclose(maps.fields((2016,), 6, 'south')[:, 4], M[:, 3 * 6 + 4], atol=1e-3)


def test_errors_and_cut(made_up):
    Y = am.patches((2017,), 4, 'north')
    two = am.families(am.patches((2014, 2015), 4, 'north'), 4, 'north')
    q = np.random.default_rng(0).permutation(len(Y) // 2)
    tr, te = windtest.pairs(q[:30]), windtest.pairs(q[30:130])
    assert np.isclose(am.errors(two[1], Y, tr, te).mean(), maps.errors([K for K, _ in two[1]], Y, tr, te))
    S = am.places_of('north')
    L, B = windtest.laws.wind(S, S, 1.), windtest.laws.wind(S, S, 1., part='leak')
    law, leak = windtest.kernels(S)
    s = am.shares()[(int(windtest.winds.LEVELS[4]), 'north')]
    A, W = (1 - s) * sum(law) / 8, s * sum(leak) / 8
    cut = np.linalg.solve(A + W + 1e-3 * np.eye(len(A)), A).T
    rng = np.random.default_rng(1)
    good, bad = (np.linalg.cholesky(K + 1e-9 * np.eye(len(K))) @ rng.normal(size=len(K)) for K in (L, B))
    keep = lambda w: ((w - cut @ w) ** 2).sum() / (w ** 2).sum()                                      # noqa: E731
    assert keep(good) < .02 and keep(bad) > .3 and np.allclose(two[0][0][1], cut @ two[0][0][0])


def test_law_holds_inside_the_network():
    torch.manual_seed(0)
    x, w, q, case, leak = torch.randn(1, 9, 2).double(), torch.randn(1, 9, 2).double(), torch.randn(4, 2).double(), torch.tensor([7]), torch.tensor([.3]).double()
    for kind in ff.KINDS:
        net = ff.Fields(kind, **TINY).double()
        div = []
        for p in q:
            J = torch.autograd.functional.jacobian(lambda v: net(x, w, case, v[None, None], leak)[0, 0], p)
            div.append(float(abs(J[0, 0] + J[1, 1]) / J.abs().max()))
        assert max(div) < 1e-9 if kind == 'exact' else max(div) > 1e-4


def test_training_gradients_are_right():
    """The wind of `exact` and `open` is itself a derivative, so training differentiates twice. Compared with numerical differences for weights of every kind."""
    torch.manual_seed(1)
    x, w, q, y, case, leak = torch.randn(2, 9, 2).double(), torch.randn(2, 9, 2).double(), torch.randn(2, 5, 2).double(), torch.randn(2, 5, 2).double(), torch.tensor([7, 30]), torch.tensor([.3, .1]).double()
    for kind in ff.KINDS:
        net = ff.Fields(kind, **TINY).double()
        loss = lambda: ((net(x, w, case, q, leak) - y) ** 2).mean()                                 # noqa: E731,B023
        grads = torch.autograd.grad(loss(), list(net.parameters()), allow_unused=True)
        for (name, p), g in zip(net.named_parameters(), grads):
            if g is None:                                                                            # the constant of a stream function has no wind
                assert kind != 'free' and name == 'out.bias'
                continue
            d = torch.randn_like(p)
            with torch.no_grad():
                p += 1e-5 * d
                a = float(loss())
                p -= 2e-5 * d
                b = float(loss())
                p += 1e-5 * d
            assert np.isclose(float((g * d).sum()), (a - b) / 2e-5, rtol=1e-3, atol=1e-8), (kind, name)


def test_from_beginning_to_end(made_up, monkeypatch, capsys):
    cells = am.CELLS
    monkeypatch.setattr(am, 'CELLS', cells[:6])
    am.forecast(am.CELLS, tuple(am.ARCHIVE), windtest.OUT / 'maps-archive.json')
    for kind in ff.KINDS:
        for start in (0, 1):
            ff.train(kind, '12 days', start)
            ff.test(kind, '12 days', start)
    real, calls = ff.write, []

    class Stop(Exception):
        pass

    def stop(path, z):
        real(path, z)
        if path.name.startswith('state'):
            raise Stop
    (made_up / 'store' / 'base-exact-12-days-0.pt').rename(made_up / 'whole.pt')
    monkeypatch.setattr(ff, 'write', stop)
    with pytest.raises(Stop):
        ff.train('exact', '12 days', 0)
    monkeypatch.setattr(ff, 'write', real)
    ff.train('exact', '12 days', 0)
    a, b = (torch.load(p, weights_only=False) for p in (made_up / 'whole.pt', made_up / 'store' / 'base-exact-12-days-0.pt'))
    assert np.allclose([e for _, e in a['seen']], [e for _, e in b['seen']], atol=1e-4) and not calls                 # stopped and continued: the same
    ff.bar()
    z = json.loads((windtest.OUT / 'formers' / 'interpolation.json').read_text())
    y = json.loads((windtest.OUT / 'formers' / 'base-free-12-days-0.json').read_text())
    assert z['case'] == y['case'] and z['lon'] == y['lon'] and len(z['error']['8']) == 12 and np.isfinite(z['error']['27']).all()
    assert np.mean(z['error']['27']) < np.mean(y['error']['27'])                                       # four steps of training are no match for interpolation
    formerjudge.main(windtest.OUT)
    assert 'not complete' in capsys.readouterr().out


def made_rows(cost, opened, weak=1.):
    """cost: per archive, how much more error the law gives at 135 stations"""
    rng, out, told = np.random.default_rng(0), [], {}
    floor = np.exp(rng.uniform(np.log(.02), np.log(.3), 51))
    for a in am.ARCHIVE:
        for n in am.SIZES:
            for c in range(51):
                free = .5 * (8 / n) ** 1.2
                law = free + floor[c] * (n / 135) ** .5 * cost[a]
                told[a, n, c] = (law, free)
                for kind, e in (('free', free * weak), ('exact', law * weak), ('open', opened * weak * min(free, law))):
                    out += [dict(shape='base', kind=kind, archive=a, start=s, n=n, case=c, error=e * np.exp(.01 * rng.normal())) for s in (0, 1)]
                if a == '18 years':
                    out.append(dict(shape='-', kind='interpolation', archive=a, start=0, n=n, case=c, error=free))
    return pd.DataFrame(out), told


def test_judge_says_yes_and_no():
    one = {a: 1. for a in am.ARCHIVE}
    v = formerjudge.judge(*made_rows(one, 1.02), 'base')
    assert v['check'] and all(v[k] for k in v if k[0] in '123')
    t, told = made_rows({a: -.3 for a in am.ARCHIVE}, 1.1, 1.3)
    v = formerjudge.judge(t, {k: (.5, .4 + .001 * k[2]) for k in told}, 'base')
    assert not v['check'] and not any(v[k] for k in v if k[0] in '123')
