"""Rivers, tried on made-up files in the layout of the archive. A minute on two cores, no graphics card needed."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import cells
import judge
import rivers
import train

torch.set_num_threads(2)
GAUGES = ['%08d' % (1000000 + 7 * k) for k in range(6)]
EXTRA = (0., .4, 0., .4, 0., -.3)                                                                    # water added to or taken from the river, share of the rain


@pytest.fixture()
def made_up(tmp_path, monkeypatch):
    """Six rivers: rain goes through one store; two rivers get water from elsewhere, one loses some"""
    home, rng, days = tmp_path / 'camels-us', np.random.default_rng(0), pd.date_range('1980-01-01', '2010-12-31')
    home.mkdir()
    with zipfile.ZipFile(home / rivers.ARCHIVES[0], 'w') as z:
        for k, g in enumerate(GAUGES):
            rain = rng.exponential(12, len(days)) * (rng.random(len(days)) < .3)
            season = np.cos(2 * np.pi * (days.dayofyear.to_numpy() - 200) / 365)
            store, q = 0., np.empty(len(days))
            for t in range(len(days)):
                store += rain[t] * (.5 + EXTRA[k])
                q[t] = .1 * store
                store -= q[t]
            area = 1e8 * (k + 1)
            w = pd.DataFrame(dict(y=days.year, m=days.month, d=days.day, h=12, dayl=40000., prcp=rain.round(2), srad=(200 + 100 * season).round(2), swe=0., tmax=(15 + 10 * season).round(2), tmin=(5 + 10 * season).round(2), vp=800.))
            if k == 2:
                w = w.drop(index=[100, 101])                                                            # two days without weather
            z.writestr(rivers.ROOT + f'basin_mean_forcing/daymet/01/{g}_lump_cida_forcing_leap.txt', f'  44.0\n 300.00\n{area:.0f}\nYear Mnth Day Hr dayl(s) prcp(mm/day) srad(W/m2) swe(mm) tmax(C) tmin(C) vp(Pa)\n' + w.to_csv(sep=' ', header=False, index=False))
            f = pd.DataFrame(dict(g=g, y=days.year, m=days.month, d=days.day, q=(q / 1000 * area / 86400 / .028316846592).round(4), a='A'))
            if k == 4:
                f.loc[f.y == 1995, ['q', 'a']] = [-999., 'M']
            z.writestr(rivers.ROOT + f'usgs_streamflow/01/{g}_streamflow_qc.txt', f.to_csv(sep=' ', header=False, index=False))
        z.writestr(rivers.ROOT + 'basin_metadata/gauge_information.txt', 'HUC_02\tGAGE_ID\tNAME\tLAT\tLONG\tAREA\n' + ''.join(f'01\t{g}\tn\t44\t-70\t{100 * (k + 1) * (1.3 if k == 5 else 1):.2f}\n' for k, g in enumerate(GAUGES)))
    for part, names in {**rivers.STATIC, 'topo': (*rivers.STATIC['topo'], 'area_geospa_fabric')}.items():
        t = pd.DataFrame({c: rng.uniform(1, 2, 6) for c in names}, pd.Index(GAUGES, name='gauge_id'))
        if part == 'clim':
            t['pet_mean'] = 2.6
        if part == 'topo':
            t['area_gages2'] = t['area_geospa_fabric'] = [100. * (k + 1) for k in range(6)]
        t.to_csv(home / f'camels_{part}.txt', sep=';')
    monkeypatch.setattr(rivers, 'HOME', home)
    monkeypatch.setattr(rivers, 'STORE', home / 'store')
    monkeypatch.setattr(rivers, 'HERE', tmp_path)
    monkeypatch.setattr(rivers.places, 'ready', lambda *a: None)
    monkeypatch.setattr(train, 'OUT', tmp_path / 'results')
    monkeypatch.setattr(train, 'GPU', torch.device('cpu'))
    (tmp_path / 'basins.txt').write_text('\n'.join(GAUGES) + '\n')
    rivers.build(home / 'store' / 'rivers.npz')
    return rivers.load(home / 'store' / 'rivers.npz')


def test_reader(made_up):
    d = made_up
    assert rivers.choose() == GAUGES[:5]                                                             # the sixth has a published area 30 per cent too large
    assert d['flow'].shape == (6, len(rivers.DAYS)) and d['weather'].shape == (6, len(rivers.DAYS), 5) and not np.isnan(d['weather']).any()
    y = rivers.within('1995-01-01', '1995-12-31')
    assert np.isnan(d['flow'][4, y]).all() and np.isfinite(d['flow'][3]).all()
    b, strain = rivers.balance(d, rivers.training(9, 0))
    allowed = 1 - rivers.kept(2.6 / d['weather'][:, rivers.training(9, 0), 0].mean(1))
    assert np.allclose(strain, b / (1 - allowed)) and ((strain >= 1) == (b + allowed >= 1)).all()
    assert np.allclose(b + allowed, .5 + np.array(EXTRA), atol=.02)                                   # the made-up shares of the rain come back
    assert np.isnan(rivers.balance(d, y)[0][4])
    assert [len(rivers.training(v, 1)) for v in (1, 3, 9)] == [365, 1096, 3288]
    assert abs(rivers.kept(1e-6)) < 2e-3 and abs(rivers.kept(1e3) - 1) < 2e-3


def test_water_is_neither_made_nor_lost():
    torch.manual_seed(0)
    x, rain, river = torch.randn(3, 4, 50, 7), torch.rand(3, 4, 50) * 20, torch.randint(9, (3, 4))
    for inflow in (None, torch.rand(3, 9)):
        net = cells.Stores(3, 7, width=8, inflow=inflow)
        gone, c, water = net(x, rain, river, everything=True)
        assert torch.allclose(gone.sum((2, 3)) + c.sum(-1), water.sum((2, 3)), rtol=1e-4) and (gone >= 0).all()
        assert water.shape[-1] == (1 if inflow is None else 2)
        if inflow is None:
            assert (net(x, rain, river).cumsum(-1) <= rain.cumsum(-1) + 1e-3).all()
        else:
            assert torch.allclose(water[..., 1], inflow.clamp(min=.01).gather(1, river)[..., None].expand(3, 4, 50), rtol=1e-4)
        a = net(x, rain, river)
        net.chunk = 20
        b = net(x, rain, river)
        assert torch.allclose(a, b)
        g = torch.autograd.grad(b.sum(), net.W)[0]
        net.chunk = 0
        assert torch.allclose(g, torch.autograd.grad(net(x, rain, river).sum(), net.W)[0], rtol=1e-3)


def test_own_adam_is_adam():
    torch.manual_seed(0)
    a = torch.randn(1, 5, 4, requires_grad=True)
    b, A = a.detach().clone().requires_grad_(), torch.randn(5, 4)
    mine, theirs = cells.Adam([a], torch.tensor([.01])), torch.optim.Adam([b], .01)
    for _ in range(30):
        for p in (a, b):
            (((p[0] - A) ** 2).mean() * .1).backward()
        mine.step(1.), theirs.step(), theirs.zero_grad()
    assert torch.allclose(a, b, atol=1e-6)


def test_side_by_side_is_the_same_as_alone_and_a_restart_changes_nothing(made_up, monkeypatch):
    monkeypatch.setattr(train, 'BATCH', 3), monkeypatch.setattr(train, 'WARM', 20), monkeypatch.setattr(train, 'SCORED', 20)
    real = cells.Stores.__init__
    monkeypatch.setattr(cells.Stores, '__init__', lambda self, m, n, width=64, **k: real(self, m, n, 6, **k))
    D, s = train.Data(made_up), rivers.STORE / 'state.pt'
    two, one = train.fit('open', D, 3, [0, 1], [1e-2, 3e-3], 6, s), train.fit('open', D, 3, [1], [3e-3], 6, s)
    assert torch.allclose(two.W[1], one.W[0], atol=1e-5) and torch.allclose(two.size[1], one.size[0], atol=1e-5) and not torch.allclose(two.W[0], two.W[1], atol=1e-3)
    for kind, starts in (('exact', [0, 1]), ('free', [0])):
        whole = train.fit(kind, D, 9, starts, [1e-3] * len(starts), 6, s)
        real_save, kept = train.saved, []

        class Stop(Exception):
            pass

        def stop(path, write):
            real_save(path, write)
            raise Stop
        monkeypatch.setattr(train, 'saved', stop)
        source = train.fit.__code__
        monkeypatch.setattr(train.fit, '__code__', source.replace(co_consts=tuple(3 if c == 1000 else c for c in source.co_consts)))
        with pytest.raises(Stop):
            train.fit(kind, D, 9, starts, [1e-3] * len(starts), 6, s)
        monkeypatch.setattr(train, 'saved', real_save)
        again = train.fit(kind, D, 9, starts, [1e-3] * len(starts), 6, s)
        monkeypatch.setattr(train.fit, '__code__', source)
        for a, b in zip(whole.parameters(), again.parameters()):
            assert torch.allclose(a, b, atol=1e-6)
        assert not s.exists() and not kept


def test_from_beginning_to_end(made_up, monkeypatch, capsys):
    monkeypatch.setattr(train, 'BATCH', 2), monkeypatch.setattr(train, 'WARM', 30), monkeypatch.setattr(train, 'SCORED', 30)
    monkeypatch.setattr(train, 'STEPS', (1, 2)), monkeypatch.setattr(train, 'TRIAL', 1), monkeypatch.setattr(train, 'RATES', (1e-3, 1e-2))
    monkeypatch.setattr(rivers, 'CHOICE', ('1981-01-01', '1982-06-30')), monkeypatch.setattr(rivers, 'TEST', ('1994-06-01', '1996-06-30'))
    real = cells.Stores.__init__
    monkeypatch.setattr(cells.Stores, '__init__', lambda self, m, n, width=64, **k: real(self, m, n, 4, **k))
    D = train.Data(made_up)
    for kind in train.KINDS:
        train.run(kind, 9, D)
        z = np.load(train.OUT / f'{kind}-9.npz')
        assert z['mse'].shape == (5, 6) and np.isfinite(z['nse']).all() and z['inflow'].shape == ((5, 6) if kind == 'open' else (0,))
        assert np.load(rivers.STORE / f'{kind}-9.npz')['sim'].shape == (5, 6, len(rivers.within(*rivers.TEST)))
    train.run('free', 9, D)
    judge.main(train.OUT)
    out = capsys.readouterr().out
    assert 'free-9.npz is there' in out and 'CHECK FAILED' in out and json.loads((train.OUT / 'verdict.json').read_text())['9']['left out'] == 0


def test_learning_finds_the_missing_water(made_up, monkeypatch):
    """Two of the six rivers carry 1.3 times their rain. The exact stores cannot; opened ones can, although they start without inflow here"""
    monkeypatch.setattr(train, 'BATCH', 12), monkeypatch.setattr(train, 'WARM', 60), monkeypatch.setattr(train, 'SCORED', 60)
    real = cells.Stores.__init__
    monkeypatch.setattr(cells.Stores, '__init__', lambda self, m, n, width=64, **k: real(self, m, n, 8, **k))
    d = dict(made_up)
    d['flow'] = d['flow'] * np.where(np.array(EXTRA) > .3, 1.3 / .9, 1)[:, None].astype(np.float32)
    D, days = train.Data(d), rivers.within('1989-10-01', '1991-09-30')
    e = {k: train.score(train.simulate(train.fit(k, D, 9, [0], [3e-2], 120, rivers.STORE / f'{k}.pt'), D, days), d, days)[0][0] for k in ('exact', 'open')}
    much = np.array(EXTRA) > .3
    assert (e['exact'][much] > 1.5 * e['open'][much]).all()
    s = rivers.balance(d, rivers.training(9, 0))[1]
    assert (s[much] > 1).all() and (s[~much] < .5).all()


def test_judge_says_yes_and_no():
    rng = np.random.default_rng(0)
    strain, base = rng.normal(.1, .3, 536), rng.uniform(.5, 2, 536)
    noise = lambda s: np.exp(rng.normal(0, s, (5, 536)))                                              # noqa: E731
    mse = dict(free=base * noise(.05), exact=base * np.exp(np.clip(strain, 0, None)) * noise(.05), open=base * noise(.05))
    v = judge.verdict(strain, mse, {k: 1 - m / m.mean() * .2 for k, m in mse.items()})
    assert all(v[k] for k in ('check', '1 missing water', '2 rank', '3 lost water', '4 opened'))
    mse = dict(free=base * noise(.05), exact=base * np.where(np.abs(strain) > .1, 1.3, .9) * noise(.05), open=base * 3 * noise(.05))
    v = judge.verdict(strain, mse, {k: 1 - m / m.mean() * .5 for k, m in mse.items()})
    assert not any(v[k] for k in ('check', '3 lost water', '4 opened'))
