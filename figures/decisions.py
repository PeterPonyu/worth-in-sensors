"""From a few archived maps to a decision: how many days of maps the calculation needs, and the extra error of each rule for building the law in (the numbers of the table in Section 6).

The price of a rule is the extra error against the better of the two models at every size, known only in hindsight: geometric mean over sizes, then over cases.
python figures/decisions.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1])]                                                                                          # before this folder: two files are called balloons.py
import balloonjudge  # noqa: E402
import mapsjudge  # noqa: E402
import netjudge  # noqa: E402
import windtest  # noqa: E402

sys.path[:0] = [str(HERE.parent)]
from look import tell  # noqa: E402

TIMES = 2.5                                                                      # the rule of two numbers: build the law in while the error without it exceeds this many times the leak (between 2 and 2.9 by the theorem, for fields of one derivative and more)
YEARS, DAYS = '2020-2021-2023', {1: '-days1', 3: '-days3', 8: '-days8', 25: ''}
MAPS = HERE.parents[1] / 'days/results'
PRIORS = ('smooth priors', 'own kernel, plain')


def price(t, chosen):
    """Extra error in percent when the law is built in where chosen says so. t: one row for each case and size, with case, n, law, free."""
    best, got = np.log(t[['law', 'free']].min(axis=1)), np.log(np.where(chosen, t.law, t.free))
    return float(100 * (np.exp((got - best).groupby(t.case).mean().mean()) - 1))


def rules(t, **size):
    """always, never, the one size that is best for all cases together, and the sizes given."""
    one = min((price(t, t.n < v), v) for v in np.unique(np.r_[t.n, t.n + .5]))
    return dict(always=price(t, t.n > 0), never=price(t, t.n < 0), one=one[0], one_at=float(one[1]), cases=int(t.case.nunique()), sizes=len(t)) | {k: price(t, v) for k, v in size.items()}


def leak():
    return {(z['level'], z['band']): z['share'] for z in json.loads((windtest.OUT / 'expected.json').read_text())}


def two(t, share, times=TIMES):
    """The law is built in while the error of the model without it, measured at the same size, exceeds `times` the leak"""
    return {'two': t.free > times * share, 'two_from': t.free > 2 * share, 'two_to': t.free > 3 * share}


def wind():
    told, n = {(z['level'], z['band']): z['hurts'] for z in json.loads((windtest.OUT / 'expected.json').read_text())}, np.array(windtest.SIZES, float)
    t = pd.concat([pd.DataFrame(dict(case=str(k), n=n, law=f.mean(0)[:, 0], free=f.mean(0)[:, 1], turn=float(told[k]), share=leak()[k])) for k, f in windtest.seen('measured').items()], ignore_index=True)
    return rules(t, computed=t.n < t.turn, **two(t, t.share))


def balloons():
    t, fitted = balloonjudge.verdict('even')[0], {(z['region'], z['height']): z for z in json.loads((HERE.parents[1] / 'results/balloons/fitted.json').read_text())}
    share, noise = (np.array([fitted[k][v] for k in zip(t.region, t.height)]) for v in ('share', 'noise'))
    noise = noise / (1 + noise)                                                       # as a share of the variance of a reading; errors here are measured against noisy readings
    return rules(t.assign(case=t.region + t.height.astype(str)), computed=t.computed < 0, **two(t.assign(free=(t.free - noise) / (1 - noise)), share))


def networks():
    """-> prices, the table of days, and all cases computed from three days of maps."""
    t = netjudge.cases(YEARS).reset_index().rename(columns=dict(exact='law'))
    t['case'], key = t.level.astype(str) + t.band, pd.MultiIndex.from_frame(t[['level', 'band']])
    real = pd.read_csv(windtest.OUT / f'nets-{YEARS}-turns.csv').set_index(['level', 'band'])
    lo, hi = float(t.n.min()), float(t.n.max())
    size, need = {'fitted': t.n < real.expected.reindex(key).to_numpy()}, []
    near = lambda s: float((np.abs(np.log2(s.reindex(real.index).clip(lo, hi) / real.exact.clip(lo, hi))) <= 1).mean())                               # noqa: E731
    for days, name in DAYS.items():
        maps = json.loads((MAPS / f'archive-2022{name}.json').read_text())
        for prior in PRIORS:
            s = pd.Series({(c['level'], c['band']): c[prior]['turn'] for c in maps})
            need.append(dict(days=days, prior=prior, within_two=near(s), price=price(t, t.n < s.reindex(key).to_numpy())))
            if days == 3 and prior == 'smooth priors':
                size['computed'], three = t.n < s.reindex(key).to_numpy(), pd.DataFrame(dict(computed=s.reindex(real.index).clip(lo, hi), measured=real.exact.clip(lo, hi)))
    return rules(t, **size), pd.DataFrame(need), three, near(real.expected)


def further(shape):
    """Networks on the wind of 2018 and 2019 with the forecast from the maps of 2022; beside it the usual way to choose, by a fifth of the stations held out."""
    raw, told = mapsjudge.rows(windtest.OUT / 'nets-2', shape), mapsjudge.told(windtest.OUT / f'maps-{shape}.json')
    t = raw.groupby(['level', 'band', 'n', 'net']).error.mean().unstack().reset_index().rename(columns=dict(exact='law'))
    t['case'], c = t.level.astype(str) + t.band, mapsjudge.costs(raw, told)
    share = np.array([leak()[k] for k in zip(t.level, t.band)])
    out = rules(t, computed=t.n < told.reindex(pd.MultiIndex.from_frame(t[['level', 'band']])).to_numpy(), **two(t, share))
    assert abs(out['computed'] - c['forecast']) < 1e-9 and abs(out['always'] - c['always the law']) < 1e-9
    return out | dict(fifth=c['a fifth of the stations'], opened=c['opened law'])


def room(name):
    turns, rows = pd.read_csv(HERE.parents[1] / f'results/curves/{name}-turns.csv').set_index(['position', 'band']), []
    for p in sorted((HERE.parents[1] / f'results/curves/{name}-turns').glob('*.json')):
        z = json.loads(p.read_text())
        g = pd.DataFrame(z['measured'], columns=['n', 'fold', 'order', 'prior', 'error', 'energy', 'evidence']).groupby(['prior', 'n'])[['error', 'energy']].sum()
        e, k = (g.error / g.energy).unstack(0), (z['position'], z['band'])
        rows.append(pd.DataFrame(dict(case=str(k), n=e.index.to_numpy(float), law=e.closed.to_numpy(), free=e.generic.to_numpy(), guess=turns.guess[k], cube=turns.rule[k])))
    t = pd.concat(rows, ignore_index=True)
    return rules(t, computed=t.n < t.guess, cube=t.n < t.cube)


def count():
    nets, need, three, first = networks()
    systems = {'Wind maps': wind(), 'Balloons': balloons(), 'Neural networks': further('small'), 'Larger networks': further('large'), 'Furnished room': room('furnished'), 'Empty room': room('empty')}
    tell('decisions', systems=systems, earlier=nets, five_numbers=first, days={f'{r.days} {r.prior}': [r.within_two, r.price] for r in need.itertuples()})


if __name__ == '__main__':
    count()
