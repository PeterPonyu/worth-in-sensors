"""The three criteria for the networks (CRITERIA.md).   python netjudge.py 2020-2021-2023 | 2022-dev"""
import json
import sys

import numpy as np
import pandas as pd

import turning
import windtest


def cases(name):
    """Mean error of every kind of network per case (height and belt) and size, over its fields."""
    t = pd.DataFrame(json.loads((windtest.OUT / f'nets-{name}.json').read_text()))
    return t.groupby(['level', 'band', 'n', 'net']).error.mean().unstack()


def turns(m, kind):
    """Stations from which networks of this kind stay behind the free ones, per case."""
    return {k: turning.crossing(g.index.get_level_values('n'), g[kind], g['free']) for k, g in m.groupby(level=[0, 1])}


def verdict(name):
    m = cases(name)
    n = sorted(m.index.get_level_values('n').unique())
    told = {(z['level'], z['band']): z['hurts'] for z in json.loads((windtest.OUT / 'expected.json').read_text())}
    t = pd.DataFrame({k: turns(m, k) for k in m.columns if k != 'free'}).assign(expected=pd.Series(told))
    c = t.clip(n[0], n[-1])
    near = lambda a, b: float((np.abs(np.log2(a / b)) <= 1).mean())                                                                                    # noqa: E731
    ratio = {k: np.exp(np.log(m[k] / m[b]).groupby(level='n').mean()).round(3).to_dict() for k, b in (('exact', 'free'), ('soft', 'free'), ('open', 'free'))}
    against = np.exp(np.log(m.open / m.exact).groupby(level='n').mean())
    last = m.xs(n[-1], level='n')
    out = dict(cases=len(t), sizes=[int(v) for v in n],
               turning_point=dict(within_two=near(c.exact, c.expected), rank=float(c.exact.corr(c.expected, 'spearman')), one_number=near(c.exact, c.exact.median()), median=float(c.exact.median())),
               soft=dict(later=float((c.soft > c.exact).mean()), worse_at_the_end=float((last.soft > last.free).mean()), median=float(c.soft.median())),
               opened=dict(against_exact=against.round(3).to_dict(), against_free=ratio['open']), error_against_free=ratio)
    q = out['turning_point']
    q['met'] = q['within_two'] >= .7 and q['rank'] >= .6 and q['within_two'] > q['one_number']
    out['soft']['met'] = out['soft']['later'] >= .75 and out['soft']['worse_at_the_end'] >= .6
    out['opened']['met'] = bool((against < 1).all()) and all(v < 1 for k, v in ratio['open'].items() if k <= 60) and ratio['open'][n[-1]] <= 1.15
    return t, out


if __name__ == '__main__':
    t, out = verdict(sys.argv[1])
    print(t.round(1).to_string())
    print(json.dumps(out, indent=1))
    t.round(3).reset_index(names=['level', 'band']).to_csv(windtest.OUT / f'nets-{sys.argv[1]}-turns.csv', index=False)
    (windtest.OUT / f'nets-{sys.argv[1]}-verdict.json').write_text(json.dumps(out, indent=1))
