"""The four criteria for the forecast from maps (CRITERIA.md), one by one.   python mapsjudge.py      reads results/winds/nets-2/*.json and the forecasts maps-small.json, maps-large.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import turning
import windtest

CASE = ['level', 'band']


def rows(folder, shape):
    return pd.DataFrame([r for p in sorted(Path(folder).glob(shape + '-*.json')) for r in json.loads(p.read_text())['rows']])


def told(path, kind='own kernel'):
    return pd.Series({(c['level'], c['band']): c[kind]['turn'] for c in json.loads(Path(path).read_text())['cases']})


def turns(t):
    """Stations from which the network with the law stays behind the free one, per case, inside the sizes tested"""
    m, n = t.groupby(CASE + ['n', 'net']).error.mean().unstack(), np.array(sorted(t.n.unique()))
    return pd.Series({k: turning.crossing(n, g['exact'], g['free']) for k, g in m.groupby(level=[0, 1])}).clip(n[0], n[-1])


def near(a, b):
    """Share of the cases in which a is within a factor of two of b"""
    return float(np.mean(np.abs(np.log2(a / b)) <= 1 + 1e-9))


def costs(t, forecast):
    """Error beyond the better of the two networks in hindsight, in per cent, averaged over cases and sizes, for several ways to choose"""
    m = t.groupby(CASE + ['n', 'net']).error.mean().unstack()
    best, n = np.log(m[['exact', 'free']].min(axis=1)), m.index.get_level_values('n').to_numpy()

    def cost(e):
        return 100 * float(np.exp((np.log(pd.Series(np.asarray(e), m.index)) - best).groupby(level=[0, 1]).mean().mean()) - 1)
    w = t.pivot_table(index=CASE + ['n', 'year', 'record', 'sector'], columns='net', values=['error', 'held'])
    fifth = pd.Series(np.where(w[('held', 'exact')] <= w[('held', 'free')], w[('error', 'exact')], w[('error', 'free')]), w.index).groupby(level=[0, 1, 2]).mean().reindex(m.index)
    law = n < forecast.reindex(m.index.droplevel('n')).to_numpy()
    out = {'forecast': cost(np.where(law, m['exact'], m['free'])), 'a fifth of the stations': cost(fifth), 'always the law': cost(m['exact']), 'never': cost(m['free'])}
    if 'open' in m:
        out['opened law'] = cost(m['open'])
    return out


def judge(small, forecast, five, large=None, forecast_large=None):
    """-> measured turning points and the four criteria. A criterion is None as long as its networks are missing."""
    r = turns(small)
    lo, hi = small.n.min(), small.n.max()
    f, v = forecast.reindex(r.index).clip(lo, hi), five.reindex(r.index).clip(lo, hi)
    one = max((near(r * 0 + k, r), -k) for k in range(int(lo), int(hi) + 1))
    c = costs(small, forecast)
    a = dict(within_two=near(f, r), rank=float(f.corr(r, 'spearman')), five_numbers=near(v, r), one_number=one[0], that_number=-one[1])
    a['met'] = bool(a['within_two'] >= .8 and a['rank'] >= .75 and a['within_two'] > max(a['five_numbers'], a['one_number']))
    b = dict(c, met=bool(c['forecast'] <= 5 and c['forecast'] < c['a fifth of the stations']))
    out = {'cases': len(r), 'fields per case': int(small.groupby(CASE + ['n', 'net']).size().min()), '1 turning point': a, '2 decision': b, '3 larger network': None, '4 opened law': dict(cost=c['opened law'], met=bool(c['opened law'] <= 0))}
    t = pd.DataFrame({'measured': r, 'forecast': f, 'five numbers': v})
    if large is not None and len(large):
        q = turns(large)
        g = forecast_large.reindex(q.index).clip(large.n.min(), large.n.max())
        out['3 larger network'] = dict(within_two=near(g, q), rank=float(g.corr(q, 'spearman')), cost=costs(large, forecast_large), met=bool(near(g, q) >= .7))
        t['larger, measured'], t['larger, forecast'] = q, g
    return t, out


def main(out=windtest.OUT):
    need = {'small': (51, (8, 12, 18, 27, 40, 60, 90, 135)), 'large': (51, (12, 27, 60, 135))}
    t = {s: rows(out / 'nets-2', s) for s in need}
    for s, (cases, sizes) in need.items():
        got = sorted(t[s].n.unique()) if len(t[s]) else []
        if list(got) != list(sizes) or t[s].groupby(CASE).ngroups != cases:
            print('not complete: %s networks, sizes %s' % (s, [int(v) for v in got]))
            if s == 'small':
                raise SystemExit(1)
            t[s] = None
    five = pd.Series({(z['level'], z['band']): z['hurts'] for z in json.loads((out / 'expected.json').read_text())})
    table, v = judge(t['small'], told(out / 'maps-small.json'), five, t['large'], told(out / 'maps-large.json') if t['large'] is not None else None)
    print(table.round(1).to_string())
    print(json.dumps(v, indent=1))
    table.round(3).rename_axis(CASE).reset_index().to_csv(out / 'nets-2-turns.csv', index=False)
    (out / 'nets-2-verdict.json').write_text(json.dumps(v, indent=1))
    for k in ('1 turning point', '2 decision', '3 larger network', '4 opened law'):
        print(k, '-' if v[k] is None else 'met' if v[k]['met'] else 'missed')


if __name__ == '__main__':
    main(*(Path(a) for a in sys.argv[1:2]))
