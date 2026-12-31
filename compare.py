"""Measured against expected: learning curves and the number of microphones at which exact physics stops paying.   python compare.py furnished [pilot]"""
import json
import math
import sys

import numpy as np
import pandas as pd

from curves import OUT


def crossing(n, a, b):
    """First size from which `a` stays worse than `b` (log-linear between sizes). 0: worse from the start; inf: never within the tested sizes."""
    n, d = np.asarray(n, float), np.log(np.asarray(a) / np.asarray(b))
    better = np.flatnonzero(d <= 0)
    if not len(better):
        return 0.
    k = better[-1]
    if k == len(n) - 1:
        return math.inf
    return float(np.exp(np.log(n[k]) + (0 - d[k]) / (d[k + 1] - d[k]) * np.log(n[k + 1] / n[k])))


def measured(room):
    t = pd.concat([pd.DataFrame(json.loads(p.read_text())).assign(position=int(p.stem.split('-')[0]), band=int(p.stem.split('-')[1])) for p in (OUT / room).glob('*.json')])
    return t.groupby(['position', 'band', 'n', 'prior']).error.mean().unstack()


def expected(room, pilot='all'):
    z = json.loads((OUT / f'{room}-expected-{pilot}.json').read_text())
    t = pd.concat([pd.DataFrame(r['rows']).assign(position=r['position'], band=r['band']) for r in z])
    return t.groupby(['position', 'band', 'n', 'prior']).error.mean().unstack(), pd.DataFrame([{k: r[k] for k in ('position', 'band', 'weight', 'noise')} for r in z]).set_index(['position', 'band'])


def main(room, pilot='all'):
    m, (e, z) = measured(room), expected(room, pilot)
    both = m.join(e, rsuffix=' expected', how='inner')
    pd.set_option('display.width', 200)
    print(both.groupby(['band', 'n']).mean()[['closed', 'closed expected', 'generic', 'generic expected']].round(3).to_string())
    rows = []
    for (c, b), g in both.groupby(level=[0, 1]):
        n = g.index.get_level_values('n')
        rows.append(dict(position=c, band=b, most=n.max(), measured=crossing(n, g['closed'], g['generic']), expected=crossing(n, g['closed expected'], g['generic expected']), **z.loc[(c, b)]))
    t = pd.DataFrame(rows)
    print(t.round(2).to_string(index=False))


if __name__ == '__main__':
    main(*sys.argv[1:])
