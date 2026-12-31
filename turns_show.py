"""Rooms: measured turning points with their uncertainty, and the ones predicted from a pilot of 24 microphones.   python turns_show.py furnished"""
import json
import sys

import numpy as np
import pandas as pd

from curves import OUT
from turning import crossing


def table(room, seed=0):
    rng, rows = np.random.default_rng(seed), []
    for p in sorted((OUT / f'{room}-turns').glob('*.json')):
        z = json.loads(p.read_text())
        t = pd.DataFrame(z['measured'], columns=['n', 'fold', 'order', 'prior', 'error', 'energy', 'evidence'])
        e = t.pivot_table(index=['fold', 'order'], columns=['prior', 'n'], values=['error', 'energy'])
        n = np.array(sorted(t.n.unique()))
        A, B, W = (e[v].to_numpy() for v in (('error', 'closed'), ('error', 'generic'), ('energy', 'closed')))
        ok = ~np.isnan(A).any(1)
        A, B, W = A[ok], B[ok], W[ok]
        point = crossing(n, A.sum(0) / W.sum(0), B.sum(0) / W.sum(0))
        boot = [crossing(n, A[i].sum(0), B[i].sum(0)) for i in rng.integers(0, len(A), (400, len(A)))]
        guess = []
        for g in z['guess']:
            c = pd.DataFrame(g['rows'], columns=['n', 'prior', 'error']).groupby(['prior', 'n']).error.mean()
            guess.append(crossing(c['closed'].index, c['closed'], c['generic']))
        rows.append(dict(position=z['position'], band=z['band'], microphones=z['microphones'], most=n[-1], measured=point, low=np.quantile(boot, .1, method='nearest'), high=np.quantile(boot, .9, method='nearest'),
                         guess=np.median(guess), **{f'guess{k}': v for k, v in enumerate(guess)}, off=np.median([g['off'] for g in z['guess']]), weight=np.median([g['weight'] for g in z['guess']]), noise=np.median([g['noise'] for g in z['guess']]),
                         closed=A.sum(0)[-1] / W.sum(0)[-1], generic=B.sum(0)[-1] / W.sum(0)[-1]))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    pd.set_option('display.width', 220)
    print(table(sys.argv[1]).round(2).to_string(index=False))
