"""The four criteria for the weather balloons (CRITERIA.md).   python balloonjudge.py even | odd"""
import json
import sys

import numpy as np
import pandas as pd

import balloontest
import turning


def table(name, seed=0):
    """One row per region, height and size: computed and measured ratio of the errors (law / no law), its 95 % interval over days, the opened law, the alarm."""
    rng, rows, turns = np.random.default_rng(seed), [], []
    for z in json.loads((balloontest.OUT / 'expected.json').read_text()):
        p = balloontest.OUT / name / f'{z["region"].replace(" ", "-")}-{z["height"]}.json'
        r = np.array(json.loads(p.read_text()), float) if p.exists() and z.get('curve') else np.empty((0, 7))
        if not len(r):
            continue
        c = np.array(z['curve'])
        t = pd.DataFrame(r, columns=['n', 'day', 'draw', 'law', 'free', 'open', 'gain']).groupby(['n', 'day']).mean()
        for n, law, free, opened in c:
            m = t.loc[n]
            i = rng.integers(0, len(m), (1000, len(m)))
            boot = np.log(m.law.to_numpy()[i].mean(1) / m.free.to_numpy()[i].mean(1))
            lo, hi = np.quantile(boot, [.025, .975])
            rows.append(dict(region=z['region'], height=z['height'], n=int(n), days=len(m), computed=np.log(law / free), measured=np.log(m.law.mean() / m.free.mean()), low=lo, high=hi,
                             opened=m.open.mean() / min(m.law.mean(), m.free.mean()), law=m.law.mean(), free=m.free.mean(), open=m.open.mean(), alarm=float((m.gain > np.log(20)).mean()), last=n == c[-1, 0]))
        q = pd.DataFrame([v for v in rows if v['region'] == z['region'] and v['height'] == z['height']])
        if len(q) > 2:
            turns.append(dict(region=z['region'], height=z['height'], most=int(q.n.max()), expected=z['hurts'], measured=turning.crossing(q.n, q.law, q.free), stations=z['stations'], share=z['share'], noise=z['noise']))
    return pd.DataFrame(rows), pd.DataFrame(turns)


def verdict(name):
    t, turns = table(name)
    clear = (t.low > 0) | (t.high < 0)
    right = np.sign(t.computed) == np.sign(t.measured)
    size = t.groupby('n').opened.mean()
    last = t[t['last']]
    out = dict(cases=len(turns), comparisons=len(t), days=int(t.days.median()),
               winner=dict(clear=int(clear.sum()), right=float(right[clear].mean())),
               benefit=dict(rank=float(t.computed.corr(t.measured, 'spearman')), off=float((t.computed - t.measured).abs().median()), measured=[float(np.exp(t.measured.min())), float(np.exp(t.measured.max()))]),
               opened={int(k): float(v) for k, v in size.items()},
               today=dict(cases=len(last), same_side=float((np.sign(last.computed) == np.sign(last.measured)).mean()), law_pays_computed=int((last.computed < 0).sum()), law_pays_measured=int((last.measured < 0).sum())))
    out['winner']['met'] = out['winner']['right'] >= .9
    out['benefit']['met'] = out['benefit']['rank'] >= .6 and out['benefit']['off'] <= .1
    out['opened_met'] = bool((size <= 1.03).all() and (size[size.index >= 40] < 1).all())
    out['today']['met'] = out['today']['same_side'] >= .8
    return t, turns, out


if __name__ == '__main__':
    t, turns, out = verdict(sys.argv[1])
    print(turns.round(2).to_string(index=False))
    print(json.dumps(out, indent=1))
    t.to_csv(balloontest.OUT / f'{sys.argv[1]}-sizes.csv', index=False)
    turns.to_csv(balloontest.OUT / f'{sys.argv[1]}-turns.csv', index=False)
    (balloontest.OUT / f'{sys.argv[1]}-verdict.json').write_text(json.dumps(out, indent=1))
