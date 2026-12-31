"""The four criteria for the wind maps (CRITERIA.md).   python windjudge.py measured | tried"""
import json
import sys

import numpy as np
import pandas as pd

import turning
import windtest

LEAST, MOST = 5., 300.


def verdict(where, seed=0):
    n, rng, rows, right = np.array(windtest.SIZES), np.random.default_rng(seed), [], []
    fields = windtest.seen(where)
    for z in json.loads((windtest.OUT / 'expected.json').read_text()):
        f = fields.get((z['level'], z['band']))
        if f is None:
            continue
        c, m = np.array(z['curve']), f.mean(0)
        boot = [f[i].mean(0) for i in rng.integers(0, len(f), (400, len(f)))]
        turn = [turning.crossing(n, b[:, 0], b[:, 1]) for b in boot]
        ratio = np.log(np.array([b[:, 0] / b[:, 1] for b in boot]))
        low, high = np.quantile(ratio, [.025, .975], 0)
        clear = (low > 0) | (high < 0)
        right += [(z['level'], z['band'], int(k), bool(np.sign(np.log(m[j, 0] / m[j, 1])) == np.sign(np.log(c[j, 1] / c[j, 2])))) for j, k in enumerate(n) if clear[j]]
        point = turning.crossing(n, m[:, 0], m[:, 1])
        at = np.flatnonzero((n <= max(point, n[0])) & (n <= 90))[-1]
        rows.append(dict(level=z['level'], band=z['band'], fields=len(f), share=z['share'], measured=point, low=np.quantile(turn, .1, method='nearest'), high=np.quantile(turn, .9, method='nearest'), expected=z['hurts'],
                         alarm=float((f[:, at, 2] > np.log(20)).mean()), off_law=np.abs(np.log2(m[:, 0] / c[:, 1])).max(), off_free=np.abs(np.log2(m[:, 1] / c[:, 2])).max()))
    t = pd.DataFrame(rows)
    m, e = np.clip(t.measured, LEAST, MOST), np.clip(t.expected, LEAST, MOST)
    far = np.abs(np.log2(e / m))
    late, early = t.measured >= 40, t.measured < 20
    r = np.array([v[3] for v in right])
    out = dict(cells=len(t), turning_point=dict(within_two=float((far <= 1).mean()), within_one_and_a_half=float((far <= np.log2(1.5)).mean()), rank=float(m.corr(e, 'spearman')), median_log2=float(np.log2(e / m).median()),
                                              rival_constant_within_two=float((np.abs(np.log2(np.median(m) / m)) <= 1).mean()), rival_constant_within_one_and_a_half=float((np.abs(np.log2(np.median(m) / m)) <= np.log2(1.5)).mean())),
               winner=dict(clear=len(r), right=float(r.mean())), alarm_before_harm=dict(cells=int(late.sum()), median=float(t.alarm[late].median()), share_80=float((t.alarm[late] >= .8).mean())),
               harm_before_alarm=dict(cells=int(early.sum()), median=float(t.alarm[early].median())))
    return t, out


if __name__ == '__main__':
    t, out = verdict(sys.argv[1])
    pd.set_option('display.width', 200)
    print(t.round(2).to_string(index=False))
    print(json.dumps(out, indent=1))
    t.to_csv(windtest.OUT / f'{sys.argv[1]}-turns.csv', index=False)
    (windtest.OUT / f'{sys.argv[1]}-verdict.json').write_text(json.dumps(out, indent=1))
