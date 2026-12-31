"""The three criteria for turning points in a room (CRITERIA.md).   python judge.py empty | furnished"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

import turns_show
from curves import OUT

LEAST, PER_CELL = 6., 3.


def verdict(room):
    t = turns_show.table(room)
    a = np.load(OUT / f'{room}.npz')
    volume = {int(c): ConvexHull(a[f'R{c}']).volume for c in a['positions']}
    t['rule'] = [PER_CELL * volume[p] / (343 / b / 2) ** 3 for p, b in zip(t.position, t.band)]
    m, near = np.clip(t.measured, LEAST, t.most), {}
    for name in ('guess', 'rule'):
        g = np.clip(t[name], LEAST, t.most)
        near[name] = float((np.abs(np.log2(g / m)) <= 1).mean()), float(pd.Series(g).corr(m, 'spearman'))
    w = pd.DataFrame([json.loads(p.read_text()) for p in sorted((OUT / f'{room}-worth').glob('*.json'))])
    w['gain'] = 10 * np.log10(w.found / np.minimum(w.closed, w.generic))
    rng, gain = np.random.default_rng(0), {}
    for b, g in w.groupby('band'):
        x = g.gain.to_numpy()
        boot = x[rng.integers(0, len(x), (4000, len(x)))].mean(1)
        gain[int(b)] = [float(x.mean()), *np.quantile(boot, [.025, .975]).tolist()]
    out = dict(room=room, cells=len(t), pilot=dict(within_two=near['guess'][0], rank=near['guess'][1], met=near['guess'][0] >= .75 and near['guess'][1] >= .7),
               three_per_cell=dict(within_two=near['rule'][0], rank=near['rule'][1], met=near['rule'][0] >= .75), found_source_dB=gain | {'met': all(v[2] < 0 for v in gain.values())})
    return t, out


if __name__ == '__main__':
    t, out = verdict(sys.argv[1])
    t.to_csv(OUT / f'{sys.argv[1]}-turns.csv', index=False)
    (OUT / f'{sys.argv[1]}-verdict.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
