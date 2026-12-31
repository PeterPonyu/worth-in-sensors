"""The criteria for the transformers (CRITERIA.md), one by one.   python formerjudge.py      reads results/winds/formers/*.json and the forecast maps-archive.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import archive_maps as am
import windtest

LONG, FEW, MANY = ('3 years', '18 years'), (8, 12, 18, 27, 40), (40, 60, 90, 135)


def load(folder):
    """-> error per shape, kind, archive, size and case: mean over the fields of a case and over the starts"""
    rows = []
    for p in sorted(Path(folder).glob('*.json')):
        z = json.loads(p.read_text())
        for n, e in z['error'].items():
            m = pd.Series(e).groupby(z['case']).mean()
            rows += [dict(shape=z.get('shape', '-'), kind=z['kind'], archive=z['archive'], start=z.get('start', 0), n=int(n), case=c, error=v) for c, v in m.items()]
    return pd.DataFrame(rows)


def gain(a, b):
    """Geometric mean over the cases of a / b, per size"""
    return np.exp(np.log(a / b).groupby(level='n').mean())


def judge(t, told, shape):
    """t: table of `load`; told: {(archive, size, case): (computed error with the law, without it)}. -> verdicts for one shape"""
    e = t[t['shape'] == shape].groupby(['archive', 'kind', 'n', 'case']).error.mean()
    bar = t[t.kind == 'interpolation'].set_index(['n', 'case']).error
    get = lambda a, k: e.loc[a, k]                                                                    # noqa: E731
    out = {'shape': shape}
    against = gain(get('18 years', 'free'), bar)
    out['free network against optimal interpolation'] = against.round(3).to_dict()
    out['check'] = bool(np.exp(np.log(against.loc[list(FEW)]).mean()) <= 1.1)
    have = [a for a in am.ARCHIVE if (a, 'exact') in set(e.index.droplevel(['n', 'case']))]
    ratio = {a: get(a, 'exact') / get(a, 'free') for a in have}
    out['error with the law over error without it'] = {a: np.exp(np.log(r).groupby(level='n').mean()).round(3).to_dict() for a, r in ratio.items()}
    out['share of cases where the law pays'] = {a: (r < 1).groupby(level='n').mean().round(2).to_dict() for a, r in ratio.items()}
    late = {a: float((ratio[a].loc[list(MANY)] > 1).mean()) for a in LONG}
    out['worse from 40 stations on, share of cases'] = late
    out['1 the archive replaces the law'] = bool(all(min(out['error with the law over error without it'][a].values()) >= .98 and late[a] >= .9 for a in LONG))
    more = (get('18 years', 'exact') - get('18 years', 'free')).loc[135]
    computed = pd.Series({c: told['18 years', 135, c][0] - told['18 years', 135, c][1] for c in more.index})
    near = float((np.abs(np.log2((more / computed).clip(lower=1e-9))) <= 1).mean())
    out['extra error at 135 stations'] = dict(within_two=near, rank=float(spearmanr(more, computed)[0]), measured=float(more.median()), computed=float(computed.median()))
    out['2 the cost is known'] = bool(near >= .7 and out['extra error at 135 stations']['rank'] >= .8)
    cost = {a: 100 * float(np.exp(np.log(get(a, 'open') / np.minimum(get(a, 'exact'), get(a, 'free'))).mean()) - 1) for a in have}
    out['opened law against the better of the two others, per cent more error'] = cost
    out['3 opened'] = bool(len(cost) == len(am.ARCHIVE) and max(cost.values()) <= 5)
    return out


def main(out=windtest.OUT):
    t = load(out / 'formers')
    z = json.loads((out / 'maps-archive.json').read_text())
    index = {(int(am.winds.LEVELS[k]), b): i for i, (k, b) in enumerate(am.CELLS)}
    told = {(r['archive'], n, index[(r['level'], r['band'])]): (r['exact'][i], r['free'][i]) for r in z['cases'] for i, n in enumerate(z['sizes'])}
    need = {(k, a, s) for k in ('free', 'exact', 'open') for a in am.ARCHIVE for s in (0, 1)}
    v = {}
    for shape in ('base', 'large'):
        got = set(t[t['shape'] == shape][['kind', 'archive', 'start']].itertuples(index=False, name=None))
        missing = {m for m in need if shape == 'base' or m[2] == 0} - got
        if missing:
            print('not complete, %s networks: %d of the runs are missing' % (shape, len(missing)), sorted(missing)[:3])
            continue
        v[shape] = judge(t, told, shape)
    print(json.dumps(v, indent=1))
    (out / 'formers-verdict.json').write_text(json.dumps(v, indent=1))
    use = next((s for s in ('base', 'large') if s in v and v[s]['check']), None)
    if v and use is None:
        print('The free networks fall short of optimal interpolation, so the criteria are not applied.')
    for k in ('1 the archive replaces the law', '2 the cost is known', '3 opened'):
        print(k, '-' if use is None else ('met' if v[use][k] else 'missed') + ' (%s networks)' % use)


if __name__ == '__main__':
    main(*(Path(a) for a in sys.argv[1:2]))
