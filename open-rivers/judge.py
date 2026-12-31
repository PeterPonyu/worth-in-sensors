"""The four statements of RIVERS.md, judged one by one.   python judge.py [folder]"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PUBLISHED, NEAR = .74, .03                                                                           # single LSTM with Daymet weather, median over 531 rivers, mean of ten networks: Kratzert et al. 2021, table A1


def verdict(strain, mse, nse):
    """strain: one number per river, from the training years. mse, nse: {kind: networks x rivers} in the test decade. -> verdicts"""
    ok = np.isfinite(strain) & np.all([np.isfinite(v).all(0) for v in mse.values()], 0)
    d, e = strain[ok], {k: v[:, ok].mean(0) for k, v in mse.items()}
    group = {'water missing': d > .5, 'balanced': np.abs(d) <= .1, 'water lost': d < -.1}
    worse = {k: float((e['exact'] > e['free'])[g].mean()) for k, g in group.items()}
    med = {k: float(np.nanmedian(v, 1).mean()) for k, v in nse.items()}
    rank = float(spearmanr(d, np.log(e['exact'] / e['free']))[0])
    helped = float((e['open'] < e['exact'])[group['water missing']].mean())
    return {'rivers': {k: int(g.sum()) for k, g in group.items()}, 'left out': int((~ok).sum()), 'median score': med, 'share of rivers where the exact model is worse than the free one': worse,
            'rank correlation': rank, 'share of rivers with missing water where the opened model beats the exact one': helped,
            'check': bool(med['free'] >= PUBLISHED - NEAR),
            '1 missing water': bool(worse['water missing'] >= .7 and worse['water missing'] - worse['balanced'] >= .15), '2 rank': bool(rank >= .3),
            '3 lost water': bool(worse['water lost'] - worse['balanced'] <= .1), '4 opened': bool(helped >= .7 and med['open'] >= max(med['free'], med['exact']) - .01)}


def read(folder, years):
    z = {k: np.load(Path(folder) / ('%s-%d.npz' % (k, years))) for k in ('free', 'exact', 'open')}
    if any(list(v['gauges']) != list(z['free']['gauges']) for v in z.values()):
        raise ValueError('other rivers')
    return np.mean(z['free']['strain'], 0), {k: v['mse'] for k, v in z.items()}, {k: v['nse'] for k, v in z.items()}


def main(folder=HERE / 'results'):
    out = {}
    for years in (9, 3, 1):
        try:
            out[years] = verdict(*read(folder, years))
        except FileNotFoundError as e:
            print('not complete:', e)
    print(json.dumps(out, indent=1))
    (Path(folder) / 'verdict.json').write_text(json.dumps(out, indent=1))
    if 9 in out:
        v = out[9]
        if not v['check']:
            print('CHECK FAILED: the free network is too weak (%.3f, %.2f needed). The statements are not judged.' % (v['median score']['free'], PUBLISHED - NEAR))
        for k in ('1 missing water', '2 rank', '3 lost water', '4 opened'):
            print(k, '-' if not v['check'] else 'met' if v[k] else 'missed')


if __name__ == '__main__':
    main(*sys.argv[1:2])
