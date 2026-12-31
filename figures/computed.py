"""Computed turning points against measured ones, one panel per system. The page is drawn by foreseen.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import turning  # noqa: E402
import windtest  # noqa: E402
from look import INK, key_row, log_ticks  # noqa: E402

HOME = Path(__file__).resolve().parents[1] / 'results'
BELTS = {'north': ('north', '#2f5d8a'), 'tropics': ('tropics', '#c4622d'), 'south': ('south', '#5b8c5a')}
SHAPES = {'Neural networks': '2 layers of 96', 'Larger networks': '3 of 256'}
HOLLOW = dict(marker='D', ls='', ms=3, mfc='white', mew=.8)                                    # the larger networks
BANDS = {63: ('63', '#1d4f63'), 125: ('125', '#3f8f93'), 250: ('250', '#93c4a4'), 500: ('500 Hz', '#d9b44a')}


def wind(where):
    f, told = windtest.seen(where), {(z['level'], z['band']): z['hurts'] for z in json.loads((windtest.OUT / 'expected.json').read_text())}
    n = np.array(windtest.SIZES)
    return 'Wind maps', 'stations', BELTS, (5, 300), pd.DataFrame([dict(group=k[1], computed=told[k], measured=turning.crossing(n, *v.mean(0)[:, :2].T)) for k, v in f.items()])


def networks(name):
    if name == '2018-2019':                                                                # two shapes of network against the forecast from the maps of 2022
        t = pd.read_csv(windtest.OUT / 'nets-2-turns.csv')
        parts = [pd.DataFrame(dict(group=t.band, computed=t[c], measured=t[m], shape=s)) for s, c, m in (('Neural networks', 'forecast', 'measured'), ('Larger networks', 'larger, forecast', 'larger, measured'))]
        return 'Neural networks', 'stations', BELTS, (8, 135), pd.concat(parts, ignore_index=True)
    p = windtest.OUT / f'nets-{name}-turns.csv'
    if p.exists():
        t = pd.read_csv(p)
        n = json.loads((windtest.OUT / f'nets-{name}-verdict.json').read_text())['sizes']
        return 'Neural networks', 'stations', BELTS, (n[0], n[-1]), pd.DataFrame(dict(group=t.band, computed=t.expected, measured=t.exact))


GREY = '#d9dcdf'


def room(name, words, by='rule'):
    """by: rule (three microphones per cube of half a wavelength) or guess (covariances of a pilot of 24 microphones)"""
    p = HOME / f'curves/{name}-turns.csv'
    if p.exists():
        t = pd.read_csv(p)
        t = t[t.band.isin(BANDS)]
        return words, 'microphones', BANDS, (6, None), pd.DataFrame(dict(group=t.band, computed=t[by], measured=t.measured, most=t.most))


def within(system):
    """Computed and measured, both inside the sizes tested"""
    (lo, hi), t = system[3:]
    top = t.most if 'most' in t else np.full(len(t), float(hi))
    return np.clip(t.computed, lo, top), np.clip(t.measured, lo, top), float(np.max(top))


def agreement(system):
    """-> for every kind of model: cases, share within a factor of two, rank correlation"""
    c, m, _ = within(system)
    t, told = system[4], {}
    shapes = t['shape'].to_numpy() if 'shape' in t else np.full(len(t), system[0])
    for s in dict.fromkeys(shapes):
        i = shapes == s
        told[s] = dict(cases=int(i.sum()), within_two=float((np.abs(np.log2(m / c)) <= 1)[i].mean()), rank=float(pd.Series(m[i]).corr(pd.Series(c[i]), 'spearman')))
    return told


def panel(P, k, x, w, system, y=0.):
    title, unit, groups, (lo, _), t = system
    c, m, hi = within(system)
    P.title('ABCDEF'[k], title, x, y + .13)
    ax = P.axes(x + .4, y + .58, w, w)
    ends = np.array([lo * .82, hi * 1.22])
    ax.fill_between(ends, ends / 2, ends * 2, color='#e4e7ea', lw=0, zorder=0)
    ax.plot(ends, ends, color=INK, lw=.7, zorder=1)
    rng = np.random.default_rng(0)
    same = pd.DataFrame(dict(a=np.round(c, 2), b=np.round(m, 2)))
    twice = same.duplicated(keep=False).to_numpy()
    shake = np.exp(np.where(twice[:, None], rng.uniform(-.07, .07, (len(t), 2)), 0))                                           # points on top of each other, mostly at the two ends
    shapes = t['shape'].to_numpy() if 'shape' in t else np.full(len(t), title)
    for g, (_, color) in groups.items():
        for s in dict.fromkeys(shapes):
            i = (t.group == g).to_numpy() & (shapes == s)
            ax.plot((c * shake[:, 0])[i], (m * shake[:, 1])[i], zorder=3, clip_on=False, **(dict(marker='o', ls='', ms=3.6, color=color, mec='white', mew=.35) if s == title else HOLLOW | dict(mec=color)))
    ax.set(xscale='log', yscale='log', xlim=ends, ylim=ends)
    marks = [v for v in (5, 10, 30, 100, 300) if lo <= v <= hi]
    log_ticks(ax.xaxis, marks)
    log_ticks(ax.yaxis, marks)
    ax.set_xlabel(f'Computed ({unit})')
    if x < 1:
        ax.set_ylabel('Measured', labelpad=1)
    told = agreement(system)
    top = P.canvas(z=5)
    key_row(top, x + .04, y + .31, [(words, color, 'dot') for words, color in groups.values()], gap=.08)
    share = [f'{100 * z["within_two"]:.0f}%' for z in told.values()]                               # cases inside the grey band
    if len(told) > 1:
        marks = [dict(marker='o', ms=4, color=INK, mec='white', mew=.35) if s == title else {k: v for k, v in HOLLOW.items() if k != 'ls'} | dict(mec=INK) for s in told]
        key_row(top, x + .04, y + .46, [(f'{SHAPES[s]}: {q}', INK, m) for s, q, m in zip(told, share, marks)], gap=.1)
    else:
        key_row(top, x + .04, y + .46, [(f'{share[0]} inside', GREY, 'tint')])
    return told
