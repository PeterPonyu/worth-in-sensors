"""What a law is worth in sensors: how many a model without it needs for the same error, divided by how many were used.

(a) every wind case, measured and computed, (b) all systems, (c-e) the formula (formula.py). How it is read from two error curves: effect.py.
python figures/worth_shown.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / 'enclosed-source-rooms'), str(HERE.parents[1] / 'first-room')]                        # before this folder: two files are called balloons.py
import balloonjudge  # noqa: E402
import compare  # noqa: E402
import netjudge  # noqa: E402
import roadtest  # noqa: E402
import windtest  # noqa: E402

sys.path[:0] = [str(HERE.parent)]
import formula  # noqa: E402
from look import EXACT_TINT, INK, PAGE, Page, key_row, log_ticks, soft_grid, tell  # noqa: E402

N, NETS, READ, AT = np.array(windtest.SIZES, float), '2020-2021-2023', (500, 'north'), 12
BELTS = {'north': ('north', '#2f5d8a'), 'tropics': ('tropics', '#c4622d'), 'south': ('south', '#5b8c5a')}
SYSTEMS = (('room, source found', '#1c5c47'), ('room, 500 Hz', '#4aaa87'), ('US-101', '#b0893a'), ('I-80', '#8a9199'), ('balloons', '#c4622d'), ('networks, opened', '#7e3567'), ('networks', '#b79fcb'), ('wind', '#2f5d8a'))


def worth(n, law, free):
    """Sensors that the free model needs for the error the law reaches with n, divided by n. Infinite: more than were tested; 0: fewer than were tested."""
    n, law, free = np.asarray(n, float), np.asarray(law, float), np.minimum.accumulate(np.asarray(free, float))                  # more sensors never make it worse
    same = np.exp(np.interp(np.log(law), np.log(free)[::-1], np.log(n)[::-1]))
    return np.where(law < free.min(), np.inf, np.where(law > free.max(), 0, same)) / n


def wind():
    """-> measured and computed worth, cases by sizes"""
    expected = {(z['level'], z['band']): np.array(z['curve']) for z in json.loads((windtest.OUT / 'expected.json').read_text())}
    fields = {k: f.mean(0) for k, f in windtest.seen('measured').items()}
    for k, z in expected.items():
        assert np.array_equal(z[:, 0], N), k
    return fields, {k: worth(N, f[:, 0], f[:, 1]) for k, f in fields.items()}, {k: worth(N, expected[k][:, 1], expected[k][:, 2]) for k in fields}


def middle(cases):
    """Cases as (sizes, worth) -> table: size, number of cases, and the median between two bounds. A worth beyond the sizes tested counts once as the last value that could be seen and once as unlimited; if both medians agree, it is known."""
    lines = pd.DataFrame([dict(n=float(a), low=b if np.isfinite(b) else max(n) / a, high=b if b > 0 else min(n) / a) for n, v in cases for a, b in zip(n, v)])
    g = lines.groupby('n')
    return g[['low', 'high']].median().join(g.size().rename('cases')).reset_index()


def systems(measured):
    nets = netjudge.cases(NETS)
    size = lambda g: g.index.get_level_values('n').to_numpy(float)                                                               # noqa: E731
    told = {'wind': middle([(N, v) for v in measured.values()])}
    kinds = {k: middle([(size(g), worth(size(g), g[k], g.free)) for _, g in nets.groupby(level=[0, 1])]) for k in ('exact', 'soft', 'open')}
    told['networks'], told['networks, opened'] = kinds['exact'], kinds['open']
    told['balloons'] = middle([(g.n.to_numpy(float), worth(g.n, g.law, g.free)) for _, g in balloonjudge.verdict('even')[0].groupby(['region', 'height'])])
    room = compare.measured('furnished').xs(500, level='band')
    for words, kind in (('room, 500 Hz', 'closed'), ('room, source found', 'closed + found')):
        told[words] = middle([(size(g), worth(size(g), g[kind], g['generic'])) for _, g in room.groupby(level='position')])
    for site, words in (('us-101', 'US-101'), ('i-80', 'I-80')):
        e = pd.read_csv(roadtest.OUT / f'{site}.csv').groupby(['n', 'prior']).error.mean().unstack()
        told[words] = middle([(e.index.to_numpy(float), worth(e.index, e.closed, e.free))])
    return told, kinds


def line(ax, t, color, lw=1.5, ms=3.2):
    """Medians; an open triangle where only a bound is known: at least (up) or at most (down) that much"""
    t = t[t.cases >= .5 * t.cases.max()]
    known, most = (t.low > 0) & (t.high < 1.06 * t.low), t.low == 0
    ax.plot(t.n[known], np.sqrt(t.low * t.high)[known], color=color, lw=lw, marker='o', ms=ms, mec='white', mew=.35, zorder=4)
    up, down = t[~known & ~most & (t.low > 1)], t[~known & most]
    ax.plot(up.n, up.low, '^', ms=ms + .6, mfc='white', mec=color, mew=.9, zorder=4)
    ax.plot(down.n, down.high, 'v', ms=ms + .6, mfc='white', mec=color, mew=.9, zorder=4)


def frame(ax, y, ticks, xlim, x=(10, 30, 100, 300)):
    soft_grid(ax)
    ax.axhspan(1, 100, color=EXACT_TINT, lw=0, zorder=0, alpha=.55)
    ax.axhline(1, color=INK, lw=.8, zorder=2)
    ax.set(xscale='log', yscale='log', ylim=y, xlim=xlim)
    log_ticks(ax.xaxis, [v for v in x if xlim[0] < v < xlim[1]])
    ax.set_yticks(ticks, [f'{v:g}' for v in ticks])
    ax.minorticks_off()


def draw():
    fields, measured, computed = wind()
    P = Page(PAGE, 5.52)
    top = P.canvas(z=5)

    i = int(np.flatnonzero(N == AT)[0])
    far = AT * measured[READ][i]
    P.title('A', 'Wind, 51 cases', .02, .13)
    ax = P.axes(.44, .58, 2.24, 1.84)
    frame(ax, (.16, 5), [.25, .5, 1, 2, 4], (4.5, 330))
    for k, v in measured.items():
        w = np.where(np.isfinite(v) & (v > 0), v, np.nan)
        ax.plot(N, w, color=BELTS[k[1]][1], lw=.6, alpha=.42, zorder=2.5)
    m = np.median(np.array(list(measured.values())), 0)
    c = np.median(np.array(list(computed.values())), 0)
    ax.plot(N, m, color=INK, lw=1.7, marker='o', ms=3.4, mec='white', mew=.4, zorder=5)
    ax.plot(N, c, color=INK, lw=1.1, ls=(0, (3, 2)), zorder=4)
    ax.set_xlabel('Stations')
    ax.set_ylabel('Worth of the law', labelpad=1)
    key_row(top, .44, .31, [('measured', INK, 'dot'), ('computed', INK, (0, (3, 2))), ('law pays', EXACT_TINT, 'tint')], gap=.14)
    key_row(top, .44, .46, [(words, color, '-') for words, color in BELTS.values()], gap=.14)

    told, kinds = systems(measured)
    P.title('B', 'All systems', 3.02, .13)
    ax = P.axes(3.4, .58, 2.1, 1.84)
    frame(ax, (.16, 14), [.25, .5, 1, 2, 4, 8], (5, 330))
    for words, color in SYSTEMS:
        line(ax, told[words], color)
    ax.set_xlabel('Sensors')
    for i, (words, color) in enumerate(SYSTEMS):
        top.plot([5.63], [.72 + .2 * i], 'o', ms=4, color=color, mew=0)
        top.text(5.7, .724 + .2 * i, words, size=8, va='center')
    formula.panels(P, top, 2.94)
    P.save('worth')
    ok = [(a, b) for k in measured for a, b in zip(measured[k], computed[k]) if np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0]
    a, b = np.array(ok).T
    off = np.abs(np.log(a / b))
    table = lambda t: {f'{int(r.n)}': [float(r.low), float(r.high) if np.isfinite(r.high) else None, int(r.cases)] for r in t.itertuples()}                    # noqa: E731   lowest and highest value the median can have, cases
    tell('worth', read=dict(level=READ[0], band=READ[1], stations=AT, needed=float(far)), sizes=N.tolist(), measured=m.tolist(), computed=c.tolist(), cases=len(measured), compared=len(ok), within_quarter=float((off < np.log(1.25)).mean()),
         within_half=float((off < np.log(1.5)).mean()), rank=float(pd.Series(a).corr(pd.Series(b), 'spearman')), systems={k: table(t) for k, t in told.items()}, networks={k: table(t) for k, t in kinds.items()})


if __name__ == '__main__':
    draw()
