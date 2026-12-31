"""The formula for the worth of a law beside simulated networks and everything that was measured.

A law without a leak, three laws in simulated networks; worth against the leak in units of the error without the law, all measured systems on one line;
that error at the turning point, in units of the leak. The page is drawn by worth_shown.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1])]                                                                    # before this folder: two files are called balloons.py
import ceiling as C  # noqa: E402
import turning  # noqa: E402

sys.path[:0] = [str(HERE.parent)]
from look import EXACT_TINT, INK, key_row, log_ticks, soft_grid, tell  # noqa: E402

LAWS = {'potential-3d': ('1 of 3', '#7e3567', 3), 'flow-2d': ('1 of 2', '#2f5d8a', 2), 'flow-3d': ('2 of 3', '#4aaa87', 1.5)}               # components that the law leaves free
KINDS = {'wind': ('wind', '#2f5d8a'), 'networks': ('networks', '#b79fcb'), 'balloons': ('balloons', '#c4622d'), 'balance': ('wind and height', '#4aaa87')}
SLOPES = (.6, 1., 2.)                                                                                    # of the learning curve: rough fields; smooth ones read with noise; smooth ones that a denser network resolves
LINES = ('-', (0, (4, 1.6)), (0, (1, 1.2)))                                                              # one style for each slope
GREY = '#d9dcdf'
SMALL, LARGE = 12, 200


def simulated():
    """-> per law: sizes, worth without a leak (settings by sizes); all errors with the law and with the opened law over what the formula says, by size"""
    out, off, ajar, turns = {}, [], [], {}
    for law in LAWS:
        W = []
        for p in sorted(C.OUT.glob(f'{law}-*.json')):
            z = json.loads(p.read_text())
            n, ex, fr, q = np.array(z['sizes'], float), np.array(z['exact']), np.minimum.accumulate(z['free']), z['q']
            W.append(C.worth(n, ex[:, 0], fr))
            e = lambda m: np.exp(np.interp(np.log(m), np.log(n), np.log(fr)))                            # noqa: B023, E731
            for i, s in enumerate(z['leaks']):
                known = n * (1 - s) / q <= n[-1]
                off += [(a, b) for a, b in zip(n[known], np.log(C.with_law(e, n, q, s) / ex[:, i])[known])]
                if s and 'opened' in z:
                    known = known & (n * s / (1 - q) >= n[0])
                    ajar += [(a, b) for a, b in zip(n[known], np.log(C.opened(e, n, q, s) / np.array(z['opened'])[:, i])[known])]
                t = turning.crossing(n, ex[:, i], fr) if s else np.inf
                if n[0] < t < n[-1]:
                    turns.setdefault(law, []).append(float(e(t) / s))
        out[law] = n, np.array(W)
    return out, np.array(off), np.array(ajar), turns


def price(rows):
    """[system, case, sensors, leak over error, one over worth] -> error at the turning point in units of the leak, per case: where the worth passes one"""
    out = {}
    for name in dict.fromkeys(r[0] for r in rows):
        for case in dict.fromkeys(r[1] for r in rows if r[0] == name):
            n, x, v = np.array([r[2:] for r in rows if r[0] == name and r[1] == case]).T
            i = np.flatnonzero(v > 1)
            if len(i) and i[0]:
                a, b = i[0] - 1, i[0]
                u = np.log(v[a]) / (np.log(v[a]) - np.log(v[b]))
                out.setdefault(name, []).append(float(np.exp(-(np.log(x[a]) * (1 - u) + np.log(x[b]) * u))))
    return out


def exact_laws(ax, sim):
    """Worth of a law without a leak in simulated networks, three laws. -> numbers"""
    soft_grid(ax)
    told = {}
    for law, (_, color, most) in LAWS.items():
        n, W = sim[law]
        use = np.isfinite(W).all(0)
        ax.axhline(most, color=color, lw=.9, ls=(0, (3, 2)), zorder=2)
        ax.fill_between(n[use], W.min(0)[use], W.max(0)[use], color=color, alpha=.22, lw=0, zorder=3)
        ax.plot(n[use], np.median(W, 0)[use], color=color, lw=1.6, zorder=4)
        told[law] = dict(ceiling=most, small=float(np.median(W[:, n <= SMALL])), large=float(np.median(W[:, use & (n >= LARGE)])), sizes=n[use].tolist(), middle=np.median(W, 0)[use].tolist(), settings=len(W))
    ax.set(xscale='log', xlim=(8, 1000), ylim=(1, 3.6))
    log_ticks(ax.xaxis, [10, 100, 1000])
    ax.set_yticks([1, 1.5, 2, 3])
    ax.set_xlabel('Sensors')
    ax.set_ylabel('Worth of the law', labelpad=1)
    return told


def with_leak(ax, rows):
    """Worth against the leak in units of the error without the law: all measured systems and the formula"""
    soft_grid(ax)
    ax.axhspan(1, 10, color=EXACT_TINT, lw=0, zorder=0, alpha=.55)
    ax.axhline(1, color=INK, lw=.8, zorder=2)
    for name, (_, color) in KINDS.items():
        v = np.array([r[3:] for r in rows if r[0] == name])
        if len(v):
            ax.plot(v[:, 0], 1 / v[:, 1], 'o', ms=1.9, color=color, mew=0, alpha=.55, zorder=3)
    x = np.geomspace(.005, 60, 300)
    for b, style in zip(SLOPES, LINES):
        ax.plot(x, 1 / C.inverse_worth(x, .5, b), color=INK, lw=1.1, ls=style, zorder=5)
    ax.set(xscale='log', yscale='log', xlim=(.006, 40), ylim=(.04, 4))
    log_ticks(ax.xaxis, [.01, .1, 1, 10])
    ax.set_yticks([.05, .1, .25, .5, 1, 2], ['0.05', '0.1', '0.25', '0.5', '1', '2'])
    ax.minorticks_off()
    ax.set_xlabel('Leak / error without the law')
    return [k for k in KINDS if any(r[0] == k for r in rows)]


def turning_point(ax, rows, turns, here):
    """Error without the law at the turning point, in units of the leak. -> the measured ones"""
    measured = {k: v for k, v in price(rows).items() if len(v) >= 10}
    lines = [(KINDS[k][0], KINDS[k][1], measured[k], (3, 2) if k == 'balance' else (2, 1)) for k in here if k in measured]
    lines += [(f'simulated, {LAWS[k][0]}', LAWS[k][1], turns[k], (c, m)) for k, c, m in (('flow-2d', 2, 1), ('flow-3d', 3, 1), ('potential-3d', 3, 2))]
    for i, (_, color, v, (m, r)) in enumerate(lines):
        y, v = -i, np.array(v)
        low, _, high = sorted(C.multiple((m - r) / m, b) for b in SLOPES)
        ax.fill_between([low, high], y - .26, y + .26, color=GREY, lw=0, zorder=1)
        ax.plot([m / r] * 2, [y - .26, y + .26], color=INK, lw=1, zorder=2)
        ax.plot(np.clip(v, 1, 9), y + np.linspace(-.17, .17, len(v))[np.random.default_rng(1).permutation(len(v))], 'o', ms=2, color=color, mew=0, alpha=.55, zorder=3)
        ax.plot([np.median(v)], [y], 'o', ms=4.6, color=color, mec='white', mew=.6, zorder=4)
    ax.set(xscale='log', xlim=(.93, 9.7), ylim=(-len(lines) + .5, .5))
    ax.set_xticks([1, 1.5, 2, 3, 5, 8], ['1', '1.5', '2', '3', '5', '8'])
    ax.minorticks_off()
    ax.set_yticks([-i for i in range(len(lines))], [t[0] for t in lines])
    ax.tick_params(axis='y', length=0, pad=4)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Error without law / leak')
    return measured


def panels(P, top, y):
    """The three panels of the formula as the lower row of the page of worth_shown.py"""
    sim, off, ajar, turns = simulated()
    rows = json.loads((C.OUT / 'systems.json').read_text())
    P.title('C', 'Exact laws', .02, y)
    down, h, line = y + .6, 1.62, (y + .18, y + .33, y + .48)                                              # three lines of keys above every panel
    told = exact_laws(P.axes(.44, down, 1.42, h), sim)
    first, second, third = LAWS.values()
    key_row(top, .44, line[0], [(f'{first[0]} components free', first[1], '-')])
    key_row(top, .44, line[1], [(second[0], second[1], '-'), (third[0], third[1], '-')], gap=.14)
    key_row(top, .44, line[2], [('theorem', INK, (0, (3, 2)))])
    P.title('D', 'With a leak', 2.04, y)
    here = with_leak(P.axes(2.46, down, 1.66, h), rows)
    for k in (0, 2):
        key_row(top, 2.46, line[k // 2], [(*KINDS[v], 'dot') for v in here[k:k + 2]], gap=.12)
    key_row(top, 2.46, line[2], [(f'{"b = " if not i else ""}{b:g}', INK, style) for i, (b, style) in enumerate(zip(SLOPES, LINES))], gap=.1)
    P.title('E', 'Turning point', 4.28, y)
    measured = turning_point(P.axes(5.34, down, 1.34, h), rows, turns, here)
    key_row(top, 5.34, line[0], [('case', '#7c858e', dict(marker='o', ms=2.4, color='#7c858e', mew=0)), ('median', '#7c858e', dict(marker='o', ms=4.6, color='#7c858e', mec='white', mew=.6))], gap=.12)
    key_row(top, 5.34, line[1], [('b from 0.6 to 2', GREY, 'tint')])
    key_row(top, 5.34, line[2], [('b = 1', INK, dict(marker='|', ms=7, color=INK, mew=1))])
    by = lambda t, f: {f'{int(n)}': float(np.exp(f(t[t[:, 0] == n, 1]))) for n in np.unique(t[:, 0])} if len(t) else {}      # noqa: E731
    share = lambda t, w: float((np.abs(t[:, 1]) < np.log(w)).mean()) if len(t) else None                                       # noqa: E731
    tell('formula', laws=told, formula=dict(points=len(off), within_quarter=share(off, 1.25), within_tenth=share(off, 1.1), by_size=by(off, np.median)), opened=dict(points=len(ajar), within_quarter=share(ajar, 1.25), by_size=by(ajar, np.median)),
         systems={k: dict(points=sum(r[0] == k for r in rows), rank=C.rank(rows, k)) for k in here},
         turning={k: [len(v), float(np.median(v)), *map(float, np.quantile(v, [.25, .75]))] for k, v in (measured | turns).items()}, multiple={f'{m} of {c}': [C.multiple((c - m) / c, b) for b in SLOPES] for c, m in ((2, 1), (3, 1), (3, 2))},
         lasting={f'{s:g}': C.lasting(.5, s, .6) for s in (.02, .1)})
