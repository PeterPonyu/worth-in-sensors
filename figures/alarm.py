"""The stations find the leak: one map of spreading air read by more and more stations; evidence against cost; the alarm against the turning point, in archived and in simulated wind.

python figures/alarm.py measured | tried
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import turning  # noqa: E402
import winds  # noqa: E402
import windtest  # noqa: E402
from effect import Map, typical  # noqa: E402
from look import ALARM, INK, PAGE, Page, key_row, log_ticks, mpl, tell  # noqa: E402
from overview import LEAK, parts  # noqa: E402

HOME, N, NEED = Path(__file__).resolve().parents[1] / 'results', np.array(windtest.SIZES), np.log(20)
BELTS = {'north': ('north', '#2f5d8a'), 'tropics': ('tropics', '#c4622d'), 'south': ('south', '#5b8c5a')}
SMALL = N <= 90
ALARM_TINT = '#ecdde6'
SHADES = mpl.colors.LinearSegmentedColormap.from_list('stations', ['#d9c2d3', '#a5648f', '#571f46'])


def cost(ratio, n):
    """Accumulated log of the ratio of the two errors over the first n stations (two readings each, so half the log counts twice)."""
    i = np.arange(1, n + 1)
    return float(np.interp(np.log(i), np.log(N), np.log(ratio)).sum())


def first_alarm(evidence):
    """Stations from which half of the fields have raised the alarm, log-linear between sizes."""
    s = (evidence > NEED).mean(0)
    k = np.flatnonzero(s >= .5)
    if not len(k):
        return np.inf
    k, n = k[0], N[SMALL]
    return float(n[0]) if k == 0 else float(np.exp(np.interp(.5, [s[k - 1], s[k]], np.log(n[k - 1:k + 1]))))


SHOWN = (12, 27, 60, 135)


def found(S, w, p, n):
    """Spreading air that n stations show: the opened model with the settings of largest evidence. -> its wind on the map, evidence against the exact law (log Bayes factor, shares averaged)"""
    law, leak = windtest.kernels(S)
    W, mean = windtest.pairs(p[:n]), w[p[:n]].mean(0)
    Y = (w - mean).ravel()[:, None]
    mixed = [(1 - s) * a + s * b for a, b in zip(law, leak) for s in windtest.SHARES]
    exact, opened = (turning.predict(f, Y, W, W, True) for f in (law, mixed))
    best, get = (-np.inf,), np.array(turning.NOISE)
    for j, K in enumerate(mixed):
        lam, U = np.linalg.eigh(K[np.ix_(W, W)])
        lam, y = np.maximum(lam, 0), U.T @ Y[W, 0]
        q = lam + get[:, None]
        ev = -len(y) / 2 * np.log((y ** 2 / q).mean(1)) - np.log(q).sum(1) / 2
        if ev.max() > best[0]:
            best = ev.max(), j, get[ev.argmax()]
    _, j, noise = best
    a = np.linalg.solve(mixed[j][np.ix_(W, W)] + noise * np.eye(len(W)), Y[W, 0])
    part = windtest.SHARES[j % len(windtest.SHARES)] * leak[j // len(windtest.SHARES)][:, W] @ a
    return part.reshape(-1, 2), float(opened[2]['averaged'] - exact[2]['averaged'])


def maps(P, top, level=1000, band='north'):
    """The spreading part of the wind of Fig. 1b, as more and more stations show it"""
    day, sector, _, _ = typical(500, band)
    k = int(np.flatnonzero(winds.LEVELS == level)[0])
    S, w = windtest.patch(day, k, band, sector)
    truth = parts(day, k, band, sector)[2]
    p, M, told = np.random.default_rng([k, *day, sector]).permutation(len(w)), Map(sector, band), {}
    fast, size, step, y = float(np.quantile(np.hypot(truth[..., 0], truth[..., 1]), .99)), 1.2, 1.37, .4
    P.title('A', 'The leak that the stations find', .02, .13)
    for i, n in enumerate((*SHOWN, 0)):
        x = .04 + i * step
        g, gain = found(S, w, p, n) if n else (truth.reshape(-1, 2), None)
        ax = P.axes(x, y, size, size)
        a = g.reshape(truth.shape)
        M.shade(ax, np.hypot(a[..., 0], a[..., 1]), LEAK, fast)
        M.flow(ax, a, color='#5b3505', density=.75)
        if n:
            r, c = np.unravel_index(p[:n], truth.shape[:2])
            ax.plot(M.lon[c], M.lat[r], 'o', ms=3.4 if n < 50 else 2, color=ALARM, mec='white', mew=.4, zorder=6, clip_on=False)
            told[str(n)] = dict(evidence=gain, likeness=float(np.corrcoef(g.ravel(), truth.ravel())[0, 1]))
        top.text(x, y - .06, f'{n} stations' if n else 'true leak', size=8)
        if n:
            top.text(x, y + size + .14, ('evidence ' + (f'{gain:.1f}' if gain < 10 else f'{gain:.0f}')).replace('-', '\u2212'), size=8, color=ALARM if gain > NEED else INK)
    return told | dict(level=level, day=list(day), sector=sector)


def draw(where='measured'):
    fields = windtest.seen(where)
    P = Page(PAGE, 4.76)
    top = P.canvas(z=5)
    seen_ = maps(P, top)
    down = 1.98

    P.title('B', 'Cost and evidence', .02, down + .13)
    ax = P.axes(.52, down + .58, 2.62, 1.8)
    x, y, c = [], [], []
    for f in fields.values():
        m = f.mean(0)
        for j in np.flatnonzero(SMALL):
            x.append(cost(m[:, 0] / m[:, 1], N[j]))
            y.append(m[j, 2])
            c.append(N[j])
    x, y, c = np.array(x), np.array(y), np.array(c)
    shown = x > .1
    ax.fill_between([.1, 200], [.1, 200], .05, color='#e4e7ea', lw=0, zorder=0)
    ax.plot([.1, 200], [.1, 200], color=INK, lw=.8, zorder=1)
    ax.axhline(NEED, color=ALARM, lw=1, ls=(0, (3, 2)), zorder=2)
    ax.scatter(x[shown], np.maximum(y[shown], .06), c=np.log(c[shown]), cmap=SHADES, vmin=np.log(5), vmax=np.log(90), s=13, lw=.35, ec='white', zorder=3, clip_on=False)
    ax.set(xscale='log', yscale='log', xlim=(.1, 130), ylim=(.05, 300))
    log_ticks(ax.xaxis, [.1, 1, 10, 100])
    log_ticks(ax.yaxis, [.1, 1, 10, 100])
    ax.set_xlabel('Cost of the law so far')
    ax.set_ylabel('Evidence against the law', labelpad=1)
    key_row(top, .52, down + .31, [(str(v), SHADES(np.log(v / 5) / np.log(18)), 'dot') for v in (5, 18, 40)] + [('90 stations', SHADES(1.), 'dot')], gap=.12)
    key_row(top, .52, down + .46, [('alarm', ALARM, (0, (3, 2))), ('evidence below cost', '#d9dcdf', 'tint')], gap=.14)

    P.title('C', 'Alarm and turning point', 3.5, down + .13)
    ax = P.axes(3.92, down + .58, 2.62, 1.8)
    ends = np.array([3.6, 130.])
    ax.fill_between(ends, 1, ends, color=ALARM_TINT, lw=0, zorder=0)
    ax.plot(ends, ends, color=INK, lw=.8, zorder=1)
    rows = [dict(level=k[0], band=k[1], hurts=turning.crossing(N, *f.mean(0)[:, :2].T), alarm=first_alarm(f[:, SMALL, 2])) for k, f in fields.items()]
    t = pd.DataFrame(rows)
    for b, (_, color) in BELTS.items():
        g = t[t.band == b]
        ax.plot(np.clip(g.hurts, 4.4, 118), np.clip(g.alarm, 4.4, 118), 'o', ms=3.6, color=color, mec='white', mew=.35, zorder=3, clip_on=False)
    ax.set(xscale='log', yscale='log', xlim=ends, ylim=ends)
    for a in (ax.xaxis, ax.yaxis):
        log_ticks(a, [5, 10, 30, 100])
    s = pd.DataFrame([dict(share=100 * z['share'], n=q['n'], **{k: q[k] for k in ('closed', 'free', 'gain')}) for z in json.loads((HOME / 'map-wind.json').read_text()) if z['length'] == 1.4 and z['noise'] == .001 for q in z['rows']])
    line = []                                                                                    # simulated wind: one point for each share of spreading air
    for share, g in s.groupby('share'):
        m = g.groupby('n').mean()
        line.append((share, turning.crossing(m.index, m.closed, m.free), float(np.exp(np.interp(np.log(3.1), np.log(np.maximum.accumulate(m.gain.to_numpy())), np.log(m.index.to_numpy()))))))
    a, hurts, seen = np.array(line).T
    ax.plot(np.maximum(hurts, 4.4), seen, color=INK, lw=1.1, marker='s', ms=3.4, mfc='white', mec=INK, mew=.9, zorder=4)
    ax.set_xlabel('Law pays up to (stations)')
    ax.set_ylabel('Alarm (stations)', labelpad=1)
    key_row(top, 3.92, down + .31, [(w, color, 'dot') for w, color in BELTS.values()] + [('simulated', INK, dict(marker='s', ms=3.6, mfc='white', mec=INK, mew=.9))], gap=.12)
    key_row(top, 3.92, down + .46, [('alarm comes first', ALARM_TINT, 'tint')])
    P.save('alarm')
    big = x > 1
    late = (t.hurts > 5) & (t.hurts < np.inf)
    tell('alarm', where=where, maps=seen_, points=int(shown.sum()), below=int((y[shown] < x[shown]).sum()), points_above_one=int(big.sum()), below_above_one=int((y[big] < x[big]).sum()), median_ratio=float(np.median(y[big] / x[big])),
         cases=len(t), alarm_first=int((t.alarm < t.hurts).sum()), alarm_first_from_40=[int((t.alarm < t.hurts)[t.hurts >= 40].sum()), int((t.hurts >= 40).sum())], alarm_first_below_20=[int((t.alarm < t.hurts)[t.hurts < 20].sum()), int((t.hurts < 20).sum())],
         simulated=dict(share=a.tolist(), hurts=hurts.tolist(), alarm=seen.tolist()), inside=int(late.sum()))


if __name__ == '__main__':
    draw(*sys.argv[1:])
