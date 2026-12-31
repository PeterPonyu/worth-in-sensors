"""A second law and a second instrument: geostrophic balance ties the wind to the height of the pressure surface.

(a) one day rebuilt from twelve stations; (b) error of the wind under each law, relative to no law; (c) how many wind stations one station with a barometer replaces, and a barometer alone.
The turning points of the balance are drawn by foreseen.py.

python figures/ladder.py measured | tried
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import laws  # noqa: E402
import second  # noqa: E402
import secondjudge as J  # noqa: E402
import turning  # noqa: E402
import winds  # noqa: E402
import windtest  # noqa: E402
from effect import Map, SPEED  # noqa: E402
from look import EXACT, EXACT_TINT, FOUND, FREE, INK, PAGE, Page, key_row, log_ticks, soft_grid, tell  # noqa: E402

ONE, ALONE = '#8fbbdc', '#c4622d'
LAWS = ((J.FIRST, 'one law', ONE, 'o'), (J.BOTH, 'balance', EXACT, 'o'), (J.OPEN, 'balance opened', FOUND, 'D'))
FEW = 40                                                                                             # stations up to which panel (b) goes: beyond, the closed balance has reached its leak


CASE, SHOWN = (500, 'north'), 12                                                                      # the case of the maps, and their number of stations


def rebuilt(day, level, band, sector, n):
    """One map from n stations, as in second.py: without a law, with the first law, and with the opened balance from winds and barometers. -> wind maps, errors in m/s at the places of the test"""
    lat, lon, w, z = second.patch(day, level, band, sector)
    N, S = len(w), laws.sphere(lat, lon)
    p = np.random.default_rng([level, *day, sector]).permutation(N)
    tr, te = p[:n], p[n:n + 100]
    all_, W = np.arange(2 * N), windtest.pairs(tr)
    law, leak = windtest.kernels(S)
    mean = w[tr].mean(0)
    Y = (w - mean).ravel()[:, None]
    out = {k: turning.predict(f, Y, W, all_)[1][:, 0] + np.tile(mean, N) for k, f in (('free', [a + b for a, b in zip(law, leak)]), ('first', law))}
    B, K = second.trend(lat, lon), {v: second.joint(lat, lon, v) for v in second.LENGTHS}
    of = {v: np.diag(k)[:2 * N].mean() for v, k in K.items()}
    rest = {v: (laws.wind(S, S, v) + laws.wind(S, S, v, part='leak')) / 2 for v in second.LEAKS}

    def opened(k):
        q = K[k[0]].copy()
        q[:2 * N, :2 * N] += k[1] / (1 - k[1]) * of[k[0]] * rest[k[2]]
        return q, of[k[0]]
    both, full = np.concatenate([W, 2 * N + tr]), np.concatenate([w.ravel(), z])
    Z = full[both] - np.where(both >= 2 * N, z[tr].mean(), 0)
    grids = ([(a, s, b) for a in second.LENGTHS for s in second.SHARES for b in second.LEAKS], (1e-4, 1e-3, 1e-2), second.HEIGHT_NOISE, second.TRENDS)
    out['opened'] = second.guess(opened, B, grids, both, Z, all_, 2 * N)[1]
    out = {k: v.reshape(N, 2) for k, v in out.items()}
    return w, z, tr, out, {k: float(np.sqrt(((v[te] - w[te]) ** 2).sum(1).mean())) for k, v in out.items()}


def typical():
    """The test map whose two gains (first law, opened balance) with this number of stations are closest to the medians of the case"""
    rows = []
    for f in sorted((J.OUT / 'measured').glob(f'{CASE[0]}-{CASE[1]}-*.json')):
        r = np.array(json.loads(f.read_text()), float)
        rows += [(*map(int, f.stem.split('-')[-2:]), int(q[-1]), np.log(q[1 + J.FIRST] / q[1 + J.FREE]), np.log(q[1 + J.OPEN] / q[1 + J.FREE])) for q in r[r[:, 0] == SHOWN]]
    a = np.array(rows)
    z = (a[:, 3:] - np.median(a[:, 3:], 0)) / a[:, 3:].std(0)
    y, t, s = a[np.argmin((z ** 2).sum(1)), :3].astype(int)
    return (int(y), int(t)), int(s), len(a)


def maps(P, top, y):
    """The wind of one day, and how twelve stations show it: without a law, with one law, with the balance and barometers"""
    level, band = int(np.flatnonzero(winds.LEVELS == CASE[0])[0]), CASE[1]
    day, sector, count = typical()
    w, z, tr, out, off = rebuilt(day, level, band, sector, SHOWN)
    M = Map(sector, band)
    shape = len(M.lat), len(M.lon)
    fast = float(np.ceil(np.hypot(*w.T).max() / 10) * 10)
    P.title('A', 'One day, 12 stations', .02, .13)
    size, step = 1.4, 1.755
    for k, (g, words, color, name) in enumerate(((w, 'true wind and pressure', None, None), (out['free'], 'without a law', FREE, 'free'), (out['first'], 'one law', ONE, 'first'), (out['opened'], 'balance and barometers', FOUND, 'opened'))):
        ax = P.axes(.04 + k * step, y, size, size)
        g = g.reshape(*shape, 2)
        im = M.shade(ax, np.hypot(g[..., 0], g[..., 1]), SPEED, fast)
        M.flow(ax, g, density=.85)
        if not k:
            ax.contour(M.fine[1], M.fine[0], M.smooth(z.reshape(shape)), levels=12, colors='#8d4b7e', linewidths=.8, zorder=4)
            top.text(.04, y - .07, words, size=8)
            continue
        i, j = np.unravel_index(tr, shape)
        ax.plot(M.lon[j], M.lat[i], 'o' if k < 3 else 's', ms=4 if k < 3 else 4.2, color='#f2c14e' if k < 3 else '#e9a3c9', mec=INK, mew=.6, zorder=6, clip_on=False)
        top.plot([.08 + k * step], [y - .1], 'o', ms=4.6, color=color)
        top.text(.15 + k * step, y - .07, words, size=8)
        top.text(.04 + k * step + size, y + size + .13, f'off by {off[name]:.1f} m/s', size=8, ha='right')
    cax = P.axes(.04, y + size + .07, .6, .07)
    P.fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[]).outline.set_linewidth(.4)
    top.text(.69, y + size + .135, f'0 to {fast:.0f} m/s', size=8)
    for x, mark, words in ((3.1, dict(marker='o', ms=4, color='#f2c14e'), 'wind station'), (4.05, dict(marker='s', ms=4.2, color='#e9a3c9'), 'wind station with barometer'), (1.96, None, 'equal pressure')):
        if mark:
            top.plot([x], [.095], ls='', mec=INK, mew=.6, **mark)
        else:
            top.plot([x - .06, x + .14], [.095] * 2, color='#8d4b7e', lw=1)
        top.text(x + (.09 if mark else .19), .13, words, size=8)
    return dict(day=list(day), sector=sector, maps=count, stations=SHOWN, off=off)


def draw(where='measured'):
    plan = {(z['level'], z['band']): z for z in json.loads((J.OUT / 'expected-2022.json').read_text())}
    seen = second.seen(where)
    M = {k: np.nanmean(v, 0) for k, v in seen.items()}
    n, told = J.N, dict(where=where, fields=int(sum(len(v) for v in seen.values())), cases=len(M))
    P = Page(PAGE, 4.56)
    top = P.canvas(z=8)
    told['map'] = maps(P, top, .47)

    y = 2.24
    P.title('B', 'Relative to no law', .02, y)
    key_row(top, .44, y + .18, [(words, color, 'dot') for _, words, color, _ in LAWS] + [('law pays', EXACT_TINT, 'tint')], gap=.14)
    ax = P.axes(.44, y + .34, 3.3, 1.58)
    soft_grid(ax)
    ax.axhspan(.1, 1, color=EXACT_TINT, lw=0, zorder=0, alpha=.55)
    ax.axhline(1, color=INK, lw=.8, zorder=2)
    for k, (j, words, color, mark) in enumerate(LAWS):
        r = np.array([m[:, j] / m[:, J.FREE] for m in M.values()])
        use = np.isfinite(r).all(0)
        g = np.exp(np.log(r[:, use]).mean(0))
        lo, hi = np.quantile(r[:, use], [.1, .9], 0)
        x = n[use] * 1.035 ** (k - 1)
        ax.vlines(x, lo, hi, color=color, lw=.9, alpha=.8, zorder=3)
        ax.plot(x, g, color=color, lw=1.4, marker=mark, ms=4 if mark == 'o' else 3.4, mec='white', mew=.4, zorder=4 + (k == 2))
        told[words] = {f'{int(a)}': float(b) for a, b in zip(n[use], g)}
    ax.set(xscale='log', yscale='log', xlim=(4.6, 100), ylim=(.42, 6))
    log_ticks(ax.xaxis, [5, 10, 20, 40, 90])
    log_ticks(ax.yaxis, [.5, 1, 2, 5])
    ax.set_xlabel('Stations')
    ax.set_ylabel('Error ratio', labelpad=1)

    P.title('C', 'Barometers', 4.06, y)
    key_row(top, 4.46, y + .18, [('added', EXACT, 'dot'), ('alone', ALONE, 'dot')], gap=.14)
    ax = P.axes(4.46, y + .34, 2.2, 1.58)
    soft_grid(ax)
    ax.axhline(1, color=INK, lw=.8, zorder=2)
    few, aloft = n <= FEW, [m for k, m in M.items() if k[0] <= J.ALOFT]
    for j, words, color in ((J.BOTH, 'added', EXACT), (J.HEIGHT, 'alone', ALONE)):
        x = np.array([J.exchange(m, j)[few] for m in aloft])
        known = np.isfinite(x).mean(0) >= .75                                                          # sizes at which the curve of the wind stations reaches the error in three cases of four at least
        q = np.nanquantile(x[:, known], [.25, .5, .75], 0)
        ax.fill_between(n[few][known], q[0], q[2], color=color, alpha=.18, lw=0, zorder=2)
        ax.plot(n[few][known], q[1], color=color, lw=1.4, marker='o', ms=4, mec='white', mew=.4, zorder=4)
        told[f'barometer {words}'] = {f'{int(a)}': [float(v) for v in b] for a, b in zip(n[few][known], q.T)}
    ax.set(xscale='log', xlim=(4.6, 44), ylim=(0, 2.1), yticks=[0, .5, 1, 1.5, 2])
    log_ticks(ax.xaxis, [5, 10, 20, 40])
    ax.set_xlabel('Stations')
    ax.set_ylabel('Wind stations replaced', labelpad=1)
    x = np.array([(J.turn(np.array(plan[k]['errors']), J.BOTH), J.turn(m, J.BOTH)) for k, m in M.items()])
    near = float((np.abs(np.log(x[:, 0] / x[:, 1])) <= np.log(1.5)).mean())
    told['turning first'] = float(np.median([J.turn(m, J.FIRST) for m in M.values()]))
    told['turning'] = dict(within=near, middle=float(np.median(x[:, 1])), least=float(x[:, 1].min()), most=float(x[:, 1].max()))
    P.save('ladder')
    tell('ladder', **told)


if __name__ == '__main__':
    draw(*sys.argv[1:])
