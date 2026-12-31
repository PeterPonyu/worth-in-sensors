"""The same law in neural networks: four kinds of network drawn with what they give out; the error of each kind relative to the free network, the same in networks of two shapes on two more years, and in transformers that have read an archive of maps.

python figures/networks.py 2020-2021-2023 | 2022-dev
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import formerjudge  # noqa: E402
import laws  # noqa: E402
import mapsjudge  # noqa: E402
import netjudge  # noqa: E402
import winds  # noqa: E402
import windtest  # noqa: E402
from effect import SPEED, Map, typical  # noqa: E402
from look import EXACT, EXACT_TINT, FOUND, FREE, INK, PAGE, RULE, SOFT, Page, key_row, log_ticks, mpl, soft_grid, tell  # noqa: E402
from overview import LEAK, parts  # noqa: E402

PENALTY = '#8a78b8'
SHAPES = (('small', '2 layers of 96', 'o', '-'), ('large', '3 of 256', 'D', (0, (3, 1.6))))
ARCHIVES = (('12 days', (0, (3, 1.6)), 'D'), ('18 years', '-', 'o'))
KINDS = (('exact', 'law built in', EXACT), ('soft', 'law as penalty', PENALTY), ('open', 'law opened', FOUND))


def potential(M, w, swirl):
    """The function on the map whose turned (swirl) or plain gradient is the wind w, by least squares on the grid"""
    la, lo = np.radians(M.lat), np.radians(M.lon)
    r, c = len(la), len(lo)
    rows, want = [], []
    at = lambda i, j: i * c + j                                                                            # noqa: E731
    for i in range(r):
        for j in range(c):
            for k, (a, b, d) in enumerate((((i, max(j - 1, 0)), (i, min(j + 1, c - 1)), None), ((max(i - 1, 0), j), (min(i + 1, r - 1), j), None))):
                line = np.zeros(r * c)
                gap = (lo[b[1]] - lo[a[1]]) * np.cos(la[i]) if not k else la[b[0]] - la[a[0]]
                line[at(*b)], line[at(*a)] = 1 / gap, -1 / gap
                rows.append(line)
                east, north = w[i, j]
                want.append((north if not k else -east) if swirl else (east if not k else north))
    f = np.linalg.lstsq(np.array(rows), np.array(want), rcond=None)[0]
    return (f - f.mean()).reshape(r, c)


def drawing(P, top):
    """Four networks: a place goes in, waves and layers, and what comes out: the wind itself, or potentials whose derivatives are the wind"""
    day, sector, _, _ = typical(500, 'north')
    k = int(np.flatnonzero(winds.LEVELS == 1000)[0])
    w, law, leak = parts(day, k, 'north', sector)
    M = Map(sector, 'north')
    psi, chi = potential(M, law, True), potential(M, leak, False)
    fast = float(np.quantile(np.hypot(w[..., 0], w[..., 1]), .99))
    HILLS = mpl.colors.LinearSegmentedColormap.from_list('hills', ['#d8e7f2', '#ffffff', '#cfe3d9'])
    AMBER = mpl.colors.LinearSegmentedColormap.from_list('amber', ['#fdf3df', '#ffffff', '#f7dfb4'])
    y, size, step = .46, .62, 1.69

    def small(x, up, what, side):
        ax = P.axes(x, up, side, side)
        if what == 'wind':
            M.shade(ax, np.hypot(w[..., 0], w[..., 1]), SPEED, fast)
            M.flow(ax, w, density=.5, lw=.45)
            return
        f, cmap, line = (psi, HILLS, EXACT) if what == 'psi' else (chi, AMBER, '#b56a0a')
        g = M.smooth(f)
        most = np.abs(g).max()
        ax.contourf(M.fine[1], M.fine[0], g, levels=np.linspace(-most, most, 15), cmap=cmap, zorder=1)
        ax.contour(M.fine[1], M.fine[0], g, levels=np.linspace(-most, most, 15), colors=line, linewidths=.6, linestyles='-', zorder=2)
        ax.set(xlim=M.box[:2], ylim=M.box[2:], xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set(visible=True, color=RULE, lw=.6)

    def arrow(x0, x1, up, color=SOFT):
        top.annotate('', (x1, up), (x0, up), arrowprops=dict(arrowstyle='-|>,head_width=.14,head_length=.24', color=color, lw=1, shrinkA=0, shrinkB=0), zorder=6)
    for i, (words, color, out) in enumerate((('without the law', FREE, 'wind'), ('law as penalty', PENALTY, 'wind'), ('law built in', EXACT, 'psi'), ('law opened', FOUND, 'both'))):
        x = .04 + i * step
        top.plot([x + .04], [.31], 'o', ms=4.6, color=color, mew=0)
        top.text(x + .12, .35, words, size=8)
        mid = y + size / 2
        rows = np.linspace(mid - .25, mid + .25, 5)
        for a, b in ((x + .1, x + .3), (x + .3, x + .5)):                                                 # two layers between waves and output
            for p in rows:
                top.plot([a, b], [[p] * 5, rows], color='#c5ccd3', lw=.35, zorder=1)
        for a, face in ((x + .1, '#eef1f4'), (x + .3, color), (x + .5, color)):
            top.plot([a] * 5, rows, 'o', ms=4.2, mfc=face, mec='#5b636b' if face == '#eef1f4' else 'white', mew=.5, zorder=3)
        if out == 'both':
            small(x + .7, y - .02, 'psi', .3)
            small(x + .7, y + .34, 'chi', .3)
        else:
            small(x + .7, mid - (.24 if out == 'psi' else size / 2), out, .48 if out == 'psi' else size)
        if out != 'wind':
            a = x + (1.03 if out == 'both' else 1.2)
            arrow(a, a + (.13 if out == 'both' else .1), mid)
            small(x + (1.18 if out == 'both' else 1.32), mid - (.22 if out == 'both' else .15), 'wind', .44 if out == 'both' else .3)
    for x, words in ((.04, 'two winds'), (.04 + step, 'two winds, spreading penalized'), (.04 + 2 * step, 'swirl, then its slope'), (.04 + 3 * step, 'swirl and a small leak')):
        top.text(x, y + size + .17, words, size=8)


def draw(name='2020-2021-2023'):
    m = netjudge.cases(name)
    n = np.array(sorted(m.index.get_level_values('n').unique()))
    turns, told = netjudge.verdict(name)
    rng = np.random.default_rng(0)
    P = Page(PAGE, 4.02)
    top = P.canvas(z=5)
    P.title('A', 'Four networks', .02, .13)
    drawing(P, top)
    down = 1.42

    P.title('B', 'Relative to no law', .02, down + .13)
    key_row(top, .44, down + .31, [(words, color, 'dot') for _, words, color in KINDS], gap=.1)
    key_row(top, 2.46, down + .1, [('law pays', EXACT_TINT, 'tint')])
    ax = P.axes(.44, down + .42, 2.62, 1.8)
    soft_grid(ax)
    ax.axhspan(.1, 1, color=EXACT_TINT, lw=0, zorder=0, alpha=.55)
    ax.axhline(1, color=INK, lw=.8, zorder=2)
    told['quantiles'] = {}
    for j, (kind, _, color) in enumerate(KINDS):
        r = np.exp(np.log(m[kind] / m.free)).unstack('n')
        for k, size in enumerate(n):
            v, x = r[size].to_numpy(), k + (j - 1) * .26
            lo, hi = np.quantile(v, [.1, .9])
            ax.plot(x + rng.uniform(-.07, .07, len(v)), v, 'o', ms=1.5, color=color, mew=0, alpha=.5, zorder=3)
            ax.plot([x, x], [lo, hi], color=color, lw=.9, zorder=4)
            ax.plot([x], [np.exp(np.log(v).mean())], 'o', ms=4.6, color=color, mec='white', mew=.5, zorder=5)
            told['quantiles'][f'{kind}-{size}'] = [float(lo), float(np.exp(np.log(v).mean())), float(hi)]
    ax.set(yscale='log', xlim=(-.55, len(n) - .45), ylim=(.28, 50))
    ax.set_xticks(range(len(n)), [str(v) for v in n])
    log_ticks(ax.yaxis, [.3, 1, 3, 10, 30])
    ax.set_xlabel('Stations')
    ax.set_ylabel('Error ratio', labelpad=1)

    P.title('C', 'Two more years', 3.24, down + .13)
    ax = P.axes(3.56, down + .42, 1.36, 1.8)
    soft_grid(ax)
    ax.axhspan(.1, 1, color=EXACT_TINT, lw=0, zorder=0, alpha=.55)
    ax.axhline(1, color=INK, lw=.8, zorder=2)
    told['further'], key = {}, []
    for shape, words, mark, style in SHAPES:
        t = mapsjudge.rows(windtest.OUT / 'nets-2', shape)
        g = np.log(t.groupby(['level', 'band', 'n', 'net']).error.mean().unstack())
        for kind, color in (('exact', EXACT), ('open', FOUND)):
            r = np.exp((g[kind] - g.free).groupby(level='n').mean())
            ax.plot(r.index, r, color=color, lw=1.3, ls=style, marker=mark, ms=3.4 if mark == 'o' else 3, mec=color if mark == 'D' else 'white', mfc='white' if mark == 'D' else color, mew=.8 if mark == 'D' else .4, zorder=3)
            told['further'][f'{shape}-{kind}'] = {str(k): float(v) for k, v in r.items()}
        w = t[t.n == t.n.min()].pivot_table(index=['level', 'band', 'year', 'record', 'sector'], columns='net', values='error')                              # field by field at the smallest size
        wild = w.exact > 2
        told['further'][f'{shape}-wild'] = dict(stations=int(t.n.min()), fields=len(w), wild=int(wild.sum()), largest=float(w.exact.max()), others=[float(w.exact[~wild].mean()), float(w.free[~wild].mean())])
        key.append((words, INK, style))
    ax.set(xscale='log', yscale='log', xlim=(7, 155), ylim=(.6, 12))
    log_ticks(ax.xaxis, [10, 30, 100])
    log_ticks(ax.yaxis, [1, 3, 10])
    ax.set_xlabel('Stations')
    ax.set_ylabel('Error ratio', labelpad=1)
    key_row(P.canvas(z=6), 3.3, down + .31, key, gap=.08)

    P.title('D', 'With an archive', 5.08, down + .13)
    ax = P.axes(5.42, down + .42, 1.28, 1.8)
    soft_grid(ax)
    ax.axhspan(.1, 1, color=EXACT_TINT, lw=0, zorder=0, alpha=.55)
    ax.axhline(1, color=INK, lw=.8, zorder=2)
    t = formerjudge.load(windtest.OUT / 'formers')
    e = np.log(t[t['shape'] == 'base'].groupby(['archive', 'n', 'case', 'kind']).error.mean().unstack())
    told['archive'] = {}
    for archive in e.index.get_level_values('archive').unique():
        for kind, color in (('exact', EXACT), ('open', FOUND)):
            r = np.exp((e.loc[archive][kind] - e.loc[archive].free).groupby(level='n').mean())
            told['archive'][f'{archive}, {kind}'] = {str(k): float(v) for k, v in r.items()}
            for words, style, mark in ARCHIVES:
                if words == archive:
                    ax.plot(r.index, r, color=color, lw=1.3, ls=style, marker=mark, ms=3.4 if mark == 'o' else 3, mec=color if mark == 'D' else 'white', mfc='white' if mark == 'D' else color, mew=.8 if mark == 'D' else .4, zorder=4)
    ax.set(xscale='log', yscale='log', xlim=(7, 155), ylim=(.94, 1.45))
    log_ticks(ax.xaxis, [10, 30, 100])
    log_ticks(ax.yaxis, [1, 1.2, 1.4])
    ax.set_yticklabels(['1', '1.2', '1.4'])
    ax.set_xlabel('Stations')
    key_row(P.canvas(z=7), 5.14, down + .31, [(words, INK, style) for words, style, _ in ARCHIVES], gap=.1)
    P.save('networks')
    tell('networks', name=name, **told)


if __name__ == '__main__':
    draw(*sys.argv[1:])
