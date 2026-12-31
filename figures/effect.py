"""What the law does to one map: the wind rebuilt from few and from many stations, with the law and without it, and where the air then goes.

python figures/effect.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
import paths  # noqa: E402
import turning  # noqa: E402
import winds  # noqa: E402
import windtest  # noqa: E402
from atmosphere import AT, COAST, curves, needed, READ  # noqa: E402
from look import EXACT, EXACT_TINT, FREE, INK, PAGE, RULE, SOFT, Page, key_row, log_ticks, mpl, soft_grid, tell  # noqa: E402

FEW, MANY = 27, 300
SPEED = mpl.colors.LinearSegmentedColormap.from_list('speed', ['#f5f8fa', '#cfe0ec', '#8fb8d6', '#4a88b8', '#1f5788', '#102f50'])
WRONG = mpl.colors.LinearSegmentedColormap.from_list('wrong', ['#ffffff', '#fbe6da', '#f3b79c', '#dd7463', '#a5324a'])


def typical(level, band):
    """The test map whose gain with few stations and whose loss with many are together closest to the medians over all maps of the case. -> day, sector"""
    rows = []
    for p in sorted((windtest.OUT / 'measured').glob(f'{level}-{band}-*.json')):
        day = tuple(int(v) for v in p.stem.split('-')[-2:])
        r = np.array(json.loads(p.read_text()), float)
        for s in np.unique(r[:, 4]):
            q = r[r[:, 4] == s]
            rows.append((*day, int(s), *(np.log(q[q[:, 0] == n][0, 1] / q[q[:, 0] == n][0, 2]) for n in (FEW, MANY))))
    a = np.array(rows)
    z = (a[:, 3:] - np.median(a[:, 3:], 0)) / a[:, 3:].std(0)
    y, t, s = a[np.argmin((z ** 2).sum(1)), :3].astype(int)
    return (int(y), int(t)), int(s), np.exp(np.median(a[:, 3:], 0) / 2), len(a)


class Map:
    """One sector drawn as a square map: longitudes shrink with the cosine of the middle latitude."""

    def __init__(self, sector, band):
        self.lat = winds.LAT[(winds.LAT >= windtest.BANDS[band][0]) & (winds.LAT <= windtest.BANDS[band][1])]
        self.lon = sector + 2.5 * np.arange(24)
        self.fine = np.linspace(self.lat[-1], self.lat[0], 161), np.linspace(self.lon[0], self.lon[-1], 221)
        self.box = (self.lon[0], self.lon[-1], self.lat[-1], self.lat[0])

    def smooth(self, g):
        return RectBivariateSpline(self.lat[::-1], self.lon, g[::-1])(*self.fine)

    def shade(self, ax, g, cmap, top, coast=True):
        im = ax.imshow(np.clip(self.smooth(g), 0, None), extent=self.box, origin='lower', cmap=cmap, vmin=0, vmax=top, aspect='auto', interpolation='bilinear', zorder=1)
        for f in json.loads(COAST.read_text())['features'] if coast else ():
            x, y = np.array(f['geometry']['coordinates']).T
            for turn in (0, 360):
                ax.plot(x + turn, y, color='#3c4248', lw=.45, zorder=3)
        ax.set(xlim=self.box[:2], ylim=self.box[2:], xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set(visible=True, color=RULE, lw=.6)
        return im

    def flow(self, ax, w, color='#16324b', density=.95, lw=.55):
        la, lo = self.fine
        u, v = (self.smooth(w[..., k]) for k in (0, 1))
        stretch = 1 / np.cos(np.radians(la.mean()))                                       # the map is drawn with degrees of equal length in the middle
        ax.streamplot(lo, la, u * stretch, v, color=color, density=density, linewidth=lw, arrowsize=.45, arrowstyle='-|>', zorder=2)
        ax.set(xlim=self.box[:2], ylim=self.box[2:])


def draw():
    level, band = READ
    k = int(np.flatnonzero(winds.LEVELS == level)[0])
    day, sector, ratio, maps = typical(level, band)
    S, w, true, top = paths.region(day, k, band, sector)
    p = np.random.default_rng([k, *day, sector]).permutation(len(w))
    M = Map(sector, band)
    P = Page(PAGE, 5.6)
    over = P.canvas(z=6)
    W, H, Y1, Y2 = 1.2, 1.2, .62, 2.12
    X = (.04, 1.46, 2.72, 4.14, 5.40)
    fast = float(np.ceil(np.hypot(*true.reshape(-1, 2).T).max() / 10) * 10)
    P.title('A', 'Wind maps', .02, .13)
    P.title('B', 'Air paths', .02, 2.03)
    over.text(X[0], .54, 'true wind', size=8)
    ax = P.axes(X[0], Y1, W, H)
    im = M.shade(ax, np.hypot(true[..., 0], true[..., 1]), SPEED, fast)
    M.flow(ax, true)
    la, lo = (v.ravel() for v in np.meshgrid(np.arange(top - 9, top - 32, -11.), np.arange(sector + 11, sector + 45, 11.), indexing='ij'))
    path = paths.drift(true, top, sector, 2.5, la, lo)
    told = {}
    for g, n in enumerate((FEW, MANY)):
        a, b = X[1 + 2 * g], X[2 + 2 * g] + W
        over.plot([a, b], [.35, .35], color=SOFT, lw=.7)
        over.text((a + b) / 2, .3, f'{n} stations', size=8, ha='center')
        for h, (part, words, color) in enumerate((('closed', 'with the law', EXACT), ('free', 'without', FREE))):
            x = X[1 + 2 * g + h]
            r = paths.rebuild(S, w, p[:n], S, part)
            te = p[n:n + 100]
            off = float(np.sqrt(((r[te] - w[te]) ** 2).sum(1).mean()))
            r = r.reshape(true.shape)
            ax = P.axes(x, Y1, W, H)
            M.shade(ax, np.hypot(r[..., 0], r[..., 1]), SPEED, fast)
            M.flow(ax, r)
            i, j = np.unravel_index(p[:n], true.shape[:2])
            ax.plot(M.lon[j], M.lat[i], 'o', ms=3.6 if n < 50 else 1.3, color='#f2c14e', mec=INK if n < 50 else 'none', mew=.5, zorder=5, clip_on=False)
            over.plot([x + .04], [.505], 'o', ms=4.6, color=color)
            over.text(x + .11, .54, words, size=8)
            over.text(x + W, .54, f'{off:.1f} m/s', size=8, ha='right')
            ax = P.axes(x, Y2, W, H)
            bad = M.shade(ax, np.hypot(*(r - true).transpose(2, 0, 1)), WRONG, 16)
            q = paths.drift(r, top, sector, 2.5, la, lo)
            for v in range(len(la)):
                ax.plot(path[:, v, 1], path[:, v, 0], color=INK, lw=1, zorder=5)
                ax.plot(q[:, v, 1], q[:, v, 0], color=color, lw=1.3, zorder=6)
                ax.plot(*path[-1, v, ::-1], 'o', ms=2.4, color=INK, mew=0, zorder=6)
                ax.plot(*q[-1, v, ::-1], 'o', ms=3, color=color, mec='white', mew=.3, zorder=7)
            km = float(paths.apart(q[-1], path[-1]).mean())
            over.text(x + W, Y2 - .06, f'{km:,.0f} km' if km >= 10 else f'{km:.1f} km', size=8, ha='right')
            told[f'{part}-{n}'] = dict(wind=off, path=km)
    # scales in the place under the true map
    x = X[0]
    for y, name, m, ticks in ((Y2 + .16, 'Wind (m/s)', im, [0, fast / 2, fast]), (Y2 + .62, 'Wind off by (m/s)', bad, [0, 8, 16])):
        over.text(x, y - .04, name, size=8)
        cax = P.axes(x, y, W - .06, .07)
        c = P.fig.colorbar(m, cax=cax, orientation='horizontal', ticks=ticks)
        cax.set_xticklabels([f'{v:.0f}' for v in ticks])
        cax.tick_params(length=2, pad=1.2)
        c.outline.set_linewidth(.4)
    over.plot([x, x + .2], [Y2 + 1.02] * 2, color=INK, lw=1)
    over.plot([x + .2], [Y2 + 1.02], 'o', ms=2.6, color=INK, mew=0)
    over.text(x + .28, Y2 + 1.055, 'true, 12 hours', size=8)
    over.plot([x + .1], [Y2 + 1.17], 'o', ms=3.6, color='#f2c14e', mec=INK, mew=.5)
    over.text(x + .28, Y2 + 1.205, 'station', size=8)

    # below: the same case over all maps
    y0, h = 4.0, 1.18
    expected = {(z['level'], z['band']): z for z in json.loads((windtest.OUT / 'expected.json').read_text())}
    f = windtest.seen('measured')[READ]
    P.title('C', 'Error', .02, 3.62)
    key_row(over, .6, 3.82, [('with the law', EXACT, 'dot'), ('without', FREE, 'dot'), ('law pays', EXACT_TINT, 'tint')], gap=.14)
    ax = P.axes(.6, y0, 1.52, h)
    turn, m = curves(ax, f, expected[READ]), f.mean(0)
    e, far = needed(m, AT)
    ax.annotate('', (far * 1.03, e), (AT, e), arrowprops=dict(arrowstyle='-|>,head_width=.16,head_length=.3', color=INK, lw=1.1, shrinkA=2, shrinkB=0), zorder=6)
    for v in (AT, far):
        ax.plot([v, v], [1e-9, e], color=INK, lw=.7, ls=(0, (2, 1.6)), zorder=2)
    ax.set_ylim(5e-5, 1.6)
    ax.set_yticks([.0001, .001, .01, .1, 1], ['0.0001', '0.001', '0.01', '0.1', '1'])
    ax.set_xticks([5, AT, far, turn, 300], ['5', f'{AT}', f'{far:.0f}', f'{turn:.0f}', '300'])
    ax.minorticks_off()
    ax.set_xlabel('Stations')
    ax.set_ylabel('Error', labelpad=0)

    d = paths.read()[READ]
    N, v = np.array(paths.SIZES), d.mean(0)
    P.title('D', 'End of the path', 2.36, 3.62)
    ax = P.axes(2.82, y0, 1.52, h)
    cross = turning.crossing(N, v[:, 1], v[:, 3])
    ax.axvspan(4, cross, color=EXACT_TINT, lw=0, zorder=0, alpha=.7)
    rng = np.random.default_rng(0)
    boot = np.array([d[i].mean(0) for i in rng.integers(0, len(d), (400, len(d)))])
    for c, color in ((1, EXACT), (3, FREE)):
        ax.vlines(N, *np.quantile(boot[:, :, c], [.025, .975], 0), color=color, lw=1, zorder=3)
        ax.plot(N, v[:, c], 'o-', color=color, ms=3.8, mec='white', mew=.4, zorder=4)
    ax.set(xscale='log', yscale='log', xlim=(4.4, 340), ylim=(.3, 1000))
    log_ticks(ax.xaxis, [5, 12, 40, 300])
    log_ticks(ax.yaxis, [1, 10, 100, 1000])
    ax.set_xlabel('Stations')
    ax.set_ylabel('Off by (km)', labelpad=0)

    P.title('E', 'Every map', 4.6, 3.62)
    ax = P.axes(5.12, y0, 1.36, h)
    lim = (.1, 2000)
    ax.fill_between(lim, [lim[0]] * 2, lim, color=EXACT_TINT, lw=0, alpha=.7, zorder=0)
    ax.plot(lim, lim, color=INK, lw=.7, zorder=1)
    won = {}
    for n, color in ((MANY, '#9aa1a9'), (FEW, '#7e3567'), (AT, '#e07a5f')):
        i = int(np.flatnonzero(N == n)[0])
        ax.plot(d[:, i, 3], d[:, i, 1], 'o', ms=2.6, color=color, mec='white', mew=.25, zorder=2, clip_on=False)
        won[str(n)] = float((d[:, i, 1] < d[:, i, 3]).mean())
    ax.set(xscale='log', yscale='log', xlim=lim, ylim=lim)
    for axis in (ax.xaxis, ax.yaxis):
        log_ticks(axis, [.1, 1, 10, 100, 1000])
    ax.set_xlabel('Without the law (km)')
    ax.set_ylabel('With the law (km)', labelpad=0)
    key_row(over, 5.12, 3.82, [('12', '#e07a5f', 'dot'), ('27', '#7e3567', 'dot'), ('300 stations', '#9aa1a9', 'dot')], gap=.12)
    P.save('effect')
    at = {str(n): [float(v[int(np.flatnonzero(N == n)[0]), c]) for c in (0, 2, 1, 3)] for n in (AT, FEW, 40, MANY)}
    tell('effect', level=level, band=band, day=list(day), sector=sector, maps=maps, fields=len(d), shown=told, turn=float(turn), needed=far, stations=AT, path_turn=float(cross), won=won, mean=at, hours=paths.HOURS, ratios=[float(x) for x in ratio])


if __name__ == '__main__':
    draw()
