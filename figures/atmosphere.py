"""The atmosphere as a dial: where the wind leaves the law, and the turning point at every height. The two error curves are drawn by effect.py.

python figures/atmosphere.py measured | tried
"""
import os
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import turning  # noqa: E402
import winds  # noqa: E402
import windtest  # noqa: E402
from look import EXACT, EXACT_TINT, FREE, INK, PAGE, RULE, Page, log_ticks, mpl, soft_grid, tell  # noqa: E402

COAST = Path(os.environ.get('DATA_FOLDER', 'data')) / 'natural-earth/ne_110m_coastline.geojson'
SHOWN = ((300, 'High up, 300 hPa'), (1000, 'At the ground, 1000 hPa'))
BELTS = {'north': ('North', '#2f5d8a'), 'tropics': ('Tropics', '#c4622d'), 'south': ('South', '#5b8c5a')}
READ, AT = (500, 'north'), 12                                                              # the case of panel b, and the stations at which the worth is read
N = np.array(windtest.SIZES)


def leak_map(level):
    """Share of spreading in the squared derivatives of the wind, over the days of 2022: divergence^2 / (divergence^2 + vorticity^2), smoothed over neighbours."""
    k, a = int(np.flatnonzero(winds.LEVELS == level)[0]), windtest.laws.EARTH * 1e6
    lat, step = np.radians(winds.LAT), np.radians(2.5)
    d2 = z2 = 0.
    for y, t in windtest.days((2022,)):
        u, v = (np.load(winds.HOME / f'{c}-{y}-{t:04d}.npy', mmap_mode='r')[k].astype(float) for c in 'uv')
        cos = np.maximum(np.cos(lat), .05)[:, None]
        east = lambda f: (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2 * step) / (a * cos)                          # noqa: E731
        north = lambda f: -np.gradient(f, step, axis=0) / a                                                       # noqa: E731  (rows go south)
        d2, z2 = d2 + (east(u) + north(v * cos) / cos) ** 2, z2 + (east(v) - north(u * cos) / cos) ** 2
    box = lambda f: sum(np.roll(np.pad(f, ((1, 1), (0, 0)), 'edge'), s, 1)[1 + r:74 + r] for s in (-1, 0, 1) for r in (-1, 0, 1))             # noqa: E731
    return box(d2) / (box(d2) + box(z2))


def coast(ax):
    for f in json.loads(COAST.read_text())['features']:
        x, y = np.array(f['geometry']['coordinates']).T
        ax.plot(x, y, color='#3c4248', lw=.4, zorder=4)


def world(ax, share, top):
    cmap = mpl.colors.LinearSegmentedColormap.from_list('leak', ['#f4f6f8', '#fbe3c3', '#f2a65e', '#d9543a', '#8d1f17'])
    img = np.roll(share, 72, 1)                                                                                                             # from 0..360 to -180..180
    im = ax.imshow(img, extent=(-181.25, 178.75, -91.25, 91.25), cmap=cmap, vmin=0, vmax=top, interpolation='bilinear', aspect='auto', zorder=1)
    coast(ax)
    for lo, hi in windtest.BANDS.values():
        for v in (lo, hi):
            ax.axhline(v, color=INK, lw=.5, ls=(0, (2, 2)), zorder=5)
    ax.set(xlim=(-180, 178), ylim=(-78, 82), xticks=[], yticks=[])
    for s in ax.spines.values():
        s.set(visible=True, color=RULE, lw=.6)
    return im


def curves(ax, f, z):
    """Dots: measured, with 95 % intervals over fields. Lines: from 2022 alone. -> the number of stations up to which the law pays"""
    rng = np.random.default_rng(0)
    c, m = np.array(z['curve']), f.mean(0)
    boot = np.array([f[i, :, :2].mean(0) for i in rng.integers(0, len(f), (400, len(f)))])
    lo, hi = np.quantile(boot, [.025, .975], 0)
    turn = turning.crossing(N, m[:, 0], m[:, 1])
    if turn > 5:
        ax.axvspan(4, min(turn, 400), color=EXACT_TINT, lw=0, zorder=0, alpha=.7)
    for k, color in ((0, EXACT), (1, FREE)):
        ax.plot(N, c[:, k + 1], color=color, lw=1.4, zorder=3)
        ax.vlines(N, lo[:, k], hi[:, k], color=color, lw=1, zorder=4)
        ax.plot(N, m[:, k], 'o', ms=3.8, color=color, mec='white', mew=.4, zorder=5)
    ax.set(xscale='log', yscale='log', xlim=(4.4, 340))
    return turn


def needed(m, n):
    """Stations that the model without the law needs for the error that the law reaches with n of them."""
    law, free = m[:, 0], np.minimum.accumulate(m[:, 1])
    e = law[N == n][0]
    return float(e), float(np.exp(np.interp(np.log(e), np.log(free)[::-1], np.log(N)[::-1])))


def draw(where='measured'):
    expected = {(z['level'], z['band']): z for z in json.loads((windtest.OUT / 'expected.json').read_text())}
    fields = windtest.seen(where)
    P = Page(PAGE, 3.6)
    P.title('A', 'The leak', .02, .13)
    maps = {level: leak_map(level) for level, _ in SHOWN}
    for k, (level, words) in enumerate(SHOWN):
        y = .38 + k * 1.5
        ax = P.axes(.52, y, 2.44, 1.24)
        im = world(ax, maps[level], .5)
        P.text(.52, y - .045, words, size=8)
        for b, (name, color) in BELTS.items():                                                # beside the map, at the middle of the belt
            P.text(.47, y + 1.24 * (82 - np.mean(windtest.BANDS[b])) / 160 + .04, name, size=8, color=color, ha='right')
    cax = P.axes(.62, 3.24, 1.0, .08)
    P.fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0, .25, .5])
    cax.set_xticklabels(['0', '25', '50'])
    cax.tick_params(length=2, pad=1.5)
    P.text(1.74, 3.315, 'spreading air (%)', size=8)
    fields_, m = fields[READ], fields[READ].mean(0)
    turn = turning.crossing(N, m[:, 0], m[:, 1])
    e, far = needed(m, AT)
    told = {f'{READ[0]}-{READ[1]}': dict(measured=turn, expected=expected[READ]['hurts'], fields=len(fields_), stations=AT, needed=far)}

    P.title('B', 'Turning points', 3.2, .13)
    height, near, all_ = -np.log(winds.LEVELS / 1000), 0, 0
    show = [1000, 700, 500, 300, 200, 100, 50, 20, 10]
    for k, (b, (words, color)) in enumerate(BELTS.items()):
        ax = P.axes(3.72 + k * 1.02, .42, .94, 2.7)
        soft_grid(ax, 'x')
        e = np.array([np.clip(expected[(int(p), b)]['hurts'], 5, 300) for p in winds.LEVELS])
        m = np.array([np.clip(turning.crossing(N, *fields[(int(p), b)].mean(0)[:, :2].T), 5, 300) for p in winds.LEVELS])
        near, all_ = near + int((np.abs(np.log2(m / e)) <= 1).sum()), all_ + len(m)
        ax.fill_betweenx(height, e / 2, e * 2, color='#e4e7ea', lw=0, zorder=1)
        ax.plot(e, height, color=color, lw=1.4, zorder=3)
        ax.plot(m, height, 'o', ms=3.8, color=color, mec='white', mew=.4, zorder=4, clip_on=False)
        ax.set(xscale='log', xlim=(3.6, 220), ylim=(-.12, 4.75))
        log_ticks(ax.xaxis, [5, 20, 100])
        ax.set_yticks([-np.log(p / 1000) for p in show], [str(p) for p in show] if not k else [])
        ax.text(.5, 1.015, words, size=8, transform=ax.transAxes, ha='center', va='bottom')
        if not k:
            ax.set_ylabel('Pressure (hPa)', labelpad=1)
        if k == 1:
            ax.set_xlabel('Law pays up to (stations)')
    P.save('atmosphere')
    tell('atmosphere', where=where, examples=told, near=[near, all_], leak={str(level): float(np.average(maps[level], weights=np.cos(np.radians(winds.LAT))[:, None] * np.ones(144))) for level, _ in SHOWN},
         turns={f'{p}-{b}': [float(turning.crossing(N, *f.mean(0)[:, :2].T)), float(expected[(p, b)]['hurts'])] for (p, b), f in fields.items()})


if __name__ == '__main__':
    draw(*sys.argv[1:])
