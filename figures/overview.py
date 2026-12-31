"""What is studied: five measured systems with their sensors, the law and its leak in a real wind map, and the decision that is computed before a sensor is installed.

python figures/overview.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1])]
import balloons  # noqa: E402  (the data, not the figure of the same name)

sys.path[:0] = [str(HERE.parent)]
import heights  # noqa: E402
import laws  # noqa: E402
import paths  # noqa: E402
import roadtest  # noqa: E402
import winds  # noqa: E402
import windtest  # noqa: E402
from atmosphere import COAST, READ  # noqa: E402
from curves import BANDS, OUT as SOUND  # noqa: E402
from effect import Map, SPEED, typical  # noqa: E402
from look import ALARM, EXACT, EXACT_TINT, FOUND, FREE, INK, PAGE, RULE, SOFT, Circle, FancyBboxPatch, Page, Polygon, mpl, tell  # noqa: E402

WAVE = mpl.colors.LinearSegmentedColormap.from_list('wave', ['#a5324a', '#dd7463', '#f7e4dc', '#f4f6f8', '#d9e8f2', '#4a88b8', '#1f4f7c'])
LEAK = mpl.colors.LinearSegmentedColormap.from_list('leak', ['#fffaf0', '#f7d9a0', FREE, '#a8620b'])
JAM = mpl.colors.LinearSegmentedColormap.from_list('jam', ['#a5324a', '#e07a5f', '#f2c14e', '#7fb7a3', '#2f7f7a'])


def globe(ax, day, level, lon0=-55., lat0=42.):
    """The Earth from space: wind speed of one height in colour, the paths of parcels over nine hours as lines"""
    u, v = (np.load(winds.HOME / f'{c}-{day[0]}-{day[1]:04d}.npy')[level].astype(float) for c in 'uv')
    g = np.concatenate([np.stack([u, v], -1)] * 2 + [np.stack([u, v], -1)[:, :1]], 1)                                     # twice around, so that no path meets an edge
    a0, b0 = np.radians(lat0), np.radians(lon0)

    def project(lat, lon):
        a, b = np.radians(lat), np.radians(lon) - b0
        return np.cos(a) * np.sin(b), np.cos(a0) * np.sin(a) - np.sin(a0) * np.cos(a) * np.cos(b), np.sin(a0) * np.sin(a) + np.cos(a0) * np.cos(a) * np.cos(b)
    x, y = np.meshgrid(np.linspace(-1, 1, 700), np.linspace(-1, 1, 700))
    r = np.hypot(x, y)
    c = np.arcsin(np.clip(r, 0, 1))
    lat = np.degrees(np.arcsin(np.clip(np.cos(c) * np.sin(a0) + y * np.sin(a0 * 0 + c) * np.cos(a0) / np.maximum(r, 1e-9), -1, 1)))
    lon = (lon0 + np.degrees(np.arctan2(x * np.sin(c), r * np.cos(a0) * np.cos(c) - y * np.sin(a0) * np.sin(c)))) % 360
    w = paths.between(g, 90, 0, 2.5, lat, lon)
    rgb = SPEED(np.clip(np.hypot(w[..., 0], w[..., 1]) / 50, 0, 1))
    rgb[..., :3] *= (.72 + .28 * np.sqrt(np.clip(1 - r ** 2, 0, 1)))[..., None]                                            # a little shade towards the rim
    rgb[..., 3] = np.clip((1 - r) * 350, 0, 1)
    ax.imshow(rgb, extent=(-1, 1, -1, 1), origin='lower', interpolation='bilinear', zorder=1)
    for f in json.loads(COAST.read_text())['features']:
        lo, la = np.array(f['geometry']['coordinates']).T
        X, Y, front = project(la, lo)
        X[front < 0] = np.nan
        ax.plot(X, Y, color='#f7f9fb', lw=.6, zorder=3)
    rng = np.random.default_rng(4)
    q = paths.drift(g, 90, 0, 2.5, np.degrees(np.arcsin(rng.uniform(-.75, .985, 750))), rng.uniform(0, 360, 750), 14)
    X, Y, front = project(q[..., 0], q[..., 1])
    X[front < .08] = np.nan
    ax.plot(X, Y, color='#0c2135', lw=.45, alpha=.75, zorder=2)
    ax.plot(X[-1], Y[-1], 'o', ms=.9, color='#0c2135', mew=0, zorder=2)
    ax.set(xlim=(-1.01, 1.01), ylim=(-1.01, 1.01), aspect='equal')
    ax.axis('off')


def launched(ax, hour=500):
    """Three weather balloons over Europe on the day of the even months with most reports: one arrow per height, up to the right for a wind to the north-east.
    The balloons are those next to 5 west, 12 and 30 degrees east at 52 degrees north with at least 14 of the 16 heights on record."""
    z = np.load(balloons.READ / 'Europe-even.npz')
    k = balloons.HEIGHTS.index(hour)
    seen = np.isfinite(z['W'][..., 0])
    t = int(np.argmax(seen[:, :, k].sum(1)))
    lon, full, level = (z['lon'] + 180) % 360 - 180, np.flatnonzero(seen[t].sum(1) >= 14), 3 - np.log10(np.array(balloons.HEIGHTS, float))
    for x, at in enumerate((-5, 12, 30)):
        i = full[np.hypot((lon[full] - at) * np.cos(np.radians(52)), z['lat'][full] - 52).argmin()]
        full = full[full != i]
        print('balloon', z['number'][i], round(float(lon[i]), 1), round(float(z['lat'][i]), 1))
        w = z['W'][t, i].astype(float)
        ax.plot([x, x], [-.05, 2.2], color='#8a939c', lw=.7, zorder=1)
        ax.quiver(np.full(len(level), x), level, w[:, 0], w[:, 1], np.hypot(*w.T), cmap=mpl.colors.ListedColormap(SPEED(np.linspace(.35, 1, 64))), clim=(0, 45), scale=150, width=.013, headwidth=4, headlength=4.5, zorder=3)
        ax.plot([x], [2.36], 'o', ms=9.5, color=FREE, mec='#a8620b', mew=.6, zorder=4)
        ax.plot([x], [2.19], '^', ms=2.4, color='#a8620b', mew=0, zorder=4)
        ax.plot([x], [-.05], 's', ms=2.4, color=INK, mew=0, zorder=4)
    ax.set(xlim=(-.65, 2.75), ylim=(-.2, 2.62))
    ax.axis('off')
    return int(seen[t, :, k].sum()), z['days'][t].tolist()


def pressure(ax, day, level, sector, band):
    """Lines of equal height of the pressure surface and the wind that follows them"""
    M = Map(sector, band)
    i, j = np.isin(winds.LAT, M.lat), np.isin(winds.LON, M.lon % 360)
    z = np.load(heights.HOME / f'z-{day[0]}-{day[1]:04d}.npy')[level][np.ix_(i, j)].astype(float)
    w = np.stack([np.load(winds.HOME / f'{c}-{day[0]}-{day[1]:04d}.npy')[level][np.ix_(i, j)] for c in 'uv'], -1).astype(float)
    M.shade(ax, 0 * z, mpl.colors.ListedColormap(['#ffffff']), 1, coast=False)
    s = M.smooth(z)
    ax.contourf(M.fine[1], M.fine[0], s, levels=14, cmap=mpl.colors.LinearSegmentedColormap.from_list('z', ['#efe3f0', '#fbf7f2', '#f9dcae']), zorder=1)
    ax.contour(M.fine[1], M.fine[0], s, levels=14, colors='#8d4b7e', linewidths=.6, zorder=2)
    a, b = np.meshgrid(M.lat[1::2], M.lon[1::3], indexing='ij')
    ax.quiver(b, a, w[1::2, 1::3, 0], w[1::2, 1::3, 1], color='#16324b', scale=300, width=.0095, headwidth=4, headlength=4.5, zorder=4)
    ax.set(xlim=M.box[:2], ylim=M.box[2:])


def corner(p):
    """Three axes of a room on paper, seen from a corner above"""
    p = np.asarray(p, float)
    return np.stack([.90 * p[..., 0] - .62 * p[..., 2], p[..., 1] + .30 * p[..., 0] + .38 * p[..., 2]], -1)


def room(ax, position=None):
    """Microphones of one loudspeaker position in the furnished room; colour: the sound pressure at one moment of a tone of 125 Hz"""
    a = np.load(SOUND / 'furnished.npz')
    position = position or max(a['positions'], key=lambda c: len(a[f'R{c}']))
    R, s = a[f'R{position}'], a[f's{position}']
    P = a[f'P{position}'][:, int(np.argmin(np.abs(a['hz'] - 124)))]
    P = P * np.exp(-1j * np.angle(P[np.argmin(((R - s) ** 2).sum(1))]))
    lo, hi = np.minimum(R.min(0), s) - .35, np.maximum(R.max(0), s) + .35
    lo[1], hi[1] = 0., 2.6
    c = np.array([[(lo, hi)[int(b)][k] for k, b in enumerate(f'{v:03b}')] for v in range(8)])
    face = lambda *k: Polygon(corner(c[list(k)]), closed=True, fc='#f3f5f7', ec='#aeb6be', lw=.6, zorder=1)                # noqa: E731
    floor = Polygon(corner(c[[0, 4, 5, 1]]), closed=True, fc='#e7ebef', ec='#aeb6be', lw=.6, zorder=0)
    ax.add_patch(floor)
    ax.add_patch(face(1, 5, 7, 3))
    ax.add_patch(face(4, 5, 7, 6))
    v = np.real(P)
    o = np.argsort(-(R[:, 2]))
    q, foot = corner(R), corner(R * [1, 0, 1])
    ax.vlines(q[o, 0], foot[o, 1], q[o, 1], color='#c7cdd3', lw=.3, zorder=2)
    ax.scatter(q[o, 0], q[o, 1], c=v[o], cmap=WAVE, vmin=-np.quantile(np.abs(v), .9), vmax=np.quantile(np.abs(v), .9), s=7.5, edgecolors='#3b4148', linewidths=.25, zorder=4)
    x = corner(s)
    ax.plot(*x, marker='P', ms=6.5, color='#cd4336', mec='white', mew=.6, zorder=6)
    for r in (.35, .6, .85):
        ax.add_patch(Circle(x, r, fc='none', ec='#cd4336', lw=.7, alpha=1 - r, zorder=5))
    ax.autoscale_view()
    ax.set_aspect('equal')
    ax.axis('off')
    return int(position), len(R)


def road(ax, site='us-101', lane=2, start=None, minutes=9):
    """Every vehicle of one lane as a line through distance and time, coloured by its speed: waves of slow traffic run backwards"""
    t = roadtest.vehicles(site)
    t = t[t.lane_id == lane]
    start = start if start is not None else int(t.s.quantile(.45))
    t = t[(t.s >= start) & (t.s < start + 60 * minutes)]
    lines, speed = [], []
    for _, g in t.groupby('vehicle_id'):
        g = g.sort_values('s')
        x, y, v = (g.s.to_numpy() - start) / 60, g.local_y.to_numpy() * .3048, g.v_vel.to_numpy() * 1.09728
        k = np.flatnonzero(np.diff(x) < .05)
        lines += [[(x[i], y[i]), (x[i + 1], y[i + 1])] for i in k]
        speed += v[k].tolist()
    c = mpl.collections.LineCollection(lines, array=np.array(speed), cmap=JAM, clim=(5, 65), linewidths=.55, capstyle='round')
    ax.add_collection(c)
    ax.set(xlim=(0, minutes), ylim=(20, 640), xticks=[], yticks=[])
    for v in ax.spines.values():
        v.set(visible=True, color=RULE, lw=.6)
    return int(t.vehicle_id.nunique()), c


def parts(day, level, band, sector):
    """The wind of a map split into the part that obeys the law and the part that spreads or gathers, by the covariances fitted to 2022"""
    z = next(z for z in json.loads((windtest.OUT / 'fitted.json').read_text()) if (z['level'], z['band']) == (int(winds.LEVELS[level]), band))
    S, w, true, _ = paths.region(day, level, band, sector)
    A, B = laws.wind(S, S, z['length'], z['shape']), laws.wind(S, S, z['leak_length'], z['shape'], part='leak')
    mean = w.mean(0)
    x = np.linalg.solve((1 - z['share']) * A + z['share'] * B + 1e-4 * np.eye(2 * len(w)), (w - mean).ravel())
    law, leak = ((1 - z['share']) * A @ x).reshape(true.shape) + mean, (z['share'] * B @ x).reshape(true.shape)
    return true, law, leak


def arrow(c, x0, x1, y, color=SOFT):
    c.annotate('', (x1, y), (x0, y), arrowprops=dict(arrowstyle='-|>,head_width=.2,head_length=.35', color=color, lw=1.2, shrinkA=0, shrinkB=0), zorder=6)


def draw():
    level, band = READ
    k = int(np.flatnonzero(winds.LEVELS == level)[0])
    day, sector, _, _ = typical(level, band)
    P = Page(PAGE, 3.92)
    over = P.canvas(z=8)
    told = {}
    P.title('A', 'Five systems', .02, .13)
    X, W = (.02, 1.37, 2.72, 4.07, 5.42), 1.27
    for x, words in zip(X, ('wind', 'weather balloons', 'wind and pressure', 'sound in a room', 'traffic')):
        over.text(x + W / 2, .36, words, size=8, ha='center')
    globe(P.axes(X[0], .44, W, W), day, k)
    told['balloons'] = launched(P.axes(X[1], .44, W, W))
    pressure(P.axes(X[2] + .04, .48, W - .08, W - .08), day, k, sector, band)
    told['room'] = room(P.axes(X[3] - .03, .44, W + .06, W))
    told['vehicles'], c = road(P.axes(X[4] + .04, .48, W - .08, W - .08))
    for x, words in zip(X, ('air neither spreads', 'the same law,', 'pressure steers', 'the wave equation,', 'no vehicle appears')):
        over.text(x + W / 2, 1.87, words, size=8, ha='center', color=INK)
    for x, words in zip(X, ('nor gathers', 'real balloons', 'the wind', 'one loudspeaker', 'or vanishes')):
        over.text(x + W / 2, 2.0, words, size=8, ha='center', color=INK)

    P.title('B', 'Law and leak', .02, 2.36)
    low = int(np.flatnonzero(winds.LEVELS == 1000)[0])
    w, law, leak = parts(day, low, band, sector)
    M, H, y = Map(sector, band), .98, 2.72
    top = float(np.quantile(np.hypot(w[..., 0], w[..., 1]), .99))
    for x, g, words, color in ((.02, w, 'wind at the ground', INK), (1.24, law, 'swirl: obeys the law', EXACT), (2.46, leak, 'spreading: the leak', FREE)):
        ax = P.axes(x, y, H, H)
        M.shade(ax, np.hypot(g[..., 0], g[..., 1]), SPEED if color != FREE else LEAK, top, coast=False)
        M.flow(ax, g, color='#16324b' if color != FREE else '#5b3505', density=.75)
        over.text(x + H / 2, y - .06, words, size=8, ha='center')
    over.text(1.12, y + H / 2 + .05, '=', size=13, ha='center')
    over.text(2.34, y + H / 2 + .05, '+', size=13, ha='center')
    e = lambda g: float((g ** 2).sum())                                                                                    # noqa: E731
    told['leak_energy'] = e(leak) / (e(law - law.reshape(-1, 2).mean(0)) + e(leak))

    P.title('C', 'Decision before installation', 3.72, 2.36)
    # an archive of maps, two error curves computed from it, and what follows
    x0 = 3.74
    for s in range(4, -1, -1):
        ax = P.axes(x0 + .055 * s, y + .12 + .055 * (4 - s), .62, .62, zorder=4 - s)
        q = np.stack([np.load(winds.HOME / f'{c}-2022-{60 * (5 * s + 3):04d}.npy')[k][np.ix_(np.isin(winds.LAT, M.lat), np.isin(winds.LON, M.lon % 360))] for c in 'uv'], -1).astype(float)
        M.shade(ax, np.hypot(q[..., 0], q[..., 1]), SPEED, 45, coast=False)
    over.text(x0 + .42, y + 1.09, 'archive', size=8, ha='center')
    arrow(over, x0 + .88, x0 + 1.03, y + .5)
    ax = P.axes(x0 + 1.2, y + .06, .86, .84)
    z = next(z for z in json.loads((windtest.OUT / 'expected.json').read_text()) if (z['level'], z['band']) == READ)
    n, a, b = np.array(z['curve'])[:, :3].T
    turn = z['hurts']
    ax.axvspan(4, turn, color=EXACT_TINT, lw=0, alpha=.8, zorder=0)
    ax.plot(n, a, color=EXACT, lw=1.6)
    ax.plot(n, b, color=FREE, lw=1.6)
    i = np.interp(np.log(turn), np.log(n), np.log(a))
    ax.plot([turn], [np.exp(i)], 'o', ms=5, mfc='white', mec=INK, mew=1, zorder=5)
    ax.set(xscale='log', yscale='log', xlim=(4.6, 330), yticks=[])
    ax.vlines(turn, ax.get_ylim()[0], np.exp(i), color=INK, lw=.8, ls=(0, (1.2, 1.2)), zorder=2)
    ax.set_ylim(ax.get_ylim())
    ax.set_xticks([turn], [f'{turn:.0f}'])
    ax.minorticks_off()
    ax.tick_params(axis='x', length=2.5, pad=1.5)
    ax.set_xlabel('sensors', labelpad=0)
    ax.set_ylabel('error', labelpad=2)
    arrow(over, x0 + 2.12, x0 + 2.29, y + .5)
    for j, (words, more, color) in enumerate((('fewer', 'build it in', EXACT), ('about as many', 'open it', FOUND), ('more', 'leave it out', FREE))):
        yy = y + .02 + j * .335
        over.add_patch(FancyBboxPatch((x0 + 2.36, yy), .6, .27, boxstyle='round,pad=0,rounding_size=.05', fc=color, ec='none', alpha=.9))
        over.text(x0 + 2.66, yy + .12, words if j != 1 else 'near it', size=8, ha='center', color='white' if j != 2 else INK)
        over.text(x0 + 2.66, yy + .235, more, size=8, ha='center', color='white' if j != 2 else INK)
    P.save('overview')
    tell('overview', turn=float(turn), day=list(day), sector=sector, **told)


if __name__ == '__main__':
    draw()
