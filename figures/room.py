"""A loudspeaker among the microphones: the sound field rebuilt from a few of them in three ways, where the recordings say the source stands, and the error at every position.

python figures/room.py furnished | empty
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1]), str(HERE.parents[1] / 'enclosed-source-rooms'), str(HERE.parents[1] / 'first-room')]
import compare  # noqa: E402
import fields  # noqa: E402
import scan  # noqa: E402
from curves import BANDS, OUT  # noqa: E402
from look import EXACT, FOUND, FREE, INK, PAGE, RULE, SOFT, Page, key_row, log_ticks, mpl, soft_grid, tell, width  # noqa: E402

PRIORS = (('closed', 'exact law', EXACT), ('generic', 'without the law', FREE), ('found', 'exact law and found source', FOUND))
SHOWN = (63, 125, 250, 500)


def recordings(room, position, band, use, seed=0):
    a = np.load(OUT / f'{room}.npz')
    hz = BANDS[band]
    P, R, s = a[f'P{position}'][:, np.isin(a['hz'], hz)], a[f'R{position}'], a[f's{position}']
    return P, R, s, np.random.default_rng(seed).choice(len(R), min(use, len(R)), False), 2 * np.pi * hz / 343.


def one(what):
    """Search with the recordings of a few microphones. -> position, distance from the loudspeaker in cm, is it among the microphones?"""
    P, R, s, i, waves = recordings(*what)
    x, gain, among = scan.find(R[i], P[i], waves)
    return what[1], float(100 * np.linalg.norm(x - s)), bool(among), x.tolist()


WAVE = mpl.colors.LinearSegmentedColormap.from_list('wave', ['#8c2a41', '#dd7463', '#f7ddd2', '#f7f8f9', '#d3e4f0', '#4a88b8', '#173f66'])
MAPS = (('closed', 'exact law', EXACT), ('generic', 'without the law', FREE), ('closed + found', 'exact law and found source', FOUND))


def errors(what):
    """Errors of the three models at the microphones that were not read, in dB, and the place found from the ones that were"""
    room, position, band, use = what
    P, R, s, i, waves = recordings(room, position, band, use)
    x, rest = scan.find(R[i], P[i], waves)[0], np.setdiff1d(np.arange(len(R)), i)
    Y = P / np.sqrt((np.abs(P[i]) ** 2).mean(0))
    out = fields.predict(R[i], R[rest], Y[i], BANDS[band], None, lambda *_: x, both=False)
    e = [float(10 * np.log10((np.abs(out[n][1] - Y[rest]) ** 2).sum() / (np.abs(Y[rest]) ** 2).sum())) for n, _, _ in MAPS]
    return position, int((np.abs(R[:, 1] - s[1]) < .15).sum()), x.tolist(), e


def sound(P, top, room, position, x, y, band=125, use=32, w=2.04, h=1.62):
    """The sound at the height of the loudspeaker at one moment, rebuilt from the recordings of a few microphones in three ways. Every dot is a microphone at that height in the colour of what
    it measured: where the map is right the dot disappears in it. -> errors in dB at the microphones that were not read"""
    P_, R, s, i, waves = recordings(room, position, band, use)
    hz = BANDS[band]
    f = int(np.argmin(np.abs(hz - 124)))
    size = np.sqrt((np.abs(P_[i]) ** 2).mean(0))
    Y, rest = P_ / size, np.setdiff1d(np.arange(len(R)), i)
    near = np.abs(R[:, 1] - s[1]) < .15
    mid, half = (R[near].min(0) + R[near].max(0)) / 2, max(np.ptp(R[near, 0]) / w, np.ptp(R[near, 2]) / h) / 2 * 1.14
    g = np.linspace(mid[2] - half * w, mid[2] + half * w, 128), np.linspace(mid[0] - half * h, mid[0] + half * h, 102)
    Z, X = np.meshgrid(*g)
    to = np.column_stack([X.ravel(), np.full(X.size, s[1]), Z.ravel()])
    out = fields.predict(R[i], np.vstack([to, R[rest]]), Y[i], hz, None, lambda *_: x, both=False)
    turn = np.exp(-1j * np.angle(out['closed + found'][1][np.argmin(np.abs(((to - s) ** 2).sum(1) - .09)), f]))
    v = np.real(Y[:, f] * turn)
    most, told = float(np.quantile(np.abs(v[near]), .97)), {}
    for k, (name, words, color) in enumerate(MAPS):
        q = out[name][1]
        ax = P.axes(.04 + k * (w + .16), y, w, h)
        im = ax.imshow(np.real(q[:len(to), f] * turn).reshape(X.shape), extent=(g[0][0], g[0][-1], g[1][0], g[1][-1]), origin='lower', cmap=WAVE, vmin=-most, vmax=most, interpolation='bilinear', zorder=1)
        read = np.isin(np.arange(len(R)), i)
        for use_, edge, lw, ms in ((near & ~read, '#5b636b', .3, 9), (near & read, INK, .9, 13)):
            ax.scatter(R[use_, 2], R[use_, 0], c=v[use_], cmap=WAVE, vmin=-most, vmax=most, s=ms, edgecolors=edge, linewidths=lw, zorder=3)
        ax.plot(s[2], s[0], marker='P', ms=7, color='#cd4336', mec='white', mew=.7, zorder=5)
        if k == 2:
            ax.plot(x[2], x[0], 'o', ms=11, mfc='none', mec=INK, mew=1.1, zorder=6)
        ax.set(xlim=(g[0][0], g[0][-1]), ylim=(g[1][0], g[1][-1]), xticks=[], yticks=[])
        for e in ax.spines.values():
            e.set(visible=True, color=RULE, lw=.6)
        off = q[len(to):] - Y[rest]
        told[name] = float(10 * np.log10((np.abs(off) ** 2).sum() / (np.abs(Y[rest]) ** 2).sum()))
        top.plot([.09 + k * (w + .16)], [y - .1], 'o', ms=4.6, color=color)
        top.text(.16 + k * (w + .16), y - .06, words, size=8)
        top.text(.04 + k * (w + .16) + w, y - .06, f'{told[name]:.0f} dB'.replace('-', '\u2212'), size=8, ha='right')
    return im, 1 / (2 * half), dict(position=int(position), microphones=len(R), used=len(i), shown=int(near.sum()), errors=told)                      # inches for a metre


def draw(room='furnished'):
    m = compare.measured(room).rename(columns={'closed + found': 'found'})
    count = m.index.to_frame(index=False).groupby('position').n.max()
    big = [int(p) for p in count[count == count.max()].index]                                                                                     # the positions with the most microphones
    w = pd.DataFrame([json.loads(p.read_text()) for p in sorted((OUT / f'{room}-worth').glob('*.json'))])
    P = Page(PAGE, 4.42)
    top = P.canvas(z=8)
    P.title('A', 'The sound field', .02, .13)
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(one, [(room, int(p), 125, 64) for p in np.load(OUT / f'{room}.npz')['positions']]))
        shown = list(pool.map(errors, [(room, int(p), 125, 32) for p in np.load(OUT / f'{room}.npz')['positions']]))
    off, middle = np.array([f[1] for f in found]), np.median([f[3] for f in shown], 0)
    typical = min((f for f in shown if f[1] >= 20), key=lambda f: np.abs(np.array(f[3]) - middle).sum())                                          # of the positions with 20 microphones at the height of the map, the one whose three errors are closest to the medians
    im, metre, told = sound(P, top, room, typical[0], np.array(typical[2]), .5)
    told |= dict(medians=dict(zip((m[0] for m in MAPS), middle.tolist())), median_cm=float(np.median(off)), largest_cm=float(off.max()), among=int(sum(f[2] for f in found)), searched=len(found))
    x = 1.4
    for mark, words, gap in ((dict(marker='P', ms=6, color='#cd4336', mec='white', mew=.5), 'loudspeaker', .72), (dict(marker='o', ms=7, mfc='none', mec=INK, mew=1), 'found', .42),
                             (dict(marker='o', ms=4, mfc='white', mec=INK, mew=.9), 'read', .38), (dict(marker='o', ms=3.4, mfc='white', mec='#5b636b', mew=.4), 'not read', .56)):
        top.plot([x], [.1], ls='', **mark)
        top.text(x + .08, .135, words, size=8)
        x += .1 + gap
    top.plot([x, x + .5 * metre], [.1] * 2, color=INK, lw=1.4, solid_capstyle='butt')
    top.text(x + .5 * metre + .06, .135, '0.5 m', size=8)
    cax = P.axes(4.98, .075, .5, .07)
    P.fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[]).outline.set_linewidth(.4)
    top.text(5.55, .135, 'pressure, low to high', size=8)

    P.title('B', 'Off by', .02, 2.4)
    ax = P.axes(.44, 2.66, .52, 1.36)
    soft_grid(ax)
    ax.plot(np.random.default_rng(3).uniform(-.3, .3, len(off)), off, 'o', ms=3.4, color=FOUND, mec='white', mew=.3, zorder=3)
    ax.plot([-.45, .45], [np.median(off)] * 2, color=INK, lw=1.4, zorder=4)
    ax.set(xlim=(-.6, .6), ylim=(0, 62), xticks=[], yticks=[0, 20, 40, 60])
    ax.set_ylabel('Distance (cm)', labelpad=1)

    P.title('C', 'Every position', 1.24, 2.4)
    key_row(top, 2.5, 2.37, [(words, color, 'dot') for _, words, color in PRIORS], gap=.16)
    ax = P.axes(1.72, 2.66, 4.96, 1.36)
    soft_grid(ax)
    rng, means = np.random.default_rng(1), {}
    for k, band in enumerate(SHOWN):
        g = w[w.band == band]
        for j, (name, _, color) in enumerate(PRIORS):
            v = 10 * np.log10(g[name] / g.energy)
            x = k + (j - 1) * .27
            ax.plot(x + rng.uniform(-.07, .07, len(v)), v, 'o', ms=2.6, color=color, mew=0, alpha=.55, zorder=2)
            ax.plot([x - .11, x + .11], [v.mean()] * 2, color=color, lw=2.2, solid_capstyle='butt', zorder=3)
            means[f'{band}-{name}'] = float(v.mean())
    ax.set(xlim=(-.5, 3.5), ylim=(-20, 1.5), yticks=[-20, -15, -10, -5, 0])
    ax.set_xticks(range(4), [str(b) for b in SHOWN])
    ax.set_ylabel('Error (dB)', labelpad=1)
    ax.set_xlabel('Frequency (Hz)')
    P.save(f'room-{room}')
    tell(f'room-{room}', searched_with=64, search=told, big=big, means=means, positions=int(w.position.nunique()))


if __name__ == '__main__':
    draw(*sys.argv[1:])
