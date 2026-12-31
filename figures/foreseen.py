"""Computed before, measured after: every system for which a turning point, or the change of the error, was computed from other data.

(a) one balloon of each region and its wind as estimated from others; (b) change of the error at the other stations; (c) the balance of wind and pressure; (d) neural networks; (e, f) sound in two rooms.
python figures/foreseen.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1])]                                                                    # before this folder: two files are called balloons.py
import balloonjudge  # noqa: E402
import balloons  # noqa: E402
import balloontest  # noqa: E402
import second  # noqa: E402
import secondjudge as J  # noqa: E402

sys.path[:0] = [str(HERE.parent)]
import computed as C  # noqa: E402
import laws  # noqa: E402
import turning  # noqa: E402
from look import EXACT_TINT, INK, PAGE, RULE, Page, key_row, log_ticks, tell  # noqa: E402

PLACES = {'Europe': ('Europe', '#2f5d8a'), 'Asia': ('Asia', '#8d4b7e'), 'North America': ('North America', '#5b8c5a'), 'South Asia': ('South Asia', '#c4622d')}


def left_out(region, others=40):
    """One balloon and its wind as estimated from others of the region, height by height. The day has the most complete soundings of the odd months, the balloon is the one next to the middle of the region.
    -> eastward wind measured, with the exact law and without the law; stations of the region"""
    z = np.load(balloontest.balloons.READ / f'{region.replace(" ", "-")}-odd.npz')
    here = np.isfinite(z['W'][..., 0])
    d = int((here.sum(2) >= 15).sum(1).argmax())
    S = laws.sphere(z['lat'], z['lon'])
    south, north, west = balloons.REGIONS[region]
    full = np.flatnonzero(here[d].all(1))
    way = np.hypot(z['lat'][full] - (south + north) / 2, ((z['lon'][full] - west) % 360 - 30) * np.cos(np.radians(z['lat'][full])))
    one = int(full[way.argmin()])
    order = np.random.default_rng(1).permutation(np.setdiff1d(np.arange(len(z['lat'])), [one]))
    law, leak = ([laws.wind(S, S, v, part=p) for v in balloontest.LENGTHS] for p in ('closed', 'leak'))
    free, out = [x + y for x, y in zip(law, leak)], []
    for k in range(len(balloons.HEIGHTS)):
        tr = order[here[d, order, k]][:others]
        mean = z['W'][d, tr, k].mean(0)
        Y = np.zeros((2 * len(z['lat']), 1))
        Y[balloontest.pairs(tr), 0] = (z['W'][d, tr, k] - mean).ravel()
        out.append([z['W'][d, one, k, 0]] + [float(turning.predict(f, Y, balloontest.pairs(tr), np.array([2 * one]))[1][0, 0] + mean[0]) for f in (law, free)])
    return np.array(out, float), len(z['lat'])


def ascents(P, x, y, w, h):
    """The wind from the west at 16 heights: measured by one balloon (dots) and estimated with the law (line) and without it (dashed)"""
    count, off, gap = {}, {}, .1
    each = (w - .44 - 3 * gap) / 4
    level = np.log10(np.array(balloons.HEIGHTS, float))
    for i, (r, (words, color)) in enumerate(PLACES.items()):
        v, count[r] = left_out(r)
        off[r] = [float(np.sqrt(((v[:, k] - v[:, 0])**2).mean())) for k in (1, 2)]
        ax = P.axes(x + .44 + i * (each + gap), y, each, h)
        ax.axvline(0, color=RULE, lw=.6, zorder=0)
        ax.plot(v[:, 2], level, color='#8f9ca7', lw=1, ls=(0, (2.5, 1.5)), zorder=2)
        ax.plot(v[:, 1], level, color=INK, lw=1.1, zorder=3)
        ax.plot(v[:, 0], level, 'o', ms=3, color=color, mec='white', mew=.35, zorder=4)
        low, high = min(v.min(), 0), v.max()
        ax.set(xlim=(low - .12 * (high - low), high + .12 * (high - low)), ylim=(3.06, .94), yticks=[3, 2, 1])
        ax.set_yticklabels(['1,000', '100', '10'] if i == 0 else [])
        ends = ax.get_xlim()
        ax.set_xticks([t for t in (-20, -10, 0, 10, 20) if ends[0] < t < ends[1] and (t == 0 or abs(t) == (10 if ends[1] - ends[0] < 28 else 20))])
        ax.tick_params(length=2, pad=1.5)
        ax.set_title(words.replace(' ', '\n'), size=8, color=color, pad=2.5, linespacing=.95)
        if i == 0:
            ax.set_ylabel('Pressure (hPa)', labelpad=0)
    return count, off


def change(ax, t):
    """Change of the error by the law in per cent, computed and measured"""
    c, m = 100 * (np.exp(t.computed) - 1), 100 * (np.exp(t.measured) - 1)
    ends = np.array([min(c.min(), m.min()) - 3, max(c.max(), m.max()) + 3])
    ax.axhspan(ends[0], 0, color=EXACT_TINT, lw=0, zorder=0, alpha=.55)
    ax.axhline(0, color=INK, lw=.7, zorder=1)
    ax.axvline(0, color=INK, lw=.7, zorder=1)
    ax.plot(ends, ends, color=INK, lw=.7, ls=(0, (3, 2)), zorder=1)
    for r, (_, color) in PLACES.items():
        i = (t.region == r).to_numpy()
        ax.vlines(c[i], 100 * (np.exp(t.low[i]) - 1), 100 * (np.exp(t.high[i]) - 1), color=color, lw=.5, alpha=.45, zorder=2)
        ax.plot(c[i], m[i], 'o', ms=2.8, color=color, mec='white', mew=.3, zorder=3)
    marks = [v for v in range(-60, 61, 10) if ends[0] < v < ends[1]]
    ax.set(xlim=ends, ylim=ends, xticks=marks, yticks=marks)
    ax.set_xlabel('Computed change (%)')
    ax.set_ylabel('Measured (%)', labelpad=0)
    return [float(m.min()), float(m.max())]


def balance(ax, top, x, y):
    """Turning points of the balance: computed from the maps of 2022, measured in the test years"""
    plan = {(z['level'], z['band']): z for z in json.loads((J.OUT / 'expected-2022.json').read_text())}
    M = {k: np.nanmean(v, 0) for k, v in second.seen('measured').items()}
    v = np.array([(J.turn(np.array(plan[k]['errors']), J.BOTH), J.turn(m, J.BOTH)) for k, m in M.items()])
    ends = np.array([J.LEAST * .82, J.MOST * 1.22])
    ax.fill_between(ends, ends / 2, ends * 2, color='#e4e7ea', lw=0, zorder=0)
    ax.plot(ends, ends, color=INK, lw=.7, zorder=1)
    for b in ('north', 'south'):
        i = np.array([k[1] == b for k in M])
        ax.plot(*v[i].T, 'o', ms=3.4, color=C.BELTS[b][1], mec='white', mew=.35, zorder=3, clip_on=False)
    ax.set(xscale='log', yscale='log', xlim=ends, ylim=ends)
    for axis in (ax.xaxis, ax.yaxis):
        log_ticks(axis, [5, 10, 30, 100])
    ax.set_xlabel('Computed (stations)')
    ax.set_ylabel('Measured', labelpad=1)
    near = float((np.abs(np.log2(v[:, 0] / v[:, 1])) <= 1).mean())
    key_row(top, x, y, [C.BELTS[b] + ('dot',) for b in ('north', 'south')] + [(f'{100 * near:.0f}% inside', C.GREY, 'tint')], gap=.09)
    return dict(cases=len(v), within_two=near, within_half=float((np.abs(np.log(v[:, 0] / v[:, 1])) <= np.log(1.5)).mean()))


def draw(name='even', wind_from='measured', nets_from='2018-2019'):
    t, turns, told = balloonjudge.verdict(name)
    P = Page(PAGE, 5.06)
    top = P.canvas(z=5)
    P.title('A', 'Four balloons', .02, .13)
    key_row(top, .46, .31, [('measured', INK, 'dot'), ('with the law', INK, '-'), ('without', '#8f9ca7', (0, (2.5, 1.5)))], gap=.14)
    count, off = ascents(P, .02, .68, 2.82, 1.24)
    top.text(1.65, 2.23, 'Wind from the west (m/s)', size=8, ha='center')
    P.title('B', 'All balloons', 3.02, .13)
    key_row(top, 3.42, .31, [('law pays', EXACT_TINT, 'tint')])
    ends = change(P.axes(3.42, .46, 1.46, 1.46), t)
    P.title('C', 'Wind and pressure', 5.0, .13)
    b = balance(P.axes(5.28, .46, 1.4, 1.46), top, 5.02, .31)
    systems = [C.networks(nets_from), C.room('furnished', 'Furnished room'), C.room('empty', 'Empty room')]
    all_, y = C.agreement(C.wind(wind_from)), 2.5
    for k, s in enumerate(systems):
        all_ |= C.panel(P, k + 3, .02 + k * PAGE / 3, 1.62, s, y)
    for name_, words in (('furnished', 'Furnished room'), ('empty', 'Empty room')):                                   # the pilot of 24 microphones, for the text
        all_ |= C.agreement(C.room(name_, f'{words}, pilot', 'guess'))
    P.save('foreseen')
    tell('balloons', name=name, stations=count, ascents=off, ends=ends, **told)
    tell('computed', sources=[wind_from, nets_from], systems=all_)
    tell('foreseen', balance=b)


if __name__ == '__main__':
    draw()
