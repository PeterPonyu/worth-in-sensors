"""All 51 pairs of learning curves of the wind test (supplement).   python figures/gallery.py measured | tried"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import turning  # noqa: E402
import winds  # noqa: E402
import windtest  # noqa: E402
from look import EXACT, EXACT_TINT, FREE, PAGE, Page, key_row, tell  # noqa: E402

N = np.array(windtest.SIZES)


def draw(where='measured'):
    expected, fields = {(z['level'], z['band']): z for z in json.loads((windtest.OUT / 'expected.json').read_text())}, windtest.seen(where)
    P = Page(PAGE, 7.86)
    top, rows, w, h, left, y0 = P.canvas(z=5), 9, .88, .74, .86, .52
    heights = [int(p) for p in winds.LEVELS]
    halves = heights[:rows], heights[rows:]                                                  # in every belt the left column goes with the heights on the left, the right one with those on the right
    for x, ha in ((.36, 'right'), (left + 6 * w + .12 + .2 + .05, 'left')):
        P.text(x, y0 - .07, 'hPa', size=8, ha=ha)
        for r, p in enumerate(halves[ha == 'left']):
            P.text(x, y0 + r * (h + .04) + h / 2 + .04, str(p), size=8, ha=ha)
    for b, (band, words) in enumerate((('north', 'North'), ('tropics', 'Tropics'), ('south', 'South'))):
        x0 = left + b * (2 * w + .04 + .1)
        P.title('ABC'[b], words, x0, .13)
        for c, half in enumerate(halves):
            for r, p in enumerate(half):
                ax = P.axes(x0 + c * (w + .04), y0 + r * (h + .04), w, h)
                z, m = np.array(expected[(p, band)]['curve']), fields[(p, band)].mean(0)
                turn = turning.crossing(N, m[:, 0], m[:, 1])
                if turn > 5:
                    ax.axvspan(4, min(turn, 400), color=EXACT_TINT, lw=0, zorder=0, alpha=.7)
                for k, color in ((0, EXACT), (1, FREE)):
                    ax.plot(N, z[:, k + 1], color=color, lw=1.1, zorder=3)
                    ax.plot(N, m[:, k], 'o', ms=2.4, color=color, mec='white', mew=.25, zorder=4)
                ax.set(xscale='log', yscale='log', xlim=(4.4, 340), ylim=(2e-5, 2))
                ax.minorticks_off()
                ax.set_xticks([10, 100], ['10', '100'] if r == len(half) - 1 else [])
                ax.set_yticks([1e-4, 1e-2, 1], ['0.0001', '0.01', '1'] if not b and not c else [])
                ax.tick_params(length=2, pad=1.5)
    P.text(left + 3 * w + .16, 7.83, 'Stations', size=8, ha='center')
    key_row(top, left, .32, [('exact physics', EXACT, 'dot'), ('without', FREE, 'dot'), ('law pays', EXACT_TINT, 'tint')], gap=.16)
    P.save('wind-gallery')
    tell('wind-gallery', where=where, fields=int(np.median([len(f) for f in fields.values()])))


if __name__ == '__main__':
    draw(*sys.argv[1:])
