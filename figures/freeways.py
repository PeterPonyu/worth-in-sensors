"""Two freeway sections: conservation of vehicles lowers the error although ramps feed the road (supplement).   python figures/freeways.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import roadtest  # noqa: E402
from look import EXACT, FREE, INK, PAGE, Page, key_row, log_ticks, soft_grid, tell  # noqa: E402

SITES = (('us-101', 'US-101', '#7a5195'), ('i-80', 'I-80', '#5b8c5a'))


def draw():
    P = Page(PAGE, 2.3)
    top, told = P.canvas(z=5), {}
    P.title('A', 'Vehicles join and leave', .02, .13)
    ax = P.axes(.5, .42, 1.6, 1.5)
    soft_grid(ax)
    for site, words, color in SITES:
        q, k, x, _ = roadtest.fields(roadtest.vehicles(site), **roadtest.SITES[site])
        full = k.sum(1) > .5 * np.median(k.sum(1))
        flow = 3600 * q[full].mean(0)
        ax.plot(x - x[0], flow, color=color, lw=1.4, marker='o', ms=3.2, mec='white', mew=.35, zorder=3)
        told[site] = dict(flow=[float(flow.min()), float(flow.max())], length=float(x[-1] - x[0]))
    ax.set(xlim=(-15, 620), ylim=(0, 8600), xticks=[0, 200, 400, 600], yticks=[0, 2000, 4000, 6000, 8000])
    ax.set_xlabel('Distance (m)')
    ax.set_ylabel('Vehicles per hour', labelpad=1)
    key_row(top, .5, .31, [(w, c, 'dot') for _, w, c in SITES], gap=.12)
    for j, (site, words, _) in enumerate(SITES):
        P.title('BC'[j], words, 2.36 + 2.2 * j, .13)
        ax = P.axes(2.78 + 2.2 * j, .42, 1.6, 1.5)
        soft_grid(ax)
        t = pd.read_csv(roadtest.OUT / f'{site}.csv')
        e = t.groupby(['window', 'n', 'prior']).error.mean().unstack()
        m = e.groupby('n').mean()
        for prior, color in (('closed', EXACT), ('free', FREE)):
            for _, g in e[prior].groupby('window'):
                ax.plot(g.index.get_level_values('n'), g, color=color, lw=.6, alpha=.4, zorder=2)
            ax.plot(m.index, m[prior], color=color, lw=1.6, marker='o', ms=3.2, mec='white', mew=.35, zorder=3)
        ax.set(xscale='log', yscale='log', xlim=(5.4, 450), ylim=(.018, 1.9))
        log_ticks(ax.xaxis, [10, 30, 100, 300])
        log_ticks(ax.yaxis, [.03, .1, .3, 1])
        ax.set_xlabel('Sensors')
        ax.set_ylabel('Error', labelpad=1)
        told[site] |= dict(windows=int(t.window.nunique()), sizes=[int(v) for v in m.index], law=m.closed.tolist(), without=m.free.tolist(), always_helps=bool((m.closed <= m.free).all()))
    key_row(top, 2.78, .31, [('vehicles conserved', EXACT, 'dot'), ('without the law', FREE, 'dot')], gap=.12)
    P.save('roads')
    tell('roads', sites=told)


if __name__ == '__main__':
    draw()
