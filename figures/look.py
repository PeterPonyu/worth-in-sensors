"""The look of the figures: colours, type, sizes and a few drawing helpers.

blue: the exact law   amber: the same prior without the law   jade: the law opened, or physics plus one found source   plum: the alarm
light blue behind the dots: here the law pays, its model needs fewer sensors for the same error
All colours were checked together for colour-blind readers. Pages are built in inches, at the width they are printed (6.75).
"""
import json
import logging
import os
import subprocess
from pathlib import Path

import matplotlib as mpl
from fontTools.ttLib import TTFont

mpl.use('Agg')
import matplotlib.pyplot as plt                                            # noqa: E402
from matplotlib import font_manager                                        # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle  # noqa: E402,F401
from matplotlib.path import Path as Outline                                # noqa: E402,F401
from matplotlib.textpath import TextPath                                   # noqa: E402

EXACT, FREE, FOUND, ALARM = '#2072af', '#e99e21', '#4aaa87', '#7e3567'
EXACT_TINT = '#cfe1ef'                                                    # behind the dots where the law pays
INK, SOFT, GREY, RULE, PALE = '#15171a', '#50565e', '#9aa1a9', '#cfd4d9', '#eff1f3'
COLUMN, PAGE = 3.25, 6.75
OUT = Path(__file__).resolve().parent / 'drawn'
FACE, FACES = 'Arial', Path(os.environ.get('FONTS', Path(__file__).resolve().parent / 'fonts'))              # a folder with the Arial files; figures are set in Arial and nothing else


def _whole(file):
    """The font file, or a repaired copy: the two italic files here have a broken glyph index and broken screen hints, and no PDF can embed them so."""
    log = logging.getLogger('fontTools')
    log.setLevel(logging.ERROR)
    font = TTFont(file)
    ends = font['loca'].locations
    if ends[-1] >= ends[-2]:
        return file
    copy = OUT / 'build' / 'fonts' / file.name
    if not copy.exists():
        copy.parent.mkdir(parents=True, exist_ok=True)
        ends[-1] = ends[-2] if len(font.getTableData('glyf')) < ends[-2] else len(font.getTableData('glyf'))
        font['loca'].set(ends)
        del font['VDMX']
        part = copy.with_suffix(f'.{os.getpid()}')
        font.save(part)
        os.replace(part, copy)
    return copy


font_manager.fontManager.ttflist = [f for f in font_manager.fontManager.ttflist if f.name != FACE]             # the installed copies have the same fault
for f in sorted(FACES.glob('Arial*.ttf')):
    font_manager.fontManager.addfont(str(_whole(f)))
plt.rcParams.update({
    'font.family': FACE, 'font.sans-serif': [FACE], 'font.size': 8, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.edgecolor': SOFT,
    'mathtext.fontset': 'custom', 'mathtext.rm': FACE, 'mathtext.it': f'{FACE}:italic', 'mathtext.bf': f'{FACE}:bold', 'mathtext.bfit': f'{FACE}:italic:bold',
    'mathtext.sf': FACE, 'mathtext.tt': FACE, 'mathtext.cal': f'{FACE}:italic', 'mathtext.fallback': None,          # a missing sign must be seen, not replaced
    'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'legend.frameon': False, 'legend.handlelength': 1.4,
    'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.minor.width': .4, 'ytick.minor.width': .4,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.4, 'lines.solid_capstyle': 'round', 'patch.linewidth': 0,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.facecolor': 'white', 'figure.facecolor': 'white', 'axes.unicode_minus': True})


class Page:
    """A figure measured in inches from its top left corner."""

    def __init__(self, width, height):
        self.w, self.h, self.fig = width, height, plt.figure(figsize=(width, height))

    def axes(self, x, y, w, h, **k):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], **k)

    def canvas(self, x=0, y=0, w=None, h=None, z=0):
        """An empty drawing area whose units are inches, y pointing down."""
        w, h = w or self.w, h or self.h
        a = self.axes(x, y, w, h, zorder=z)
        a.set(xlim=(0, w), ylim=(h, 0))
        a.axis('off')
        a.patch.set_alpha(0)
        return a

    def title(self, letter, words, x, y):
        """(a) and one to three words, regular type."""
        self.fig.text(x / self.w, 1 - y / self.h, ' '.join(w for w in (f'({letter.lower()})' if letter else '', words) if w), size=9, va='baseline')

    def text(self, x, y, s, **k):
        return self.fig.text(x / self.w, 1 - y / self.h, s, **({'va': 'baseline'} | k))

    def problems(self):
        """Words that overlap other words, leave the page or are smaller than 8 pt, the floor of all figures."""
        self.fig.canvas.draw()
        r, page, found = self.fig.canvas.get_renderer(), self.fig.bbox, []
        t = [(a, a.get_window_extent(r)) for a in self.fig.findobj(mpl.text.Text) if a.get_text().strip() and a.get_visible() and a.get_alpha() != 0]
        t = [(a, b) for a, b in t if b.width > 0 and not _hidden(a)]
        slanted = {a for a, _ in t if a.get_rotation() % 90}                 # their boxes overlap where their letters do not
        for k, (a, b) in enumerate(t):
            if b.x0 < page.x0 - 1 or b.x1 > page.x1 + 1 or b.y0 < page.y0 - 1 or b.y1 > page.y1 + 1:
                found.append(f'leaves the page: {a.get_text()!r}')
            if a.get_fontsize() < 8:
                found.append(f'{a.get_fontsize():.1f} pt: {a.get_text()!r}')
            for c, d in t[k + 1:]:
                if a in slanted or c in slanted:
                    continue
                w, h = min(b.x1, d.x1) - max(b.x0, d.x0), min(b.y1, d.y1) - max(b.y0, d.y0)
                if w > 1 and h > .22 * min(b.height, d.height):
                    found.append(f'overlap: {a.get_text()!r} and {c.get_text()!r}')
        return found

    def save(self, name):
        for p in self.problems():
            print(f'  {name}: {p}')
        OUT.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(OUT / f'{name}.pdf', dpi=600, metadata={'CreationDate': None, 'Producer': None, 'Creator': None})
        self.fig.savefig(OUT / f'{name}.png', dpi=220)
        plt.close(self.fig)
        if other := [f for f in fonts(OUT / f'{name}.pdf') if not f.startswith(FACE)]:
            raise SystemExit(f'{name}: set in {", ".join(other)} as well as {FACE}')


def fonts(pdf):
    """Names of the fonts embedded in a PDF file."""
    lines = subprocess.run(['pdffonts', str(pdf)], capture_output=True, text=True, check=True).stdout.splitlines()[2:]
    return sorted({line.split()[0].split('+')[-1] for line in lines})


def _hidden(text):
    """Tick labels outside the axis limits exist but are not drawn."""
    ax = text.axes
    if ax is None or text not in ax.get_xticklabels(which='both') + ax.get_yticklabels(which='both'):
        return False
    (x, y), (a, b), (c, d) = text.get_position(), sorted(ax.get_xlim()), sorted(ax.get_ylim())
    return not (a <= x <= b if text in ax.get_xticklabels(which='both') else c <= y <= d)


NUMBERS = OUT / 'numbers'


def tell(figure, **values):
    """Numbers a caption quotes, one file per figure. They come from the results, never from typing."""
    NUMBERS.mkdir(parents=True, exist_ok=True)
    (NUMBERS / f'{figure}.json').write_text(json.dumps(values, indent=1, sort_keys=True, default=float) + '\n')


def log_ticks(axis, values):
    axis.set_major_locator(mpl.ticker.FixedLocator(values))
    axis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v:,.0f}' if v >= 1 else f'{v:g}'))
    axis.set_minor_locator(mpl.ticker.NullLocator())


def width(words, size=8, weight='normal'):
    """Printed width of a line of text in inches."""
    return TextPath((0, 0), words, size=size, prop=font_manager.FontProperties(family=FACE, weight=weight)).get_extents().width / 72


def key_row(canvas, x, y, items, size=8, gap=.16):
    """Legend above the data: (words, colour, mark) from left to right on a canvas in inches. Marks: dot, bar, tint, the settings of a marker, or a line style. -> x where it ends."""
    for words, color, mark in items:
        if mark == 'dot':
            canvas.plot([x + .035], [y], 'o', ms=4.6, color=color, clip_on=False)
            x += .1
        elif mark == 'tint':                                                # the pale field of a plot
            canvas.add_patch(Rectangle((x, y - .045), .13, .09, fc=color, ec='none', alpha=.7, clip_on=False))
            x += .17
        elif isinstance(mark, dict):                                        # any marker
            canvas.plot([x + .04], [y], ls='', clip_on=False, **mark)
            x += .115
        elif mark == 'bar':
            canvas.add_patch(FancyBboxPatch((x + .01, y - .035), .08, .07, boxstyle='round,pad=.01', fc=color, clip_on=False))
            x += .135
        else:
            canvas.plot([x, x + .19], [y, y], color=color, lw=1.4, ls=mark, clip_on=False, solid_capstyle='butt', dash_capstyle='butt')
            x += .23
        canvas.text(x, y + .004, words, size=size, va='center')
        x += width(words, size) + gap
    return x - gap


def soft_grid(ax, which='y'):
    ax.grid(True, axis=which, color='#e6e9ec', lw=.5, zorder=0)
    ax.set_axisbelow(True)
