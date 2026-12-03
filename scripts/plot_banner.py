#!/usr/bin/env python
"""
Draw the plotea banner: the logo on the left and the wordmark ``ploTea`` on the right.

The wordmark is drawn as glyph outlines rather than as text, so the banner looks the same
wherever it is shown: a README on GitHub cannot count on the reader having the font. ``plo``
takes the bowl's blue and ``Tea`` the tea's green, two colours that read on a light page and
a dark one alike, so a single transparent file serves both GitHub themes.

Writes ``<out_dir>/plotea_banner.{svg,pdf,png}``.

Usage
-----
    ./plot_banner.py OUT_DIR [--font 'URW Gothic'] [--weight demibold]
"""
import argparse

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from pathlib import Path

from plot_logo import CUP, NO_DATE, TEA, draw_bowl, draw_plate, logo_bounds  # also fixes the SVG ids

WORD        = ('plo', 'Tea')    # the wordmark's two halves, drawn in CUP and TEA
FONT        = 'URW Gothic'      # a family name, or the path of a font file
WEIGHT      = 'demibold'        # ignored when FONT is a file
GAP         = 0.35              # between the logo and the wordmark, in bowl radii
TEXT_HEIGHT = 0.60              # baseline to the top of the tallest letter, as a fraction of the logo's height
PAD         = 0.05              # around the drawing, in bowl radii
INCH_PER_R  = 1.9               # figure inches per bowl radius, the logo's own scale in plot_logo.py


def draw_banner(ax, prop):
    """
    Draw the logo and the wordmark on ``ax`` and fit the view to them.

    The wordmark is scaled so that its tallest letter spans ``TEXT_HEIGHT`` of the logo's
    height, and that band is centred on the logo, so the descender of ``p`` hangs below.

    Returns
    -------
    width, height : float
        The size of the view in bowl radii, to size a figure that holds the logo at its own scale.

    Examples
    --------
    >>> width, height = draw_banner(ax, FontProperties(family='URW Gothic', weight='demibold'))

    """
    draw_plate(ax)
    draw_bowl(ax)
    x_min, x_max, y_min, y_max = logo_bounds()

    head, tail = wordmark_paths(prop)
    first = head.get_extents()
    top = max(first.y1, tail.get_extents().y1)
    scale = TEXT_HEIGHT * (y_max - y_min) / top
    x0 = x_max + GAP - scale * first.x0
    y0 = (y_max + y_min) / 2 - scale * top / 2
    place = Affine2D().scale(scale).translate(x0, y0)
    for path, colour in [(head, CUP), (tail, TEA)]:
        ax.add_patch(PathPatch(path.transformed(place), fc=colour, ec='none'))

    word = tail.transformed(place).get_extents()
    left, right = x_min - PAD, word.x1 + PAD
    bottom, upper = min(y_min, word.y0, head.transformed(place).get_extents().y0) - PAD, y_max + PAD
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, upper)
    ax.set_aspect('equal')
    ax.axis('off')
    return right - left, upper - bottom


def font_props(font, weight):
    """
    Font properties from a family name and weight, or from a font file when ``font`` is one.

    Examples
    --------
    >>> prop = font_props('URW Gothic', 'demibold')

    """
    if Path(font).is_file():
        return FontProperties(fname=font)
    return FontProperties(family=font, weight=weight)


def wordmark_paths(prop):
    """
    The wordmark's two halves as glyph outlines at font size 1, the second where it sits in the whole word.

    The second half is placed by laying out the whole word and the second half alone, and
    lining up their right ends, so the kerning between the halves is kept.

    Examples
    --------
    >>> head, tail = wordmark_paths(FontProperties(family='URW Gothic'))

    """
    first, second = WORD
    whole = TextPath((0, 0), first + second, size=1, prop=prop)
    tail  = TextPath((0, 0), second, size=1, prop=prop)
    shift = whole.get_extents().x1 - tail.get_extents().x1
    head  = TextPath((0, 0), first, size=1, prop=prop)
    return head, tail.transformed(Affine2D().translate(shift, 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out_dir', type=Path, help='directory the banner files are written to')
    ap.add_argument('--font', default=FONT, help=f'font family name or font file (default: {FONT})')
    ap.add_argument('--weight', default=WEIGHT, help=f'font weight, for a family name (default: {WEIGHT})')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure()
    ax = fig.add_axes([0, 0, 1, 1])
    width, height = draw_banner(ax, font_props(args.font, args.weight))
    fig.set_size_inches(width * INCH_PER_R, height * INCH_PER_R)
    for ext in ['svg', 'pdf', 'png']:
        fig.savefig(args.out_dir / f'plotea_banner.{ext}', dpi=300, transparent=True, bbox_inches='tight', metadata=NO_DATE[ext])
    plt.close(fig)


if __name__ == '__main__':
    main()
