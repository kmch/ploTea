#!/usr/bin/env python
"""
Land cover of the Nile delta from ESA WorldCover, on a plotea basemap: the README's example figure.

The land cover is fetched for the box on first use (10 m tiles read over HTTP, downsampled to
``--max-px`` across by the most common class) and cached; the basemap is centred on the box in a
Lambert azimuthal equal-area projection, with the sea showing through where WorldCover has no
data. The legend lists the classes the box holds, largest first.

Usage
-----
    python examples/plot_nile_delta_land_cover.py [--out-dir DIR] [--stem NAME] [--max-px N]

Examples
--------
    python examples/plot_nile_delta_land_cover.py                       # -> ./nile_delta_land_cover.{png,pdf}
    pixi run example                                                    # the same, in the pixi environment

"""
import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from plotea import BASEMAP_STYLE_UNDER_RASTER, BaseMap, Raster, ScaleBar

ROI       = 'nile_delta'                   # plotea.ROIS: Cairo to the sea, the Suez Canal on the east edge
MIN_SHARE = 0.002                          # classes covering less of the box than this stay out of the legend
WATER     = '#4f8fc6'                      # one blue for WorldCover's water and the sea beyond its tiles
# WorldCover's own class names, longer than the scheme's colour-bar labels.
NAMES     = {10: 'Tree cover', 20: 'Shrubland', 30: 'Grassland', 40: 'Cropland', 50: 'Built-up',
             60: 'Bare or sparse vegetation', 70: 'Snow and ice', 80: 'Permanent water', 90: 'Herbaceous wetland',
             95: 'Mangroves', 100: 'Moss and lichen'}
RC        = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
             'pdf.fonttype': 42, 'svg.fonttype': 'none'}


def legend_handles(raster, bbox, max_px) -> list:
    """
    One patch per land-cover class in the box, largest first, in the class's own colour.

    Examples
    --------
    >>> legend_handles(Raster.from_worldcover('nile_delta'), 'nile_delta', 2000)

    """
    scheme = raster.cmap
    data   = raster.read_window(bbox, max_px).plotea.to_masked()
    values, counts = np.unique(data.compressed(), return_counts=True)
    shares = dict(zip(values.tolist(), counts / counts.sum()))
    present = sorted((v for v in scheme.values if shares.get(v, 0) >= MIN_SHARE), key=lambda v: -shares[v])
    return [Patch(facecolor=scheme.cmap(scheme.norm(v)), edgecolor='none', label=scheme.labels[scheme.values.index(v)]) for v in present]


def scheme_for(raster):
    """
    The raster's WorldCover scheme with WorldCover's class names and the water in ``WATER``, the sea's colour.

    WorldCover's tiles carry the coastal sea as water, and the sea beyond them is the map's
    background; one blue for both leaves no seam where the tiles end.

    Examples
    --------
    >>> scheme_for(Raster.from_worldcover('nile_delta'))

    """
    scheme  = raster.cmap
    colours = list(scheme.cmap.colors)
    colours[scheme.values.index(80)] = WATER
    return replace(scheme, cmap=ListedColormap(colours), labels=[NAMES[v] for v in scheme.values])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out-dir', type=Path, default=Path('.'), help='folder the figure is written to')
    ap.add_argument('--stem', default='nile_delta_land_cover', help='file name without extension')
    ap.add_argument('--max-px', type=int, default=3000, help='pixels across the land cover is downsampled to')
    args = ap.parse_args()
    plt.rcParams.update(RC)

    cover       = Raster.from_worldcover(ROI, max_px=args.max_px)
    cover.cmap  = scheme_for(cover)
    style       = replace(BASEMAP_STYLE_UNDER_RASTER, ocean=WATER, graticule='white', graticule_width=0.5)
    fig, ax     = BaseMap(**{**cover.basemap_options(ROI), 'style': style}).plot()
    cover.plot(ax=ax, max_px=args.max_px)                     # reads what the map shows
    ScaleBar(length_km=50, location='lower right').plot(ax)
    ax.legend(handles=legend_handles(cover, ROI, args.max_px), title='Land cover', loc='upper left',
              bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8, title_fontsize=9, handlelength=1.2,
              handleheight=1.2, alignment='left')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(args.out_dir / f'{args.stem}.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.05)
    print(f'{args.stem}.{{png,pdf}} -> {args.out_dir}')


if __name__ == '__main__':
    main()
