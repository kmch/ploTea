#!/usr/bin/env python
"""
Draw the example basemaps: each region of ``plotea.example_datasets`` in one line.

Writes ``basemap_<region>.{svg,pdf,png}`` to the folder given. The rivers come from
HydroRIVERS, downloaded on first use; ``--offline`` leaves them out.

Examples
--------
>>> ./plot_example_basemaps.py ~/projects/misc/plotea/plots/example_basemaps_2026-12-22
>>> ./plot_example_basemaps.py out --names k2 uluru --offline

"""
import argparse
import matplotlib.pyplot as plt
from pathlib import Path
from plotea.example_datasets import Example
from plotea.log import get_logger, timed
import time

_log = get_logger('plotea.plot_example_basemaps')

RC = {'font.family': 'Arial', 'pdf.fonttype': 42, 'svg.fonttype': 'none'}


def save(fig, out_dir, name):
    """
    Write one figure as SVG, PDF and PNG.

    Examples
    --------
    >>> save(fig, Path('plots'), 'basemap_k2')

    """
    for ext in ('svg', 'pdf', 'png'):
        fig.savefig(out_dir / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    _log.info(f'{name}.{{svg,pdf,png}} -> {out_dir}')


@timed
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('out_dir', type=Path, help='directory the figures are written to')
    ap.add_argument('--names', nargs='+', default=list(Example.NAMES), choices=Example.NAMES, help='the regions to draw; all by default')
    ap.add_argument('--offline', action='store_true', help='leave the rivers out, so nothing is downloaded')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(RC)
    for name in args.names:
        start   = time.perf_counter()
        fig, ax = Example(name).basemap(**({'streams': False} if args.offline else {})).plot()
        fig.canvas.draw()
        _log.info(f'{name}: drawn in {time.perf_counter() - start:.1f} s')
        save(fig, args.out_dir, f'basemap_{name}')


if __name__ == '__main__':
    main()
