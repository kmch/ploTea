#!/usr/bin/env python
"""
The README's Quick start map: Mount Fuji in one line, with relief, rivers and a scale bar.

The relief and the rivers are downloaded for the box on first use and cached
(``~/.cache/plotea``); later runs read them from there.

Usage
-----
    python examples/plot_quick_start.py [--out-dir DIR] [--stem NAME]

Examples
--------
    python examples/plot_quick_start.py                                  # -> ./mount_fuji.{png,pdf}
    pixi run example                                                     # this and the land cover, into docs/_static

"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import plotea

RC = {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'pdf.fonttype': 42, 'svg.fonttype': 'none'}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out-dir', type=Path, default=Path('.'), help='folder the figure is written to')
    ap.add_argument('--stem', default='mount_fuji', help='file name without extension')
    args = ap.parse_args()
    plt.rcParams.update(RC)

    fig, ax = plotea.BaseMap('mount_fuji', relief=True).plot()                  # the Quick start line

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(args.out_dir / f'{args.stem}.{ext}', dpi=300, bbox_inches='tight', pad_inches=0.05)
    print(f'{args.stem}.{{png,pdf}} -> {args.out_dir}')


if __name__ == '__main__':
    main()
