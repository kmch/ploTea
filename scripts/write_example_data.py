#!/usr/bin/env python
"""
Write the example regions' files for ``plotea.example_datasets``: relief, water mask and lakes.

The relief and water mask are fetched from the Copernicus DEM GLO-90 (through the cache) and
the lakes cut from HydroLAKES, for the view plus the margin ``BaseMap`` fetches. See
``Example.write_files``.

Examples
--------
>>> ./write_example_data.py HydroLAKES_polys_v10.gdb
>>> ./write_example_data.py HydroLAKES_polys_v10.gdb --names k2 uluru --out-dir out

"""
import argparse
from pathlib import Path
from plotea.example_datasets import PATH_DATA, Example
from plotea.log import get_logger, timed

_log = get_logger('plotea.write_example_data')


@timed
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('hydrolakes', type=Path, help='HydroLAKES_polys_v10.gdb')
    ap.add_argument('--names', nargs='+', default=list(Example.NAMES), choices=Example.NAMES, help='the regions to write; all by default')
    ap.add_argument('--out-dir', type=Path, default=PATH_DATA, help='where to write; the package data folder by default')
    args = ap.parse_args()
    for name in args.names:
        Example(name).write_files(args.hydrolakes, args.out_dir)


if __name__ == '__main__':
    main()
