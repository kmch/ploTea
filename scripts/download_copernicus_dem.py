#!/usr/bin/env python
"""
Download a lon/lat box of the Copernicus DEM GLO-90 and its water-body mask from the public bucket.

Writes ``<out_dir>/<name>_dem.tif`` (Float32 metres) and ``<name>_wbm.tif`` (UInt8: 0 land,
1 ocean, 2 lake, 3 river) on one grid, through ``plotea.maps.fetch.Copernicus``: only the
windows of the tiles the box touches are read, and the result is cached in ``PATH.cache`` as
for a map. The grid is the DEM's own (3 arc seconds, coarser in longitude above 50 degrees)
unless that is more than ``--max-px`` pixels on the long side; then the DEM is averaged and the
mask takes the most common class, down to that size, and a warning says by how much.

Licence: reproduction and distribution are allowed, with the notice "© DLR e.V. 2010-2014 and
© Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and
ESA; all rights reserved" and the sentence "The organisations in charge of the Copernicus
programme by law or by delegation do not incur any liability for any use of the Copernicus
WorldDEM-90".

Examples
--------
>>> ./download_copernicus_dem.py k2 76.42 35.81 76.61 35.95 out
>>> ./download_copernicus_dem.py nile_delta 29.8 29.85 32.6 31.65 out --max-px 3400

"""
import argparse
from pathlib import Path
from plotea.log import get_logger, timed
from plotea.maps.fetch import Copernicus
import shutil

_log = get_logger('plotea.download_copernicus_dem')


@timed
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('name', help='region name, the prefix of both files')
    ap.add_argument('bbox', type=float, nargs=4, metavar=('MINX', 'MINY', 'MAXX', 'MAXY'), help='lon/lat box')
    ap.add_argument('out_dir', type=Path, help='directory the two files are written to')
    ap.add_argument('--max-px', type=int, default=2000, help='longest side of the grid, in pixels')
    args = ap.parse_args()
    fetched = Copernicus(args.bbox, max_px=args.max_px).fetch()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for cached, suffix in ((fetched.relief_path, 'dem'), (fetched.water_path, 'wbm')):
        out = args.out_dir / f'{args.name}_{suffix}.tif'
        shutil.copyfile(cached, out)
        _log.info(f'{cached.name} -> {out}')


if __name__ == '__main__':
    main()
