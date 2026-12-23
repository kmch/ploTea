"""
Rasters fetched for any box on first use and cached: relief and water (Copernicus), land cover (WorldCover).

What lets ``BaseMap(bbox, relief=True).plot()`` draw any region of the world in one line. The
first call for a box downloads; a later call for the same box reads the cache (``PATH.cache``,
or ``$PLOTEA_CACHE_DIR``). The rivers drawn with the relief come from HydroRIVERS, which
``HydroRivers.fetch`` downloads with ``download`` below.

Sources
-------
Relief and water: the Copernicus DEM GLO-90, read from its public cloud-optimised GeoTIFFs on
AWS (no account), 3 arc seconds, with its water-body mask (ocean, lake, river). Water pixels
are written as nodata, so the sea, the lakes and the wide rivers show the map's water colour
at exactly the relief's resolution -- no coastline from another dataset to disagree with it.
Its licence allows reproduction and distribution with the notice "© DLR e.V. 2010-2014 and ©
Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and
ESA; all rights reserved".

Land cover: ESA WorldCover 10 m 2021 v200, read from its public cloud-optimised GeoTIFFs on
AWS, CC BY 4.0: "© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data
(2021) processed by ESA WorldCover consortium".

Grids
-----
Both are read onto a ``Grid``: the box at the source's native pixel size, or coarser when that
would be more than ``max_px`` across. Coarsening averages pixels away, so it is logged as a
warning, with how to avoid it.

"""
from dataclasses import dataclass
import math
import numpy as np
import os
from pathlib import Path
from plotea.config import PATH
from plotea.log import get_logger
from plotea.maps.raster_io import RasterFile
from plotea.maps.rois import Bbox
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.merge import merge
from rasterio.transform import Affine, from_origin
import time
import urllib.request

__all__ = ['Copernicus', 'Grid', 'WorldCover', 'download']

_log = get_logger(__name__)

GDAL_HTTP  = dict(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif', GDAL_HTTP_MAX_RETRY='3', GDAL_HTTP_RETRY_DELAY='1')
USER_AGENT = 'plotea'                  # data.hydrosheds.org refuses Python's default one


def download(url: str, out_file) -> Path:
    """
    Download ``url`` to ``out_file`` through a temporary file, unless it is already there.

    Examples
    --------
    >>> download('https://ndownloader.figshare.com/files/31910714', PATH.cache / 'hydrowaste' / 'HydroWASTE_v10.zip')

    """
    out_file = Path(out_file)
    if out_file.exists():
        return out_file
    out_file.parent.mkdir(parents=True, exist_ok=True)
    part    = out_file.with_name(f'{out_file.name}.{os.getpid()}.part')
    start   = time.perf_counter()
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    _log.info(f'downloading {url} (once; kept in {out_file.parent})')
    with urllib.request.urlopen(request, timeout=60) as response, open(part, 'wb') as dst:
        while chunk := response.read(1 << 20):
            dst.write(chunk)
    part.replace(out_file)
    _log.info(f'{out_file.stat().st_size / 1e6:.0f} MB in {time.perf_counter() - start:.0f} s -> {out_file}')
    return out_file


class Copernicus:
    """
    The Copernicus DEM GLO-90 and its water-body mask for one box, fetched on first use and cached.

    Only the windows of the 1-degree tiles the box touches are read, over HTTP. A box more than
    ``max_px`` pixels across at 3 arc seconds is read coarser -- the elevation averaged, the
    water mask by its most common class -- since a figure is no sharper than that; a warning
    says so.

    Parameters
    ----------
    bbox : str or sequence or Bbox
        Anything ``Bbox.from_any`` accepts: 'k2', ``[76.42, 35.81, 76.61, 35.95]``.
    max_px : int
        The longest side of the grid, in pixels.

    Examples
    --------
    >>> Copernicus('k2').fetch().relief_path

    """

    BUCKET      = 'https://copernicus-dem-90m.s3.amazonaws.com'
    LAKE        = 2                    # the water-body mask: 0 land, 1 ocean, 2 lake, 3 river
    LON_SPACING = ((50, 1.0), (60, 1.5), (70, 2.0), (80, 3.0), (85, 5.0), (90, 10.0))   # below |lat|: pixel width in 3" steps
    MAX_TILES   = 400                  # 20 x 20 degrees, the largest view BaseMap calls regional
    NODATA      = -9999.0
    OCEAN       = 1
    # How a box too big for max_px is coarsened: elevation is continuous, so neighbours are
    # averaged; the water mask is classes, so each coarse pixel takes the commonest one.
    RESAMPLING  = {'elevation': Resampling.average, 'water mask': Resampling.mode}

    def __init__(self, bbox, max_px: int = 2000) -> None:
        self.bounds = Bbox.from_any(bbox).bounds
        if self.bounds is None:
            raise ValueError('relief is fetched for a box, not the whole world')
        self.max_px = max_px

    def __repr__(self):
        return f'Copernicus(bounds={self.bounds}, max_px={self.max_px})'

    @property
    def native(self) -> tuple:
        """
        The finest Copernicus pixel the box touches, ``(lon, lat)`` in degrees.

        Three arc seconds, but wider in longitude past 50 degrees of latitude, where the
        tiles keep their pixels near square on the ground.

        Examples
        --------
        >>> Copernicus('k2').native == (1 / 1200, 1 / 1200)
        True

        """
        minx, miny, maxx, maxy = self.bounds
        nearest = 0.0 if miny <= 0 <= maxy else min(abs(miny), abs(maxy))
        times   = next(times for edge, times in self.LON_SPACING if nearest < edge)
        return (times / 1200, 1 / 1200)

    @property
    def relief_path(self) -> Path:
        """
        The cached relief: Float32 metres, nodata -9999 on the sea, lakes and wide rivers.

        Examples
        --------
        >>> Copernicus('k2').relief_path.name
        'copernicus_86.4500_27.7000_87.2500_28.3000_2000px.tif'

        """
        minx, miny, maxx, maxy = self.bounds
        return PATH.cache / 'relief' / f'copernicus_{minx:.4f}_{miny:.4f}_{maxx:.4f}_{maxy:.4f}_{self.max_px}px.tif'

    @property
    def tiles(self) -> list:
        """
        The south-west corners (lat, lon) of the 1-degree tiles the box touches.

        Examples
        --------
        >>> Copernicus((86.45, 27.7, 87.25, 28.3)).tiles
        [(27, 86), (27, 87), (28, 86), (28, 87)]

        """
        minx, miny, maxx, maxy = self.bounds
        return [(lat, lon) for lat in range(math.floor(miny), math.ceil(maxy)) for lon in range(math.floor(minx), math.ceil(maxx))]

    @property
    def water_path(self) -> Path:
        """
        The cached water-body classes on the relief's grid: 0 land, 1 ocean, 2 lake, 3 river.

        Examples
        --------
        >>> Copernicus('k2').water_path.name
        'copernicus_86.4500_27.7000_87.2500_28.3000_2000px_water.tif'

        """
        return self.relief_path.with_name(f'{self.relief_path.stem}_water.tif')

    def fetch(self, refresh: bool = False) -> 'Copernicus':
        """
        Download the box's relief and water mask into the cache, unless they are there already.

        Parameters
        ----------
        refresh : bool
            Download again even if the box is cached.

        Returns
        -------
        Copernicus
            Itself, so ``Copernicus(bbox).fetch().relief_path`` reads in one line.

        Examples
        --------
        >>> Copernicus('mount_fuji').fetch()

        """
        grid = Grid.for_box(self.bounds, self.native, self.max_px)
        if self.relief_path.exists() and self.water_path.exists() and not refresh:
            grid.warn_if_coarse('Copernicus GLO-90 (cached)', self.RESAMPLING)
            return self
        if len(self.tiles) > self.MAX_TILES:
            raise ValueError(f'{self.bounds} touches {len(self.tiles)} one-degree tiles; relief is fetched for boxes up to {self.MAX_TILES} (20 x 20 degrees)')
        start = time.perf_counter()
        with rasterio.Env(**GDAL_HTTP):
            dems, masks = self._open()
            _log.info(f'{len(dems)} of {len(self.tiles)} Copernicus tile(s) exist; the rest is open sea')
            if not dems:
                raise ValueError(f'{self.bounds} is open sea: there is no Copernicus tile in it')
            grid.warn_if_coarse('Copernicus GLO-90', self.RESAMPLING)
            values, transform = grid.merge(dems, nodata=self.NODATA, resampling=self.RESAMPLING['elevation'])
            water, _          = grid.merge(masks, nodata=self.OCEAN, resampling=self.RESAMPLING['water mask'])
            crs = dems[0].crs
            for src in dems + masks:
                src.close()
        values = values.astype('float32')
        water  = water.astype('uint8')
        values[water > 0] = self.NODATA
        RasterFile.write(self.water_path, water, transform, crs)
        RasterFile.write(self.relief_path, values, transform, crs, nodata=self.NODATA)
        _log.info(f'{values.shape[1]} x {values.shape[0]} px at {grid.res[0] * 3600:.1f}", {np.mean(water > 0):.0%} water, '
                  f'in {time.perf_counter() - start:.0f} s -> {self.relief_path}')
        return self

    def _open(self) -> tuple:
        """
        Open the DEM and water mask of each tile over HTTP, skipping the tiles that do not exist (open sea).

        Examples
        --------
        >>> dems, masks = Copernicus('k2')._open()

        """
        dems, masks = [], []
        for lat, lon in self.tiles:
            dem_url, mask_url = self.tile_urls(lat, lon)
            try:
                dem = rasterio.open(dem_url)
            except RasterioIOError:
                continue
            dems.append(dem)
            masks.append(rasterio.open(mask_url))
        return dems, masks

    @staticmethod
    def tile_urls(lat: int, lon: int) -> tuple:
        """
        The GDAL paths of the DEM and water-body mask of the tile whose south-west corner is (lat, lon).

        Examples
        --------
        >>> Copernicus.tile_urls(-3, 37)[0].rsplit('/', 1)[1]
        'Copernicus_DSM_COG_30_S03_00_E037_00_DEM.tif'

        """
        ns   = 'N' if lat >= 0 else 'S'
        ew   = 'E' if lon >= 0 else 'W'
        stem = f'Copernicus_DSM_COG_30_{ns}{abs(lat):02d}_00_{ew}{abs(lon):03d}_00'
        base = f'/vsicurl/{Copernicus.BUCKET}/{stem}_DEM'
        return (f'{base}/{stem}_DEM.tif', f'{base}/AUXFILES/{stem}_WBM.tif')


@dataclass(frozen=True)
class Grid:
    """
    The lon/lat grid a fetch writes: a box at a source's native pixel size, or coarser when that would be more than ``max_px`` across.

    What every fetcher shares: the grid from the box, and the merge of the tiles onto it.

    Parameters
    ----------
    bounds : tuple of float
        ``(minx, miny, maxx, maxy)`` in degrees.
    native : tuple of float
        The source's pixel size ``(dx, dy)`` in degrees.
    max_px : int
        The longest side of the grid, in pixels.

    Examples
    --------
    >>> grid = Grid.for_box((86.45, 27.7, 87.25, 28.3), (1 / 1200, 1 / 1200), 2000)
    >>> grid.shape, grid.factor
    ((720, 960), 1.0)

    """

    bounds : tuple
    native : tuple
    max_px : int

    def __repr__(self):
        return f'Grid(shape={self.shape}, factor={self.factor:.2f})'

    @property
    def factor(self) -> float:
        """
        How many native pixels one grid pixel spans along each side: 1 at native resolution.

        Examples
        --------
        >>> Grid.for_box((88.0, 21.5, 91.5, 24.5), (1 / 1200, 1 / 1200), 2000).factor
        2.1

        """
        minx, miny, maxx, maxy = self.bounds
        return max(1.0, max((maxx - minx) / self.native[0], (maxy - miny) / self.native[1]) / self.max_px)

    @property
    def native_shape(self) -> tuple:
        """
        ``(rows, cols)`` the box would have at the native pixel size.

        Examples
        --------
        >>> Grid.for_box((88.0, 21.5, 91.5, 24.5), (1 / 1200, 1 / 1200), 2000).native_shape
        (3600, 4200)

        """
        minx, miny, maxx, maxy = self.bounds
        return (round((maxy - miny) / self.native[1]), round((maxx - minx) / self.native[0]))

    @property
    def res(self) -> tuple:
        """
        The grid's pixel size ``(dx, dy)`` in degrees.

        Examples
        --------
        >>> Grid.for_box((86.45, 27.7, 87.25, 28.3), (1 / 1200, 1 / 1200), 2000).res

        """
        return (self.native[0] * self.factor, self.native[1] * self.factor)

    @property
    def shape(self) -> tuple:
        """
        ``(rows, cols)`` of the grid.

        Examples
        --------
        >>> Grid.for_box((88.0, 21.5, 91.5, 24.5), (1 / 1200, 1 / 1200), 2000).shape
        (1714, 2000)

        """
        minx, miny, maxx, maxy = self.bounds
        return (max(1, round((maxy - miny) / self.res[1])), max(1, round((maxx - minx) / self.res[0])))

    @property
    def transform(self) -> Affine:
        """
        The grid's affine transform, north up.

        Examples
        --------
        >>> Grid.for_box((86.45, 27.7, 87.25, 28.3), (1 / 1200, 1 / 1200), 2000).transform

        """
        minx, miny, maxx, maxy = self.bounds
        rows, cols = self.shape
        return from_origin(minx, maxy, (maxx - minx) / cols, (maxy - miny) / rows)

    @classmethod
    def for_box(cls, bounds, native, max_px: int = 2000) -> 'Grid':
        """
        The grid for a box at a native pixel size, at most ``max_px`` across.

        Examples
        --------
        >>> Grid.for_box(Bbox.from_any('mount_fuji').bounds, (1 / 1200, 1 / 1200), 2000)

        """
        return cls(tuple(float(b) for b in bounds), (abs(float(native[0])), abs(float(native[1]))), int(max_px))

    def merge(self, sources, nodata, resampling) -> tuple:
        """
        Merge open tiles onto the grid: one band and its transform.

        ``resampling`` applies only when the grid is coarser than native; at native
        resolution the pixels are copied (nearest). Two pixels of margin are read and cropped
        after, because ``rasterio.merge`` leaves the last row or column of an exact box empty
        when the box edge falls inside a tile.

        Parameters
        ----------
        sources : list of rasterio datasets
        nodata : float
            Written where no tile covers the grid.
        resampling : rasterio.enums.Resampling
            For a coarser grid: ``average`` for a continuous quantity, ``mode`` for classes.

        Examples
        --------
        >>> values, transform = grid.merge(dems, nodata=-9999.0, resampling=Resampling.average)

        """
        minx, miny, maxx, maxy = self.bounds
        dx, dy = self.res
        padded = (minx - 2 * dx, miny - 2 * dy, maxx + 2 * dx, maxy + 2 * dy)
        method = resampling if self.factor > 1.0001 else Resampling.nearest
        values, transform = merge(sources, bounds=padded, res=self.res, nodata=nodata, resampling=method)
        return values[0, 2:-2, 2:-2], transform @ Affine.translation(2, 2)

    def warn_if_coarse(self, source: str, resampling, alternative: str = None) -> None:
        """
        Log a warning when the grid is coarser than the source: pixels are averaged away.

        Parameters
        ----------
        source : str
            What was resampled, to start the message with.
        resampling : rasterio.enums.Resampling or dict
            How it was resampled; a dict maps each part (``'elevation'``, ``'water mask'``) to
            its own method.
        alternative : str, optional
            How to get every pixel instead; ``Pass max_px=N`` by default.

        Examples
        --------
        >>> grid.warn_if_coarse('Copernicus GLO-90', Copernicus.RESAMPLING)
        >>> grid.warn_if_coarse('ESA WorldCover', Resampling.mode)

        """
        if self.factor <= 1.0001:
            return
        rows, cols = self.shape
        native_rows, native_cols = self.native_shape
        alternative = alternative or f'Pass max_px={max(native_rows, native_cols)} for the native grid'
        if isinstance(resampling, dict):
            (what, first), *rest = resampling.items()
            method = ' and '.join([f"'{first.name}' resampling for the {what}"] + [f"'{m.name}' for the {w}" for w, m in rest])
        else:
            method = f"'{resampling.name}' resampling"
        _log.warning(f'{source}: the box is {native_cols} x {native_rows} px at the native resolution, more than max_px={self.max_px}; '
                     f'resampled to {cols} x {rows} px ({RasterFile.share(rows * cols / (native_rows * native_cols))} of the pixels, each {self.factor:.1f} native pixels across) '
                     f'by {method}. {alternative}')


class WorldCover:
    """
    ESA WorldCover 10 m land cover for one box, fetched on first use and cached.

    The classes are read from the 3-degree tiles, each output pixel taking the most common
    class when the box is more than ``max_px`` across at 10 m (a warning says so). Pixels
    outside every tile (open sea) are 0, WorldCover's nodata.

    Parameters
    ----------
    bbox : str or sequence or Bbox
        Anything ``Bbox.from_any`` accepts.
    max_px : int
        The longest side of the grid, in pixels.

    Examples
    --------
    >>> WorldCover('nile_delta').fetch().path

    """

    NATIVE     = (1 / 12000, 1 / 12000)    # 0.3 arc seconds, about 10 m
    RESAMPLING = Resampling.mode           # classes: a coarse pixel takes the commonest, never a mean
    URL    = '/vsicurl/https://esa-worldcover.s3.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{tile}_Map.tif'

    def __init__(self, bbox, max_px: int = 2000) -> None:
        self.bounds = Bbox.from_any(bbox).bounds
        if self.bounds is None:
            raise ValueError('land cover is fetched for a box, not the whole world')
        self.max_px = max_px

    def __repr__(self):
        return f'WorldCover(bounds={self.bounds}, max_px={self.max_px})'

    @property
    def path(self) -> Path:
        """
        The cached land cover: UInt8 WorldCover classes, nodata 0.

        Examples
        --------
        >>> WorldCover('nile_delta').path.parent.name
        'worldcover'

        """
        minx, miny, maxx, maxy = self.bounds
        return PATH.cache / 'worldcover' / f'worldcover_{minx:.4f}_{miny:.4f}_{maxx:.4f}_{maxy:.4f}_{self.max_px}px.tif'

    @property
    def tiles(self) -> list:
        """
        The names of the 3-degree tiles the box touches, as WorldCover's file names spell them.

        Examples
        --------
        >>> WorldCover((29.8, 29.85, 32.6, 31.65)).tiles
        ['N27E027', 'N27E030', 'N30E027', 'N30E030']

        """
        minx, miny, maxx, maxy = self.bounds
        names = []
        for lat in range(3 * math.floor(miny / 3), math.ceil(maxy), 3):
            for lon in range(3 * math.floor(minx / 3), math.ceil(maxx), 3):
                names.append(f'{"N" if lat >= 0 else "S"}{abs(lat):02d}{"E" if lon >= 0 else "W"}{abs(lon):03d}')
        return names

    def fetch(self, refresh: bool = False) -> 'WorldCover':
        """
        Download the box's land cover into the cache, unless it is there already.

        Examples
        --------
        >>> WorldCover('nile_delta').fetch()

        """
        grid = Grid.for_box(self.bounds, self.NATIVE, self.max_px)
        if self.path.exists() and not refresh:
            grid.warn_if_coarse('ESA WorldCover (cached)', self.RESAMPLING)
            return self
        start, sources = time.perf_counter(), []
        with rasterio.Env(**GDAL_HTTP):
            for tile in self.tiles:
                try:
                    sources.append(rasterio.open(self.URL.format(tile=tile)))
                except RasterioIOError:
                    continue
            if not sources:
                raise ValueError(f'{self.bounds} has no WorldCover tile: it is open sea')
            grid.warn_if_coarse('ESA WorldCover', self.RESAMPLING)
            classes, transform = grid.merge(sources, nodata=0, resampling=self.RESAMPLING)
            crs = sources[0].crs
            for src in sources:
                src.close()
        RasterFile.write(self.path, classes.astype('uint8'), transform, crs, nodata=0)
        _log.info(f'{classes.shape[1]} x {classes.shape[0]} px from {len(sources)} tile(s) in {time.perf_counter() - start:.0f} s -> {self.path}')
        return self
