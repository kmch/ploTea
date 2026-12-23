"""
Raster file I/O: every read and write of a raster on disk happens in this module.

``RasterFile`` is one file (the lazy open, the decimated window, the declared scale, the
description, the rewrites); ``RasterAnalyzer`` describes many at once; ``RasterClipper`` cuts
one to a region. The ``.plotea`` accessor registered here gives the window a read returns its
extent and its masked values.

"""
import geopandas as gpd
import math
import numpy as np
import os
import pandas as pd
from pathlib import Path
from plotea.log import get_logger
from plotea.maps.rois import ROIS, Bbox
import rasterio
from rasterio.enums import Resampling
from rasterio.mask import mask
from rasterio.transform import Affine
from rasterio.warp import calculate_default_transform
from rasterio.warp import reproject as warp_reproject
from rasterio.windows import Window, from_bounds
import rioxarray                      # noqa: F401 -- registers the .rio accessor
from shapely.geometry import box as shapely_box
import warnings
import xarray as xr

__all__ = ['PloteaAccessor', 'RasterAnalyzer', 'RasterClipper', 'RasterFile']

_log = get_logger(__name__)


@xr.register_dataarray_accessor('plotea')
class PloteaAccessor:
    """
    The two things a map wants from a read, on the array itself: ``extent`` and ``to_masked``.

    Registered on every ``xarray.DataArray``, so a window from :meth:`Raster.read_window`
    answers ``window.plotea.extent`` without anything having to be carried alongside it.

    It exists because the alternatives are both wrong. Computing the extent from the
    coordinates gives cell *centres*, which are half a pixel inside the edges ``imshow``
    wants -- on the shipped DEM, 8.100417 against a true 8.1 -- and that error is silent.
    Returning the extent beside the array as a second value gives the caller two look-alike
    four-float tuples in opposite orders, which is a bug this package has already shipped.

    Examples
    --------
    >>> window = Raster('dem.tif').read_window(max_px=800)
    >>> plt.imshow(window.plotea.to_masked(), extent=window.plotea.extent)

    """

    def __init__(self, dataarray):
        self._da = dataarray

    @property
    def bbox(self):
        """
        The footprint as a ``Bbox``, so one read's extent can be another call's view.

        Examples
        --------
        >>> other.read_window(bbox=window.plotea.bbox)

        """
        left, bottom, right, top = self._da.rio.bounds()
        return Bbox.from_any([left, bottom, right, top])

    @property
    def extent(self):
        """
        ``(xmin, xmax, ymin, ymax)`` at the cell *edges*, which is what ``imshow`` takes.

        Note the order. A ``Bbox`` is ``(minx, miny, maxx, maxy)``; this is x then y, because
        that is what matplotlib wants. Use :attr:`bbox` when a region is what you mean.

        Examples
        --------
        >>> window.plotea.extent

        """
        left, bottom, right, top = self._da.rio.bounds()
        return (left, right, bottom, top)

    def to_masked(self) -> np.ma.MaskedArray:
        """
        The values as a masked array, with the declared nodata masked out.

        Two kinds of absence, and neither test catches the other: a sentinel is found by
        comparison, a NaN is not, because NaN equals nothing including itself.

        Examples
        --------
        >>> window.plotea.to_masked().count()

        """
        values = self._da.values
        nodata = self._da.rio.nodata
        if nodata is None:
            return np.ma.masked_invalid(values) if np.issubdtype(values.dtype, np.floating) \
                else np.ma.asarray(values)
        # np.isnan rather than `isinstance(nodata, float) and ...`: rio.nodata hands back a
        # numpy float, which is not a Python float, and the isinstance test silently fell
        # through to the comparison below -- which cannot match a NaN, so nothing masked.
        try:
            is_nan = bool(np.isnan(nodata))
        except (TypeError, ValueError):
            is_nan = False
        if is_nan:
            return np.ma.masked_invalid(values)
        return np.ma.masked_equal(values, nodata)


class RasterAnalyzer:
    """
    Report structure and value ranges of rasters as a pandas DataFrame.

    ``describe`` returns one row per raster (generic, no assumptions about naming);
    ``summary`` groups those rows via ``group_by`` and aggregates per group.

    Examples
    --------
    >>> RasterAnalyzer.describe(['a_regunit_43.tif', 'a_regunit_44.tif'])
    >>> RasterAnalyzer.summary('/data/rasters', group_by='dir')

    """

    REGUNIT_SUFFIX = r'_regunit_\d+.*'   # strip this from a tile filename to get its base name

    # gdalinfo-style column order for ``full`` (name/dir prepended, val_mean kept if present)
    FULL_COLUMNS = ['name', 'dir', 'size_gb', 'driver', 'width', 'height', 'n_bands', 'dtype',
                    'nodata', 'val_min', 'val_max', 'val_mean', 'compression', 'block_x', 'block_y',
                    'crs', 'res_x', 'res_y', 'x_min', 'y_min', 'x_max', 'y_max']

    @classmethod
    def describe(cls, rasters, stats: bool = True, approx: bool = True, full: bool = False) -> pd.DataFrame:
        """
        Return a DataFrame with one row per raster: name, dir, dtype, nodata, dims, size (+ value range).

        Parameters
        ----------
        rasters : str or Path or sequence
            A directory (searched recursively for ``*.tif``), a single raster, or a
            list of paths.
        stats : bool
            Also compute the value range (``val_min`` / ``val_max`` / ``val_mean``).
            Skip it (``False``) for a fast structure-only check of huge rasters.
        approx : bool
            When ``stats``, use approximate statistics (overviews / subsampling) --
            much faster on large rasters.
        full : bool
            Also report the full gdalinfo-style set of columns: ``driver``, ``n_bands``,
            ``compression``, block size (``block_x`` / ``block_y``), ``crs``, pixel size
            (``res_x`` / ``res_y``) and bounds (``x_min`` / ``y_min`` / ``x_max`` / ``y_max``),
            ordered as in ``FULL_COLUMNS``.

        Returns
        -------
        pandas.DataFrame

        Examples
        --------
        >>> RasterAnalyzer.describe('/data/rasters/merit_elv', stats=False)
        >>> RasterAnalyzer.describe('/data/dem.tif', full=True)

        """
        rows = []
        # GDAL caches computed statistics in a <raster>.aux.xml sidecar beside the file. That
        # writes into the data directory -- which may be read-only, or shared, or under
        # version control -- and a cached figure outlives the raster it describes, so a file
        # rewritten in place reports the old range. Neither is worth a cache nobody asked
        # for, so PAM is off and every pass is computed fresh.
        with rasterio.Env(GDAL_PAM_ENABLED='NO'):
            rows = cls._describe_rows(cls._paths(rasters), stats, approx, full)
        _log.info(f'Described {len(rows)} raster(s)')
        df = pd.DataFrame(rows)
        if full:
            df = df[[c for c in cls.FULL_COLUMNS if c in df.columns]]
        return df

    @classmethod
    def _describe_rows(cls, paths, stats, approx, full) -> list:
        """
        One row per raster. Split from :meth:`describe` only so the PAM setting wraps it.

        Examples
        --------
        >>> RasterAnalyzer._describe_rows(paths, stats=True, approx=False, full=True)

        """
        rows = []
        for path in paths:
            with rasterio.open(path) as ds:
                row = {'name': path.name,
                       'dir': path.parent.name,
                       'dtype': ds.dtypes[0],
                       'nodata': ds.nodata,
                       'width': ds.width,
                       'height': ds.height,
                       'size_gb': round(path.stat().st_size / 1e9, 4)}
                if stats:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')          # rasterio statistics() deprecation
                            st = ds.statistics(1, approx=approx)
                        row['val_min'], row['val_max'], row['val_mean'] = st.min, st.max, round(st.mean, 4)
                    except Exception as exc:                       # unreadable / all-nodata band
                        row['val_min'] = row['val_max'] = row['val_mean'] = float('nan')
                        _log.warning(f'no statistics for {path.name}, so its value range is unknown: {exc}')
                if full:
                    block_y, block_x = ds.block_shapes[0]          # (rows, cols) per gdalinfo Block=WxH
                    res_x, res_y = ds.res
                    b = ds.bounds
                    row.update(driver=ds.driver, n_bands=ds.count,
                               compression=(ds.compression.name if ds.compression else None),
                               block_x=block_x, block_y=block_y,
                               crs=(ds.crs.to_string() if ds.crs else None),
                               res_x=res_x, res_y=res_y,
                               x_min=b.left, y_min=b.bottom, x_max=b.right, y_max=b.top)
            rows.append(row)
        return rows

    @staticmethod
    def _group_key(df, group_by) -> pd.Series:
        """
        Derive a group key per row: a callable on the name, ``'dir'``, or a regex to strip.

        Examples
        --------
        >>> RasterAnalyzer._group_key(df, 'dir')

        """
        if callable(group_by):
            return df['name'].map(group_by)
        if group_by == 'dir':
            return df['dir']
        return df['name'].str.replace(group_by, '', regex=True)

    @staticmethod
    def _paths(rasters) -> list:
        """
        Normalise a directory, a single path, or a list into a sorted list of raster paths.

        Examples
        --------
        >>> RasterAnalyzer._paths('/data/rasters')

        """
        if isinstance(rasters, (str, Path)):
            p = Path(rasters).expanduser()
            return sorted(p.rglob('*.tif')) if p.is_dir() else [p]
        return [Path(r).expanduser() for r in rasters]

    @classmethod
    def summary(cls, rasters, group_by=REGUNIT_SUFFIX, stats: bool = True, approx: bool = True) -> pd.DataFrame:
        """
        Group the rasters and aggregate: file count, dtype, nodata, value range, total size.

        Parameters
        ----------
        rasters : str or Path or sequence
            As for ``describe``.
        group_by : str or callable
            How to form each row's group key from its filename: a regex *stripped* from
            the name (default ``_regunit_N...`` -> group tiles by base name); the literal
            ``'dir'`` to group by parent-directory name; or a callable ``name -> key``.
        stats, approx : bool
            As for ``describe``.

        Returns
        -------
        pandas.DataFrame
            Indexed by the group key, with ``n_files``, ``dtype``, ``nodata``,
            ``size_gb_total`` (+ ``val_min`` / ``val_max`` when ``stats``).

        Examples
        --------
        >>> RasterAnalyzer.summary('/data/rasters', group_by='dir')
        >>> RasterAnalyzer.summary(tiles, group_by=lambda n: n.split('_')[0])

        """
        df = cls.describe(rasters, stats=stats, approx=approx)
        df['group'] = cls._group_key(df, group_by)
        agg = {'n_files': ('name', 'count'), 'dtype': ('dtype', 'first'),
               'nodata': ('nodata', 'first'), 'size_gb_total': ('size_gb', 'sum')}
        if stats:
            agg.update(val_min=('val_min', 'min'), val_max=('val_max', 'max'))
        return df.groupby('group').agg(**agg).round(4)


class RasterClipper:
    """
    Clip a raster to a region, by any of several ways of naming that region.

    ``clip`` is the entry point; the mode picks which of the ``MODES`` builds the shapes
    to cut to. They live together because they share the snapping and writing helpers --
    a clip that does not snap to the source grid gives rasters that no longer align.

    Examples
    --------
    >>> RasterClipper.clip(src, 'roi', out, roi='parnu', snap=True)
    >>> RasterClipper.clip(src, 'bbox', out, bbox=(24.5, 58.0, 26.0, 59.0))

    """

    # Mode -> the method that builds the shapes to cut to (named, since the methods come later).
    MODES = {'bbox': '_clip_to_bbox', 'fraction': '_clip_to_fraction', 'geometry': '_clip_to_geometry', 'poi': '_clip_to_poi', 'roi': '_clip_to_roi'}

    @staticmethod
    def _bbox_to_shapes(minx, miny, maxx, maxy, crs):
        """Convert a bbox to a GeoSeries suitable for rasterio.mask."""
        return gpd.GeoSeries([shapely_box(minx, miny, maxx, maxy)], crs=crs)

    @staticmethod
    def clip(src, mode, out_file, **kwargs) -> 'Raster':
        """
        Clip a raster and write the result to *out_file*.

        Parameters
        ----------
        src : Raster or Path or str
            Source raster.
        mode : str
            Clip mode — one of 'roi', 'bbox', 'poi', 'fraction', 'geometry'.
        out_file : Path or str
            Output file path.

        Keyword arguments (vary by mode)
        ---------------------------------
        roi mode:
            roi (str) — named ROI from ``plotea.maps.rois.ROIS``.
        bbox mode:
            bbox (tuple) — (minx, miny, maxx, maxy) in raster CRS.
        poi mode:
            poi (tuple) — (lon, lat) centre of square clip window.
            half_width (float) — half-width of clip window (required).
        fraction mode:
            fraction (float) — centred fraction of raster extent, in (0, 1].
        geometry mode:
            geometry (GeoDataFrame) — vector geometry to clip to.
            geometry_bbox (bool) — clip to bbox of geometry instead of exact shape.

        Common kwargs (all modes):
            pad (float) — fractional padding on each bbox side (default 0).
            snap (bool) — snap bbox to pixel grid (default False).

        Returns
        -------
        Raster
            New Raster pointing at *out_file*.

        Examples
        --------
        >>> clip(src, 'roi', out, roi='parnu', snap=True)
        >>> clip(src, 'bbox', out, bbox=(24.5, 58.0, 26.0, 59.0))
        >>> clip(src, 'poi', out, poi=(25.0, 58.5), half_width=0.5)
        >>> clip(src, 'fraction', out, fraction=0.1)
        >>> clip(src, 'geometry', out, geometry=gdf, geometry_bbox=True)
        """
        if mode not in RasterClipper.MODES:
            raise ValueError(f"Unknown clip mode '{mode}'. Available: {list(RasterClipper.MODES)}")

        from plotea.maps.raster import Raster        # the type this returns; raster.py imports this module

        src_path = Path(src.path) if hasattr(src, 'path') else Path(src)
        out_file = Path(out_file)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        with rasterio.open(src_path) as ds:
            shapes = getattr(RasterClipper, RasterClipper.MODES[mode])(ds, **kwargs)
            # A rectangle is a window, not a mask. Every mode but 'geometry' produces
            # one, and so does 'geometry' with geometry_bbox=True; masking it would
            # rasterise a box to cut out a box, and would write nodata into the edge
            # cells that a raw (unsnapped) bbox leaves straddling the boundary.
            union = shapes.union_all() if hasattr(shapes, 'union_all') else shapes.unary_union
            if union.equals(shapely_box(*union.bounds)):
                RasterClipper._write_window(ds, union.bounds, out_file)
            else:
                RasterClipper._write_clip(ds, shapes, out_file)

        _log.info(f"Clipped {src_path} → {out_file}")
        return Raster(path=out_file)

    @staticmethod
    def _clip_to_bbox(ds, **kwargs):
        """Resolve clip shapes for an explicit bounding box.

        Required kwargs: bbox (minx, miny, maxx, maxy).
        Optional kwargs: pad (float), snap (bool).
        """
        bbox = kwargs['bbox']
        pad = kwargs.get('pad', 0.0)
        snap = kwargs.get('snap', False)
        minx, miny, maxx, maxy = RasterClipper._pad_bbox(*bbox, pad)
        if snap:
            minx, miny, maxx, maxy = RasterClipper._snap_bbox(minx, miny, maxx, maxy, ds.transform)
        return RasterClipper._bbox_to_shapes(minx, miny, maxx, maxy, ds.crs)

    @staticmethod
    def _clip_to_fraction(ds, **kwargs):
        """Resolve clip shapes for a centred fraction of the raster extent.

        Required kwargs: fraction (float in (0, 1]).
        Optional kwargs: pad (float), snap (bool).
        """
        fraction = kwargs['fraction']
        pad = kwargs.get('pad', 0.0)
        snap = kwargs.get('snap', False)
        if not 0 < fraction <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")
        b  = ds.bounds
        cx = (b.left + b.right) / 2
        cy = (b.bottom + b.top) / 2
        hw = (b.right - b.left) * fraction / 2
        hh = (b.top - b.bottom) * fraction / 2
        minx, maxx = cx - hw, cx + hw
        miny, maxy = cy - hh, cy + hh
        minx, miny, maxx, maxy = RasterClipper._pad_bbox(minx, miny, maxx, maxy, pad)
        if snap:
            minx, miny, maxx, maxy = RasterClipper._snap_bbox(minx, miny, maxx, maxy, ds.transform)
        return RasterClipper._bbox_to_shapes(minx, miny, maxx, maxy, ds.crs)

    @staticmethod
    def _clip_to_geometry(ds, **kwargs):
        """Resolve clip shapes for a vector geometry (exact shape or bbox).

        Required kwargs: geometry (GeoDataFrame or GeoSeries).
        Optional kwargs: geometry_bbox (bool), pad (float), snap (bool).
        """
        geometry = kwargs['geometry']
        geometry_bbox = kwargs.get('geometry_bbox', False)
        pad = kwargs.get('pad', 0.0)
        snap = kwargs.get('snap', False)
        shapes = geometry.to_crs(ds.crs).geometry \
            if isinstance(geometry, gpd.GeoDataFrame) else geometry
        if geometry_bbox:
            minx, miny, maxx, maxy = RasterClipper._pad_bbox(*shapes.total_bounds, pad)
            if snap:
                minx, miny, maxx, maxy = RasterClipper._snap_bbox(minx, miny, maxx, maxy, ds.transform)
            shapes = RasterClipper._bbox_to_shapes(minx, miny, maxx, maxy, ds.crs)
        return shapes

    @staticmethod
    def _clip_to_poi(ds, **kwargs):
        """Resolve clip shapes for a point-of-interest square window.

        Required kwargs: poi (lon, lat), half_width (float).
        Optional kwargs: pad (float), snap (bool).
        """
        poi = kwargs['poi']
        if 'half_width' not in kwargs:
            raise ValueError("poi mode requires half_width")
        half_width = kwargs['half_width']
        pad = kwargs.get('pad', 0.0)
        snap = kwargs.get('snap', False)
        cx, cy = poi
        minx, maxx = cx - half_width, cx + half_width
        miny, maxy = cy - half_width, cy + half_width
        minx, miny, maxx, maxy = RasterClipper._pad_bbox(minx, miny, maxx, maxy, pad)
        if snap:
            minx, miny, maxx, maxy = RasterClipper._snap_bbox(minx, miny, maxx, maxy, ds.transform)
        return RasterClipper._bbox_to_shapes(minx, miny, maxx, maxy, ds.crs)

    @staticmethod
    def _clip_to_roi(ds, **kwargs):
        """Resolve clip shapes for a named ROI.

        Required kwargs: roi (str).
        Optional kwargs: pad (float), snap (bool).
        """
        roi = kwargs['roi']
        pad = kwargs.get('pad', 0.0)
        snap = kwargs.get('snap', False)
        if roi not in ROIS:
            raise ValueError(f"Unknown ROI '{roi}'. Available: {list(ROIS.keys())}")
        minx, miny, maxx, maxy = RasterClipper._pad_bbox(*ROIS[roi], pad)
        if snap:
            minx, miny, maxx, maxy = RasterClipper._snap_bbox(minx, miny, maxx, maxy, ds.transform)
        return RasterClipper._bbox_to_shapes(minx, miny, maxx, maxy, ds.crs)

    @staticmethod
    def _output_profile(ds, width, height, transform):
        """Build a write profile rather than inheriting one.

        ``ds.meta`` carries no compression, so a clip cut from a compressed source
        came out several times larger than it needed to be; ``ds.profile`` would
        carry the source's block size instead, which a GeoTIFF rejects once the clip
        is smaller than one block. So: keep the source's compression (deflate if it
        had none), and tile only when the result is large enough for tiling to be
        legal -- blocks must be a multiple of 16 and no larger than the image.
        """
        profile = ds.meta.copy()
        profile.update(
            driver='GTiff',
            width=int(width),
            height=int(height),
            transform=transform,
            compress=ds.profile.get('compress', 'deflate'),
        )
        if width >= 256 and height >= 256:
            profile.update(tiled=True, blockxsize=256, blockysize=256)
        return profile

    @staticmethod
    def _pad_bbox(minx, miny, maxx, maxy, pad):
        """Apply fractional padding to a bounding box."""
        if pad == 0.0:
            return minx, miny, maxx, maxy
        w, h = maxx - minx, maxy - miny
        return minx - w * pad, miny - h * pad, maxx + w * pad, maxy + h * pad

    @staticmethod
    def _snap_bbox(minx, miny, maxx, maxy, transform):
        """Expand a bbox outward to align with the raster's pixel grid.

        Ensures that two rasters with the same pixel grid clipped to the same
        nominal bbox always produce identical shapes — preventing the off-by-one
        pixel mismatches that arise when floating-point bbox edges land mid-pixel.
        """
        res_x = transform.a        # pixel width  (positive)
        res_y = abs(transform.e)   # pixel height (positive magnitude)
        ox    = transform.c        # x of left edge of grid
        oy    = transform.f        # y of top  edge of grid
        minx  = ox + math.floor((minx - ox) / res_x) * res_x
        maxx  = ox + math.ceil( (maxx - ox) / res_x) * res_x
        maxy  = oy - math.floor((oy - maxy) / res_y) * res_y
        miny  = oy - math.ceil( (oy - miny) / res_y) * res_y
        return minx, miny, maxx, maxy

    @staticmethod
    def _snap_window(ds, bounds, tol=1e-6):
        """The window covering *bounds*, grown outward to whole pixels.

        Rounds a pixel offset that sits within *tol* of an integer to that integer
        before flooring or ceiling it. Without that, a bbox already snapped to the
        grid comes back from ``from_bounds`` as e.g. 721.000000000001 cells wide,
        and the ceiling turns a float artefact into a whole extra column. Growing
        outward (rather than to nearest) also makes the result deterministic: two
        rasters on one grid clipped to one bbox always come out the same shape.
        """
        tidy = lambda value: round(value) if abs(value - round(value)) < tol else value
        exact   = from_bounds(*bounds, ds.transform)
        col_off = math.floor(tidy(exact.col_off))
        row_off = math.floor(tidy(exact.row_off))
        window  = Window(col_off, row_off,
                         math.ceil(tidy(exact.col_off + exact.width)) - col_off,
                         math.ceil(tidy(exact.row_off + exact.height)) - row_off)
        return window.intersection(Window(0, 0, ds.width, ds.height))

    @staticmethod
    def _write_clip(ds, shapes, out_file):
        """Run rasterio.mask and write the clipped raster."""
        out_image, out_transform = mask(dataset=ds, shapes=shapes, crop=True)
        profile = RasterClipper._output_profile(ds, out_image.shape[2], out_image.shape[1],
                                                out_transform)
        with rasterio.open(out_file, 'w', **profile) as dst:
            dst.write(out_image)

    @staticmethod
    def _write_window(ds, bounds, out_file):
        """Read the window covering *bounds* and write it, unchanged.

        The path for any rectangular clip. ``rasterio.mask`` would also work, but it
        builds a polygon, rasterises it, and sets every cell outside it to the
        dataset's nodata -- or to 0 when there is none, which on a DEM is sea level.
        For a rectangle none of that is wanted: the window *is* the answer, and the
        values inside it are copied through untouched.
        """
        window  = RasterClipper._snap_window(ds, bounds)
        data    = ds.read(window=window)
        profile = RasterClipper._output_profile(ds, data.shape[2], data.shape[1],
                                                ds.window_transform(window))
        with rasterio.open(out_file, 'w', **profile) as dst:
            dst.write(data)


class RasterFile:
    """
    A raster on disk, and every way plotea reads or writes one.

    ``Raster`` is what a figure works with -- data, colours, labels -- and hands each read and
    write to the ``RasterFile`` it holds, so all file I/O sits in this one module: the lazy
    open, the decimated window, the declared scale, the gdalinfo-style description, and the
    rewrites (reprojected, aligned to another grid).

    Parameters
    ----------
    path : str or Path
        A GeoTIFF, VRT or anything else GDAL opens.

    Examples
    --------
    >>> RasterFile('sardinia_elv.tif').read_window(max_px=800)
    >>> RasterFile('sardinia_elv.tif').describe(statistics=False)

    """

    def __init__(self, path):
        self.path = Path(path).expanduser()

    def __repr__(self):
        return f"RasterFile(path='{self.path}')"

    @property
    def name(self) -> str:
        """
        The file stem.

        Examples
        --------
        >>> RasterFile('/data/merit_twi.vrt').name
        'merit_twi'

        """
        return self.path.stem

    def align_to(self, reference, out_file, resampling=None) -> Path:
        """
        Write a copy reprojected and snapped onto ``reference``'s CRS, resolution and extent.

        Parameters
        ----------
        reference : RasterFile or str or Path
        out_file : str or Path
        resampling : rasterio.enums.Resampling, optional
            Bilinear if None, which suits continuous values; pass ``Resampling.nearest`` for
            classes, whose codes interpolation would turn into classes that do not exist.

        Returns
        -------
        Path
            ``out_file``.

        Examples
        --------
        >>> RasterFile('bdod.tif').align_to(RasterFile('dem.tif'), 'bdod_on_dem.tif')

        """
        reference = reference if isinstance(reference, RasterFile) else RasterFile(reference)
        out_file  = Path(out_file)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        resampling = resampling if resampling is not None else Resampling.bilinear
        aligned    = self.open().rio.reproject_match(reference.open(), resampling=resampling)
        aligned.rio.to_raster(out_file, driver='GTiff')
        _log.info(f'{self.path} -> {out_file}')
        return out_file

    def declared_scale(self) -> float:
        """
        The scale the file records on its first band, or 1.0 where it records none.

        GDAL's convention is ``physical = raw * scale``, so a proportion stored as 0-10000
        carries ``scale = 1e-4``. Reading it from the band rather than being told means a
        scaled raster plots and analyses in physical units by default.

        Examples
        --------
        >>> RasterFile('upstream_proportion_class10.tif').declared_scale()
        0.0001

        """
        try:
            with rasterio.open(self.path) as src:
                declared = src.scales[0]
        except Exception:                      # not a raster yet, or a driver without scales
            return 1.0
        return float(declared) if declared not in (None, 0) else 1.0

    def describe(self, statistics: bool = True) -> pd.Series:
        """
        Everything ``gdalinfo`` would say about the file, as one labelled column.

        The same fields :meth:`RasterAnalyzer.describe` tabulates for many rasters, for one
        raster and down the page. The statistics are exact, not read off the overviews: an
        approximate maximum is wrong by whatever the overview averaged away -- 1766 against a
        true 1819 on the shipped DEM.

        Parameters
        ----------
        statistics : bool
            Compute ``val_min`` / ``val_max`` / ``val_mean``. The only part that opens the
            band, so leaving it out is instant even on a continental mosaic.

        Returns
        -------
        pandas.Series
            Indexed by ``name``, ``path``, ``subdir``, ``size_gb``, ``driver``, ``width``,
            ``height``, ``n_bands``, ``dtype``, ``nodata``, ``val_min``, ``val_max``,
            ``val_mean``, ``compression``, ``block_x``, ``block_y``, ``crs``, ``res_x``,
            ``res_y``, ``x_min``, ``y_min``, ``x_max``, ``y_max``.

        Examples
        --------
        >>> RasterFile('sardinia_elv.tif').describe(statistics=False)['nodata']

        """
        row = RasterAnalyzer.describe([self.path], stats=statistics, approx=False, full=True).iloc[0]
        # describe names it 'dir' because a table of many rasters is grouped by it; for one
        # raster the useful pair is the full path and the directory it sits in.
        row = row.rename({'dir': 'subdir'})
        row['path'] = str(self.path)
        order = ['name', 'path', 'subdir', 'size_gb', 'driver', 'width', 'height', 'n_bands',
                 'dtype', 'nodata', 'val_min', 'val_max', 'val_mean', 'compression',
                 'block_x', 'block_y', 'crs', 'res_x', 'res_y', 'x_min', 'y_min', 'x_max',
                 'y_max']
        return row.reindex([field for field in order if statistics or
                            field not in ('val_min', 'val_max', 'val_mean')])

    def open(self) -> xr.DataArray:
        """
        The whole file as a lazy, masked DataArray: nothing is read until a value is asked for.

        Examples
        --------
        >>> RasterFile('/data/merit_twi.vrt').open().rio.bounds()

        """
        return rioxarray.open_rasterio(self.path, masked=True)

    @staticmethod
    def _read_block_max(ds, win, out):
        """
        The window at full resolution, reduced to about ``out`` by each block's maximum, NaN where a block is empty.

        Examples
        --------
        >>> data, transform = RasterFile._read_block_max(ds, win, (50, 50))

        """
        full = ds.read(1, window=win, boundless=True).astype('float64')
        if ds.nodata is not None and not np.isnan(ds.nodata):
            full[full == ds.nodata] = np.nan
        fy, fx     = int(np.ceil(full.shape[0] / out[0])), int(np.ceil(full.shape[1] / out[1]))
        rows, cols = int(np.ceil(full.shape[0] / fy)), int(np.ceil(full.shape[1] / fx))
        padded = np.full((rows * fy, cols * fx), np.nan)
        padded[:full.shape[0], :full.shape[1]] = full
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)               # all-NaN blocks are expected
            blocks = np.nanmax(padded.reshape(rows, fy, cols, fx), axis=(1, 3))
        return blocks, ds.window_transform(win) @ Affine.scale(fx, fy)

    def read_window(self, bbox=None, max_px: int = 2000, every: int = None, resampling: str = None, scale: float = 1.0) -> xr.DataArray:
        """
        Read one decimated window, as a DataArray carrying its own extent, CRS and nodata.

        Decimates to about ``max_px`` on the longer side, so a continent-sized raster can be
        drawn without reading it at full resolution.

        Parameters
        ----------
        bbox : str or list or Bbox, optional
            The window: a region name, a ``[minx, miny, maxx, maxy]`` box, or a ``Bbox``.
            The whole file if None.
        max_px : int
            Target size of the longer output side. Ignored when ``every`` is given.
        every : int, optional
            Read one pixel in every ``every``, in both directions. It subsamples: the
            resampling defaults to ``'nearest'``, so the values are pixels that exist in the
            file rather than averages of their neighbours; pass ``resampling='average'`` to
            average each block instead.
        resampling : str, optional
            rasterio resampling name: 'average' (the default without ``every``) for
            continuous values, 'nearest' for a class raster, 'max' for a sparse one such as
            a stream network, whose pixels averaging or skipping would lose. 'max' reads the
            window at full resolution and takes each block's maximum in numpy, because
            GDAL's own turns a raster with NaN nodata into nothing but NaN.
        scale : float
            Multiply the values (and the nodata) by this, to physical units.

        Returns
        -------
        xarray.DataArray
            With the coordinates, transform and nodata of what was actually read, which is
            not what was asked for, since a decimated read lands on cell boundaries:
            ``window.plotea.extent`` for ``imshow``, ``window.plotea.bbox`` to feed another
            read, ``window.plotea.to_masked()`` for numpy. The file's dtype is kept unless
            ``scale`` makes the values physical floats.

        Examples
        --------
        >>> window = RasterFile('/data/merit_twi.vrt').read_window('eu', max_px=800)
        >>> window.plotea.extent

        """
        extent = Bbox.from_any(bbox).extent if bbox is not None else None
        with rasterio.open(self.path) as ds:
            if extent is None:
                b = ds.bounds
                extent = (b.left, b.right, b.bottom, b.top)
            lon0, lon1, lat0, lat1 = extent
            win = from_bounds(lon0, lat0, lon1, lat1, ds.transform)
            if every is not None:
                if int(every) < 1:
                    raise ValueError(f'every must be at least 1, not {every}; it is a pixel '
                                     f'stride, and a stride below 1 would mean inventing '
                                     f'pixels the file does not have')
                every = int(every)
                out   = (max(1, round(win.height / every)), max(1, round(win.width / every)))
                # Subsampling, because "every tenth pixel" means a pixel that is in the file.
                method = resampling if resampling is not None else 'nearest'
            else:
                factor = min(1.0, max_px / max(win.width, win.height))
                out    = (max(1, round(win.height * factor)), max(1, round(win.width * factor)))
                method = resampling if resampling is not None else 'average'
                if factor < 1.0:
                    # Implicit: nobody asked for fewer pixels than the file has, so it is said out loud.
                    rows, cols = round(win.height), round(win.width)
                    _log.warning(f'{Path(self.path).name}: the window is {cols} x {rows} px, more than max_px={max_px}; read as '
                                 f'{out[1]} x {out[0]} px ({self.share(out[0] * out[1] / (rows * cols))} of the pixels) by {method!r} resampling. '
                                 f'Pass max_px={max(rows, cols)} to read every pixel')
            nodata, crs = ds.nodata, ds.crs
            if method == 'max' and (out[0] < win.height or out[1] < win.width):
                data, transform = self._read_block_max(ds, win, out)
                nodata = float('nan')
            else:
                # No masked=True: a masked read of an integer band comes back float with NaN,
                # and this package cares which type a raster is. The nodata is declared on
                # the result instead, and ``window.plotea.to_masked()`` applies it when wanted.
                data = ds.read(1, window=win, out_shape=out, resampling=Resampling[method], boundless=True)
                # The transform of what was actually read, which is not the file's: the
                # window moved the origin and the decimation stretched the pixels.
                transform = ds.window_transform(win) @ Affine.scale(win.width / out[1], win.height / out[0])
            out = data.shape

        if scale != 1.0:                                            # -> physical units
            data   = data * scale
            nodata = None if nodata is None else nodata * scale
        # Cell centres, because that is what a coordinate is; the edges come back from
        # ``rio.bounds()``, which is why the extent is read off that and never off these.
        rows, cols = np.arange(out[0]), np.arange(out[1])
        window = xr.DataArray(data, dims=('y', 'x'), name=self.name,
                              coords={'y': transform.f + (rows + 0.5) * transform.e,
                                      'x': transform.c + (cols + 0.5) * transform.a})
        window.rio.write_transform(transform, inplace=True)
        if crs is not None:
            window.rio.write_crs(crs, inplace=True)
        if nodata is not None:
            window.rio.write_nodata(nodata, inplace=True)
        return window

    def reproject(self, dst_crs: int, out_file=None) -> Path:
        """
        Write a copy reprojected to ``dst_crs`` (an EPSG code), nearest-neighbour.

        Returns
        -------
        Path
            ``out_file``, or ``<stem>_reproj_<epsg>.tif`` beside the source when None.

        Examples
        --------
        >>> RasterFile('/data/merit_elv.vrt').reproject(3035)

        """
        target   = f'EPSG:{dst_crs}'
        out_file = Path(out_file) if out_file is not None else self.path.parent / f'{self.path.stem}_reproj_{dst_crs}.tif'
        with rasterio.open(self.path) as src:
            transform, width, height = calculate_default_transform(src.crs, target, src.width, src.height, *src.bounds)
            meta = src.meta.copy()
            meta.update(crs=target, transform=transform, width=width, height=height)
            with rasterio.open(out_file, 'w', **meta) as dst:
                for band in range(1, src.count + 1):
                    warp_reproject(source=rasterio.band(src, band), destination=rasterio.band(dst, band),
                              src_transform=src.transform, src_crs=src.crs,
                              dst_transform=transform, dst_crs=target, resampling=Resampling.nearest)
        _log.info(f'{self.path} to {target} -> {out_file}')
        return out_file

    @staticmethod
    def share(fraction: float) -> str:
        """
        A fraction as a percentage, with decimals where whole percent would read 0%.

        Examples
        --------
        >>> RasterFile.share(0.32), RasterFile.share(0.0035)
        ('32%', '0.35%')

        """
        return f'{fraction:.0%}' if fraction >= 0.01 else f'{fraction:.2%}'

    @classmethod
    def write(cls, path, values, transform, crs, nodata=None, **profile) -> 'RasterFile':
        """
        Write a 2-D array as a tiled, deflate-compressed GeoTIFF, through a temporary file.

        The temporary file is renamed into place only once complete, so a reader -- another
        process filling the same cache, say -- never opens half a file.

        Parameters
        ----------
        path : str or Path
        values : numpy.ndarray
            One band, rows by columns.
        transform : affine.Affine
        crs : rasterio CRS or str
        nodata : float, optional
        **profile
            Extra GeoTIFF creation options, overriding the defaults (``predictor``, say).

        Examples
        --------
        >>> RasterFile.write('dem.tif', values, transform, 'EPSG:4326', nodata=-9999.0)

        """
        path      = Path(path)
        predictor = 3 if np.issubdtype(values.dtype, np.floating) else 2
        options   = dict(driver='GTiff', width=values.shape[1], height=values.shape[0], count=1, dtype=values.dtype, crs=crs, transform=transform, nodata=nodata, compress='deflate', predictor=predictor, tiled=True, blockxsize=256, blockysize=256)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f'{path.name}.{os.getpid()}.part')
        with rasterio.open(part, 'w', **{**options, **profile}) as dst:
            dst.write(values, 1)
        part.replace(path)
        return cls(path)
