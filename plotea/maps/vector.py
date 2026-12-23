"""
Vector layers: the generic ``Vector``, and the datasets a basemap draws -- rivers, lakes, basins, countries.

"""
import cartopy.io.shapereader as shpreader
import copy
import geopandas as gpd
import math
import numpy as np
import os
import pandas as pd
from pathlib import Path
from plotea.config import PATH
from plotea.log import get_logger
from plotea.maps.basemap_styles import BASEMAP_STYLE_DEFAULT, ZORDER
from plotea.maps.fetch import download
from plotea.maps.rois import Bbox
import rasterio
import shapely
from shapely.geometry import LineString, MultiLineString

__all__ = ['Country', 'HydroBasins', 'HydroLakes', 'HydroRivers', 'Lakes', 'Streams', 'Vector']

_log = get_logger(__name__)

# The classes run A-Z where inheritance allows: a subclass follows its base, so Vector
# comes first, HydroLakes after Lakes and HydroRivers after Streams.

class Vector:
    """
    A vector dataset that is neither necessarily a file nor a GeoDataFrame.

    Can be initialised with a file path, a GeoDataFrame, both, or neither.
    Data is loaded from disk lazily -- only when first accessed via ``.data``.

    Any vector is a map layer: ``plot(ax)`` draws it, so it can go in
    ``BaseMap(layers=[...])`` or onto a map after ``BaseMap.plot()``. Its look is the class's
    defaults (``_PLOT``), overridden by the ``plot_kwargs`` given here, overridden by the
    keywords of a ``plot`` call.

    Parameters
    ----------
    path : str or Path, optional
    data : geopandas.GeoDataFrame, optional
    **plot_kwargs
        How to draw it, passed to ``GeoDataFrame.plot``: ``color``, ``markersize``, ...

    Examples
    --------
    >>> Vector('plants.gpkg', color='black', markersize=4).plot(ax)
    >>> BaseMap('nile_delta', relief=True, layers=[Vector(data=plants, color='black')]).plot()

    """

    _PLOT = dict(zorder=ZORDER['points'])

    def __init__(self, path=None, data=None, **plot_kwargs):
        self.path        = Path(path) if path is not None else None
        self._data       = data
        self.plot_kwargs = plot_kwargs

    def __repr__(self):
        return f"{type(self).__name__}(path={self.path}, data={'loaded' if self._data is not None else 'not loaded'})"

    @property
    def crs(self):
        return self.data.crs if self.data is not None else None

    @property
    def data(self) -> gpd.GeoDataFrame | None:
        if self._data is None and self.path is not None:
            self._data = gpd.read_file(self.path)
        return self._data

    @data.setter
    def data(self, value):
        self._data = value

    def clip(self, mask_geometry, keep_geom_type=True) -> 'Vector':
        """Clip to *mask_geometry*. Returns a new Vector; self is not modified."""
        if self.data is None:
            raise ValueError("No data to clip.")
        clipped = gpd.clip(self.data, mask_geometry, keep_geom_type=keep_geom_type).reset_index(drop=True)
        return Vector(data=clipped)

    @classmethod
    def from_any(cls, vector) -> 'Vector | None':
        """
        Coerce a ``Vector``, a GeoDataFrame, a path, or None into this class (or None).

        A ``Vector`` of another class keeps its data and path and takes this class's
        drawing, so ``Lakes.from_any(Vector('lakes.gpkg'))`` fills polygons.

        Examples
        --------
        >>> Lakes.from_any('lakes.gpkg')
        >>> Lakes.from_any(None) is None
        True

        """
        if vector is None or type(vector) is cls:
            return vector
        if isinstance(vector, Vector):
            return cls(path=vector.path, data=vector._data, **vector.plot_kwargs)
        if isinstance(vector, gpd.GeoDataFrame):
            return cls(data=vector)
        if isinstance(vector, (str, Path)):
            return cls(path=vector)
        raise TypeError(f'a vector is a Vector, a GeoDataFrame, a path or None; got {type(vector).__name__}')

    def info(self):
        print(f"path    : {self.path}")
        print(f"has data: {self._data is not None}")
        if self.data is not None:
            print(f"rows    : {len(self.data)}")
            print(f"crs     : {self.crs}")
            print(f"columns : {list(self.data.columns)}")
            print(f"bounds  : {self.data.total_bounds}")

    def plot(self, ax=None, **kwargs):
        """
        Draw the vector on ``ax``, reprojected to the axes' projection first; keywords override its look.

        Reprojecting once and drawing in the axes' own CRS lets cartopy skip its slow
        per-vertex reprojection of every feature (a dense network: minutes -> seconds).

        Examples
        --------
        >>> Vector('plants.gpkg').plot(ax, color='black', markersize=3)

        """
        if self.data is None:
            raise ValueError('No data to plot.')
        data = self.data
        if data.empty:                          # a box no lake or plant reaches
            return ax
        kwargs = {**self._PLOT, **self.plot_kwargs, **kwargs}
        proj   = getattr(ax, 'projection', None)
        if proj is not None and data.crs is not None and 'transform' not in kwargs:
            data = data.to_crs(proj)
            kwargs['transform'] = proj
        return data.plot(ax=ax, **kwargs)

    def save(self, out_file) -> Path:
        """Write to *out_file* (format inferred from extension). Returns the path."""
        if self.data is None:
            raise ValueError("No data to save.")
        out_file = Path(out_file)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        self.data.to_file(out_file)
        _log.info(f"Saved vector to {out_file}")
        return out_file

    def to_crs(self, crs) -> 'Vector':
        """Return a new Vector reprojected to *crs*."""
        if self.data is None:
            raise ValueError("No data to reproject.")
        return Vector(data=self.data.to_crs(crs))

    def with_defaults(self, **plot_kwargs) -> 'Vector':
        """
        A shallow copy drawn with these keywords unless its own ``plot_kwargs`` say otherwise.

        How ``BaseMap`` gives rivers and lakes its style's colours while a colour you set on
        the vector still wins.

        Examples
        --------
        >>> Lakes('lakes.gpkg').with_defaults(facecolor='#cfe1f2').plot(ax)

        """
        out = copy.copy(self)
        out.plot_kwargs = {**plot_kwargs, **self.plot_kwargs}
        return out


# Countries ------------------------------------------------------------

class Country(Vector):
    """
    A country polygon (Natural Earth ``admin_0``) plus the ROI box for zooming to it.

    ``Country('fr')`` carries two things a country panel needs: ``.bbox``, the
    region-of-interest box from ``ROIS`` (the *view* extent, e.g. mainland France),
    and ``.data``, the country's polygon -- lazily loaded from Natural Earth and
    clipped to that ROI, so overseas territories and any globe-spanning geometry are
    dropped before any downstream drawing, clipping or bounds computation.

    Parameters
    ----------
    code : str
        A country code that is both a key of ``ROIS`` (lower-case, e.g. 'fr') and,
        upper-cased, the Natural Earth ``ISO_A2_EH`` code (e.g. 'FR').
    resolution : str
        Natural Earth resolution: '50m' (default), '110m' or '10m'.
    clip : bool
        Clip the polygon to the ROI box before storing it. True by default -- this
        is what removes overseas territories.
    pad : float
        Fractional padding on the ROI box used *for clipping* (not for the view), so
        the mainland outline is not shaved at the box edges while distant territories
        are still cut.

    Notes
    -----
    ``ISO_A2_EH``, not ``ISO_A2``: Natural Earth codes France and Norway as
    ``ISO_A2 == '-99'`` (a sovereignty quirk); the ``_EH`` variant gives the
    expected 'FR'/'NO'. ``.data`` is a one-row (single country) ``GeoDataFrame`` in
    EPSG:4326; on a plotea ``LonLatAxes`` it draws with a bare ``.plot(ax=ax)``.

    Examples
    --------
    >>> fr = Country('fr')
    >>> fr.bbox.extent                       # mainland view extent, from ROIS
    (-4.762, 9.556, 41.384, 51.097)
    >>> ax = fr.data.plot(facecolor='none', edgecolor='k')   # mainland outline

    """

    def __init__(self, code: str, resolution: str = '50m', clip: bool = True, pad: float = 0.15) -> None:
        """
        Resolve the code to its ROI box; the polygon loads lazily on first ``.data`` access.

        Examples
        --------
        >>> fr = Country('fr')

        """
        super().__init__()
        self.roi = code.lower()
        self.iso = code.upper()
        self.resolution = resolution
        self._clip = clip
        self._pad = pad
        self.bbox = Bbox.from_name(self.roi)

    @property
    def data(self) -> gpd.GeoDataFrame:
        """
        The country polygon, loaded from Natural Earth and clipped to the ROI, cached after first access.

        Examples
        --------
        >>> Country('fr').data.shape[0]
        1

        """
        if self._data is None:
            self._data = self._load()
        return self._data

    @data.setter
    def data(self, value):
        self._data = value

    def _load(self) -> gpd.GeoDataFrame:
        """
        Read Natural Earth ``admin_0_countries``, select this country by ``ISO_A2_EH``, and clip to the ROI.

        Examples
        --------
        >>> gdf = Country('fr')._load()

        """
        gdf = gpd.read_file(self.shapefile(self.resolution))
        sel = gdf[gdf['ISO_A2_EH'] == self.iso]
        if sel.empty:
            raise KeyError(f'no country with ISO_A2_EH == {self.iso!r} in Natural Earth admin_0_countries')
        _log.info(f'{self.iso}: {len(sel)} feature(s) selected')
        if self._clip:
            clip_box = Bbox.from_name(self.roi, pad=self._pad).bbox
            sel = gpd.clip(sel, clip_box)
        return sel.dissolve().reset_index(drop=True)

    @staticmethod
    def shapefile(resolution: str = '50m') -> str:
        """
        The path to the Natural Earth ``admin_0_countries`` shapefile (country polygons).

        Fetched and cached by cartopy exactly like the basemap layers, so the first call at a
        given resolution reaches the network and every call after is offline. This is a
        *different* file from the border lines ``Borders`` draws
        (``admin_0_boundary_lines_land``): those are outlines, this carries the filled
        country polygons and their ISO attributes.

        Examples
        --------
        >>> gdf = gpd.read_file(Country.shapefile('50m'))

        """
        return shpreader.natural_earth(resolution=resolution, category='cultural', name='admin_0_countries')


# Basins ---------------------------------------------------------------

class HydroBasins(Vector):
    """
    HydroBASINS drainage basins at a given Pfafstetter level (1 coarse ... 12 fine).

    A ``Vector`` over the HydroBASINS shapefiles: coarser levels give fewer, larger
    basins (useful e.g. as conservative spatial cross-validation groups), finer
    levels give many small sub-basins. Loaded lazily like any ``Vector`` -- draw
    with ``.plot(ax=ax)``.

    Parameters
    ----------
    level : int
        Pfafstetter level, 1-12.
    base_dir : str or Path, optional
        Directory holding ``hybas_{region}_lev{NN}_v1c.shp``. Defaults to the
        ``HYDROBASINS_DIR`` environment variable; a consumer package can set that
        from its own config so ``HydroBasins(level)`` works with no path.
    region : str
        HydroBASINS regional code in the filename (e.g. 'eu', 'na', 'as').

    Examples
    --------
    >>> hb = HydroBasins(level=2)                     # HYDROBASINS_DIR must be set
    >>> hb = HydroBasins(level=6, base_dir='~/data/hybas_eu_lev01-12_v1c')
    >>> fig, ax = plotea.BaseMap(bbox='eu').plot()
    >>> hb.data.plot(ax=ax, facecolor='none', edgecolor='b')

    """

    id_col = 'HYBAS_ID'

    def __init__(self, level, base_dir=None, region: str = 'eu') -> None:
        """
        Resolve the shapefile for ``level`` and ``region``; the geometry loads lazily.

        Examples
        --------
        >>> hb = HydroBasins(level=2)

        """
        if not 1 <= level <= 12:
            raise ValueError(f'HydroBASINS level must be 1-12, got {level}.')
        self.level = level
        self.region = region
        base = base_dir if base_dir is not None else os.environ.get('HYDROBASINS_DIR')
        if not base:
            raise ValueError('HydroBasins needs base_dir, or the HYDROBASINS_DIR environment variable.')
        self.base_dir = Path(base).expanduser()
        super().__init__(path=self._file_path())

    def __repr__(self):
        """
        Show the level and resolved path.

        Examples
        --------
        >>> repr(HydroBasins(level=2))

        """
        return f'HydroBasins(level={self.level}, path={self.path})'

    def _file_path(self) -> Path:
        """
        Return the ``hybas_{region}_lev{NN}_v1c.shp`` path, raising if it is missing.

        Examples
        --------
        >>> HydroBasins(level=2)._file_path()

        """
        path = self.base_dir / f'hybas_{self.region}_lev{self.level:02d}_v1c.shp'
        if not path.exists():
            raise FileNotFoundError(f'HydroBASINS shapefile not found: {path}')
        return path


# Lakes --------------------------------------------------------------

class Lakes(Vector):
    """
    Lake polygons -- a ``Vector`` whose ``plot`` fills the water bodies in the lake colour.

    Examples
    --------
    >>> Lakes(data=lakes_gdf).plot(ax=ax)

    """

    _PLOT = dict(facecolor=BASEMAP_STYLE_DEFAULT.lake, edgecolor='none', zorder=ZORDER['lakes'])


class HydroLakes(Lakes):
    """
    The HydroLAKES polygons, read filtered to the larger lakes of a view.

    Only lakes with ``Lake_area >= min_area`` (km2) within ``bbox`` are read, so the
    global ~1.4e6-feature file loads quickly.

    Parameters
    ----------
    path : str or Path
        The HydroLAKES ``.gdb`` (or any HydroLAKES-schema file).
    min_area : float or None
        Keep lakes with ``Lake_area >= min_area`` km2; None keeps all (slow).
    bbox : str or Bbox or geometry, optional
        Anything ``Bbox.from_any`` accepts; only lakes intersecting it are read.

    Examples
    --------
    >>> HydroLakes(path, min_area=50, bbox='fr').plot(ax=ax)

    """

    def __init__(self, path, min_area: float = 10.0, bbox=None) -> None:
        """
        Store the read filters; the lakes load lazily on first ``.data`` access.

        Examples
        --------
        >>> lakes = HydroLakes(path, min_area=100, bbox='eu')

        """
        super().__init__(path=path)
        self.min_area = min_area
        self._bbox = bbox

    @property
    def data(self) -> gpd.GeoDataFrame:
        """
        The filtered lake polygons, read once and cached.

        Examples
        --------
        >>> HydroLakes(path, bbox='fr').data.crs
        <Geographic 2D CRS: EPSG:4326>

        """
        if self._data is None:
            where = None if self.min_area is None else f'Lake_area >= {self.min_area}'
            self._data = gpd.read_file(self.path, where=where, bbox=Bbox.from_any(self._bbox).bounds)
            _log.info(f'{len(self._data)} lakes (area >= {self.min_area} km2)')
        return self._data

    @data.setter
    def data(self, value):
        self._data = value


# Streams ------------------------------------------------------------

class Streams(Vector):
    """
    A stream / river line network -- a ``Vector`` whose ``plot`` draws lines.

    Notes
    -----
    A thin base over ``Vector`` that only fixes line-appropriate plot defaults
    (a hairline in the basemap style's river colour); subclasses such as ``HydroRivers`` add
    dataset knowledge.

    Examples
    --------
    >>> Streams(data=rivers_gdf).plot(ax=ax, linewidth=0.6)

    """

    _PLOT = dict(color=BASEMAP_STYLE_DEFAULT.river, linewidth=0.4, zorder=ZORDER['streams'])

    @staticmethod
    def chaikin(coords, passes: int = 2) -> np.ndarray:
        """
        Round a polyline's corners by Chaikin's corner cutting, keeping its two end points.

        Each pass replaces every segment by points a quarter and three quarters along it, so a
        staircase traced on a raster grid becomes a curve within a quarter cell of it. The ends
        stay put, so reaches that met at a confluence still meet.

        Examples
        --------
        >>> Streams.chaikin(np.array([[0, 0], [1, 0], [1, 1]]), passes=1).tolist()
        [[0.0, 0.0], [0.75, 0.0], [1.0, 0.25], [1.0, 1.0]]

        """
        coords = np.asarray(coords, dtype=float)
        for _ in range(passes):
            if len(coords) < 3:
                break
            p, q      = coords[:-1], coords[1:]
            cut       = np.empty((2 * len(p), coords.shape[1]))
            cut[0::2] = 0.75 * p + 0.25 * q
            cut[1::2] = 0.25 * p + 0.75 * q
            coords    = np.vstack([coords[:1], cut[1:-1], coords[-1:]])
        return coords

    def on_land(self, water_file, classes=(1, 2)) -> 'Streams':
        """
        A copy with every stretch over sea or lake pixels cut out, each line split where it enters the water.

        A river network carries its flow through lakes and out across estuaries, as it must;
        drawn over a map whose water comes from a raster, those stretches are lines on open
        water. Rivers (class 3 of the Copernicus mask) are kept: a line along a wide river is
        the river. Each line is sampled every half pixel against the mask, so the cut is as
        sharp as the water's edge.

        Parameters
        ----------
        water_file : str or Path
            Water classes on a grid in the lines' CRS, as ``Copernicus.water_path``: 0 land,
            1 ocean, 2 lake, 3 river.
        classes : tuple of int
            The classes a line may not cross.

        Examples
        --------
        >>> HydroRivers.fetch('mount_fuji').on_land(Copernicus('mount_fuji').fetch().water_path)

        """
        out = copy.copy(self)
        if self.data.empty:
            return out
        with rasterio.open(water_file) as src:
            wet_grid = np.isin(src.read(1), classes)
            inverse  = ~src.transform
            step     = min(src.res) / 2
        single        = self.data.explode(index_parts=False).reset_index(drop=True)
        dense         = shapely.segmentize(single.geometry.values, max_segment_length=step)
        coords, owner = shapely.get_coordinates(dense, return_index=True)
        cols, rows    = inverse @ (coords[:, 0], coords[:, 1])
        rows, cols    = np.floor(rows).astype(int), np.floor(cols).astype(int)
        inside        = (rows >= 0) & (rows < wet_grid.shape[0]) & (cols >= 0) & (cols < wet_grid.shape[1])
        wet           = np.zeros(len(coords), dtype=bool)
        wet[inside]   = wet_grid[rows[inside], cols[inside]]
        # A run is consecutive vertices of one line, all dry or all wet; each dry run of two or
        # more vertices becomes a line of its own, carrying its parent's attributes.
        starts = np.flatnonzero(np.r_[True, (owner[1:] != owner[:-1]) | (wet[1:] != wet[:-1])])
        ends   = np.r_[starts[1:], len(coords)]
        keep   = [(a, b) for a, b in zip(starts, ends) if not wet[a] and b - a >= 2]
        pieces = single.iloc[[owner[a] for a, _ in keep]].copy()
        pieces['geometry'] = [LineString(coords[a:b]) for a, b in keep]
        out.data = pieces.reset_index(drop=True)
        _log.info(f'{len(single)} lines -> {len(out.data)} on land ({int(wet.sum())} of {len(wet)} vertices over water)')
        return out

    def plot(self, ax=None, width_by='UPLAND_SKM', width_range=(0.15, 1.2), **kwargs):
        """
        Draw the streams as lines, tapered by river size where the data has ``width_by``.

        Parameters
        ----------
        ax : matplotlib axes, optional
        width_by : str, optional
            A column (e.g. 'UPLAND_SKM' or 'ORD_STRA') to scale line width by, on a
            log scale between ``width_range``; lines of one width where the data has no such
            column. Tapering is what makes a dense, connected network read naturally --
            headwaters as hairlines, main stems bold -- rather than a sparse threshold that
            leaves branches dangling.
        width_range : tuple
            ``(min, max)`` line widths in points for the smallest and largest rivers.
        **kwargs
            Override the hairline defaults (``color``, ``linewidth``, ...).

        Examples
        --------
        >>> streams.plot(ax=ax)
        >>> streams.plot(ax=ax, color='steelblue', linewidth=0.8, width_by=None)

        """
        if self.data is None:
            raise ValueError('No data to plot.')
        if self.data.empty:                     # a dry island, or a box no river reaches
            _log.info('no streams to draw')
            return ax
        if width_by is not None and width_by in self.data and 'linewidth' not in {**self.plot_kwargs, **kwargs}:
            v = np.log10(np.asarray(self.data[width_by], dtype=float).clip(1.0))
            lo, hi = float(v.min()), float(v.max())
            kwargs['linewidth'] = width_range[0] if hi <= lo else np.interp(v, (lo, hi), width_range)
        return super().plot(ax, **kwargs)

    def smoothed(self, passes: int = 2) -> 'Streams':
        """
        A copy with every corner rounded by ``chaikin``: for lines traced on a coarse grid, such as HydroRIVERS' 15 arc seconds.

        Examples
        --------
        >>> HydroRivers(path, bbox='k2').smoothed()

        """
        def smooth(geometry):
            if isinstance(geometry, LineString):
                return LineString(self.chaikin(geometry.coords, passes))
            if isinstance(geometry, MultiLineString):
                return MultiLineString([self.chaikin(part.coords, passes) for part in geometry.geoms])
            return geometry
        out = copy.copy(self)
        out.data = self.data.assign(geometry=[smooth(g) for g in self.data.geometry])
        return out


class HydroRivers(Streams):
    """
    The HydroRIVERS network, read filtered to the major rivers of a view.

    Only reaches with upstream catchment area >= ``min_upland`` (km2) within
    ``bbox`` are read, via an attribute + spatial filter at read time, so the
    ~1e6-feature file loads in a moment. Upstream area is chosen over discharge
    because it grows monotonically downstream, so the kept network stays *connected*
    to the sea -- a discharge threshold instead severs low-flow main stems in arid
    regions and leaves tributaries dangling. The schema also carries ``DIS_AV_CMS``
    (mean discharge), ``ORD_FLOW`` (1-10, lower = larger) and ``ORD_STRA``.

    Parameters
    ----------
    path : str or Path
        The HydroRIVERS ``.gdb`` (or any HydroRIVERS-schema file); for any box without a
        local copy, ``HydroRivers.fetch(bbox)`` downloads it instead.
    min_upland : float or None
        Keep reaches with ``UPLAND_SKM >= min_upland``; None keeps all (slow).
    bbox : str or Bbox or geometry, optional
        Anything ``Bbox.from_any`` accepts (e.g. 'fr'); only rivers intersecting it
        are read.

    Examples
    --------
    >>> HydroRivers(path, min_upland=5000, bbox='fr').plot(ax=ax)

    """

    #: Each region's extent, (minx, miny, maxx, maxy), read from its shapefile header and
    #: rounded outwards. A box is looked up in every region it overlaps.
    REGIONS = {
        'af': ( -18.0, -34.8,  54.5, 37.4),     # Africa
        'ar': (-180.0,  51.2, -61.1, 83.3),     # North American Arctic
        'as': (  57.6,   1.2, 150.5, 56.0),     # Asia
        'au': (  95.1, -54.8, 180.0, 20.8),     # Australasia
        'eu': ( -24.5,  12.6,  69.6, 81.8),     # Europe and the Middle East
        'gr': ( -72.7,  59.8, -12.3, 83.6),     # Greenland
        'na': (-138.0,   5.5, -52.6, 62.7),     # North and Central America
        'sa': ( -91.7, -55.9, -34.7, 14.9),     # South America
        'si': (  59.0,  45.6, 180.0, 81.2),     # Siberia
    }
    URL = 'https://data.hydrosheds.org/file/HydroRIVERS/HydroRIVERS_v10_{region}_shp.zip'

    def __init__(self, path, min_upland: float = 1000.0, bbox=None) -> None:
        """
        Store the read filters; the network loads lazily on first ``.data`` access.

        Examples
        --------
        >>> rivers = HydroRivers(path, min_upland=20000, bbox='eu')

        """
        super().__init__(path=path)
        self.min_upland = min_upland
        self._bbox = bbox

    @property
    def data(self) -> gpd.GeoDataFrame:
        """
        The filtered river lines, read once and cached.

        Examples
        --------
        >>> HydroRivers(path, bbox='fr').data.crs
        <Geographic 2D CRS: EPSG:4326>

        """
        if self._data is None:
            where = None if self.min_upland is None else f'UPLAND_SKM >= {self.min_upland}'
            self._data = gpd.read_file(self.path, where=where, bbox=Bbox.from_any(self._bbox).bounds)
            _log.info(f'{len(self._data)} river reaches (upland >= {self.min_upland} km2)')
        return self._data

    @data.setter
    def data(self, value):
        self._data = value

    @classmethod
    def fetch(cls, bbox, min_upland: float = None, smooth: bool = True) -> 'HydroRivers':
        """
        The rivers of any box, from HydroRIVERS downloaded for its continent on first use and cached.

        HydroRIVERS v1.0 (Lehner & Grill 2013, Hydrological Processes 27(15), 2171-2186) comes
        as one zip per continent, 20-110 MB, downloaded by the user's own call into the user's
        cache; plotea includes none of it. A box is read straight from the zip, through its
        spatial index, in about a second. Its ``UPLAND_SKM`` is the true upstream area, even for
        a river entering the box from outside -- the Nile in its delta -- which streams
        extracted from the box's own relief cannot know. Cite it in work that uses it.

        Parameters
        ----------
        bbox : str or sequence or Bbox
            Anything ``Bbox.from_any`` accepts.
        min_upland : float, optional
            Keep reaches with at least this upstream area, km2; None scales it with the box
            (``min_upland_for``), so a country is not drawn as a hairball.
        smooth : bool
            Round the corners of the 15-arc-second grid the lines were traced on
            (``smoothed``), which show as stairs on a box a few tens of kilometres across.

        Examples
        --------
        >>> HydroRivers.fetch('nile_delta').plot(ax=ax, width_by='UPLAND_SKM')

        """
        bounds     = Bbox.from_any(bbox).bounds
        min_upland = cls.min_upland_for(bounds) if min_upland is None else min_upland
        parts      = []
        for region in cls.regions_for(bounds):
            archive = download(cls.URL.format(region=region), PATH.cache / 'hydrorivers' / f'HydroRIVERS_v10_{region}_shp.zip')
            inner   = f'/vsizip/{archive}/HydroRIVERS_v10_{region}_shp/HydroRIVERS_v10_{region}.shp'
            parts.append(gpd.read_file(inner, bbox=bounds, where=f'UPLAND_SKM >= {min_upland}', columns=['UPLAND_SKM']))
        if not parts:
            _log.warning(f'{bounds} is in no HydroRIVERS region: no streams')
        data   = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs) if parts else gpd.GeoDataFrame({'UPLAND_SKM': []}, geometry=[], crs='EPSG:4326')
        rivers = cls(None, min_upland=min_upland, bbox=bounds)
        rivers.data = data
        _log.info(f'{len(data)} river reaches of at least {min_upland:g} km2' + (f', up to {data.UPLAND_SKM.max():,.0f} km2' if len(data) else ''))
        return rivers.smoothed() if smooth and len(data) else rivers

    @staticmethod
    def min_upland_for(bbox, per_view: float = 5000.0, floor: float = 10.0) -> float:
        """
        The smallest upstream area worth drawing in a view: its area over ``per_view``, at least HydroRIVERS' 10 km2.

        Examples
        --------
        >>> HydroRivers.min_upland_for('k2')
        10.0
        >>> round(HydroRivers.min_upland_for((14, 49, 24, 55)))
        91

        """
        minx, miny, maxx, maxy = Bbox.from_any(bbox).bounds
        area = (maxx - minx) * 111.32 * math.cos(math.radians((miny + maxy) / 2)) * (maxy - miny) * 110.57
        return max(floor, area / per_view)

    @classmethod
    def regions_for(cls, bbox) -> list:
        """
        The HydroRIVERS regions whose extent overlaps the box.

        Examples
        --------
        >>> HydroRivers.regions_for('nile_delta')
        ['af', 'eu']

        """
        minx, miny, maxx, maxy = Bbox.from_any(bbox).bounds
        return [name for name, (x0, y0, x1, y1) in cls.REGIONS.items() if minx < x1 and maxx > x0 and miny < y1 and maxy > y0]
