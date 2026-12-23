"""
Regions of interest: the ``Bbox`` type, and the named boxes a string argument can point to.

Notes
-----
Each ``ROIS`` entry is ``(minx, miny, maxx, maxy)`` in lon/lat degrees (EPSG:4326), i.e.
``(lon_min, lat_min, lon_max, lat_max)``. ``Bbox.from_any`` and ``Bbox.from_name`` turn a key
of this table into a ``Bbox``, which is how ``BaseMap(bbox='eu')`` works.

"""
import cartopy.crs as ccrs
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from plotea.log import get_logger
from shapely.geometry import box as shapely_box

__all__ = ['Bbox', 'ROIS']

_log = get_logger(__name__)


# (minx, miny, maxx, maxy) = (lon_min, lat_min, lon_max, lat_max) in degrees.
ROIS = {
    'eu'          : (-10.000, 35.000, 30.000, 72.000),
    'eu_wide'     : (-15.000, 35.000, 35.000, 72.000),

    # Country-level ROIs (mainland only)
    'pl'          : (12.128, 47.020, 26.105, 56.838),   # Poland + 2 deg padding
    'uk'          : (-10.390, 50.021, 1.746, 60.831),   # UK + Ireland
    'fr_corsica'  : (-4.762, 41.384, 9.556, 51.097),    # France (mainland + Corsica!)

    # Zoom-ins
    'fr'          : (-3.5, 42.5, 8.5, 50),              # France (without Corsica)
    'iberia'      : (-9, 36.5, 0, 43.75),               # Spain + Portugal (mainland)
    'gb'          : (-6, 50.5, 1.5, 56),                # Great Britain (with a bit of Ireland)
    'it_north'    : (8.5, 44, 12.5, 46),                    # Italy (North)
    'fi'          : (22, 60, 30, 66),                   # without northernmost tip
    'lv_lt'       : (21, 54, 26, 58),                   # Latvia + Lithuania
    'pl_cz'       : (15, 48, 23, 54),                   # Poland + Czechia + Slovakia

    # Estonia
    'ee'          : (21.764, 57.509, 28.208, 59.822),
    'ee_parnu'    : (24.491, 57.973, 25.958, 59.1308),

    # Sub-national zoom windows
    'greater_london' : (-0.600, 51.250,  0.240, 51.720),   # east edge set so the Thames reaches the frame (its HydroRIVERS mouth is ~0.32 E)
    'poland_central' : (18.500, 51.200, 21.700, 52.900),   # Łódź -- Warsaw
    'po_valley'      : ( 7.500, 44.600, 12.600, 46.000),

    # Ranges across borders
    'alps'           : ( 5.000, 43.500, 16.500, 48.500),   # the Alpine arc, Nice to Vienna
    'balkans'        : (18.000, 41.000, 29.500, 48.000),   # the lower Danube and its basin, Belgrade to the delta
    'italy_south'    : (12.000, 36.000, 18.500, 41.500),   # the mezzogiorno with Sicily
    'tyrol'          : (10.500, 46.600, 12.500, 47.600),   # Innsbruck -- Bolzano, the high Alps

    # Small regions
    'beskid_maly'    : (18.700, 49.300, 19.750, 50.100),   # Beskid Maly, the Sola from the Slovak border to the Vistula
    'sardinia'       : ( 8.100, 38.850,  9.850, 41.300),   # the whole island

    # The example regions: included with their relief, water and lakes (plotea.example_datasets)
    'ganges_brahmaputra_delta' : (  88.000,  21.500,  91.500,  24.500),   # Kolkata to the Meghna mouth, Dhaka and the Sundarbans
    'grand_canyon'             : (-112.700,  35.950, -111.550,  36.600),   # Marble Canyon to the Grand Canyon village
    'k2'                       : (  76.420,  35.810,  76.610,  35.950),   # K2 and its glaciers, the Pakistan-China border over the summit
    'mississippi_delta'        : ( -90.500,  28.850, -88.750,  30.400),   # New Orleans, Lake Pontchartrain, the bird's-foot delta
    'mount_fuji'               : ( 138.400,  35.050, 139.050,  35.600),   # Fuji, the Five Lakes and Suruga Bay
    'nile_delta'               : (  29.800,  29.850,  32.600,  31.650),   # Cairo to the sea, the Suez Canal on the east edge
    'uluru'                    : ( 130.990, -25.375, 131.085, -25.315),   # the rock itself
}


class Bbox:
    """
    A padded bounding box derived from a polygon geometry or raw bounds.

    Parameters
    ----------
    geometry : GeoDataFrame or GeoSeries or list
        Input geometry, or a ``[minx, miny, maxx, maxy]`` bounds sequence, to
        derive the box from.
    target_crs : str or int or CRS, optional
        Reproject the geometry to this CRS before computing bounds. When None, the
        geometry's own CRS is kept (or, for a raw bounds sequence, left unset).
    pad : float
        Fractional padding added to each side (0.1 = 10% of width/height).

    Notes
    -----
    In the ``BaseMap`` flow a ``Bbox`` is the *view*: its ``extent`` -- in lon/lat
    degrees, ordered the way cartopy's ``set_extent`` wants -- is what crops the
    map, or None for the whole world. You rarely build one directly; ``BaseMap``
    calls ``Bbox.from_any``, which accepts a name (a key of ``ROIS``), a raw box, a
    geometry, an existing ``Bbox`` or None/'world', and always returns a ``Bbox`` --
    the whole world being a ``Bbox.world()`` in the unbounded state.

    Examples
    --------
    >>> bbox = Bbox([-10, 35, 35, 72], target_crs=4326, pad=0.1)
    >>> bbox.extent          # (xmin, xmax, ymin, ymax) in lon/lat degrees
    >>> bbox.plot()

    """

    def __init__(self, geometry=None, target_crs=None, pad: float = 0.0) -> None:
        """
        Build the box, or leave it empty when ``geometry`` is None.

        Examples
        --------
        >>> bbox = Bbox([-10, 35, 35, 72], target_crs=4326)

        """
        self.bbox = None
        self.is_world = False
        if geometry is not None:
            self._build(geometry, target_crs=target_crs, pad=pad)

    def __repr__(self):
        """
        The box's identity is the ground it covers, so show that rather than an address.

        Examples
        --------
        >>> Bbox.from_any('eu')
        Bbox(west=-10.00, east=30.00, south=35.00, north=72.00)

        """
        if self.is_world:
            return 'Bbox(world)'
        if self.bbox is None:
            return 'Bbox(empty)'
        west, east, south, north = self.extent
        return (f'Bbox(west={west:.2f}, east={east:.2f}, '
                f'south={south:.2f}, north={north:.2f})')

    @property
    def bounds(self):
        """
        The box as ``(minx, miny, maxx, maxy)`` in lon/lat degrees, as GeoPandas and rasterio read it, or None for the whole world.

        Examples
        --------
        >>> Bbox.from_any('k2').bounds
        (76.42, 35.81, 76.61, 35.95)

        """
        extent = self.extent
        return None if extent is None else (extent[0], extent[2], extent[1], extent[3])

    @property
    def extent(self):
        """
        The box as ``(xmin, xmax, ymin, ymax)`` in lon/lat degrees, or None for the whole world.

        Notes
        -----
        None -- the whole-world signal ``cartopy``'s ``set_global`` wants -- is
        returned for a ``Bbox.world()``. Otherwise the box is reprojected to lon/lat
        when it carries a CRS (a box with no CRS is assumed lon/lat already), and the
        order matches ``set_extent`` (x first, then y), not GeoPandas' ``total_bounds``
        (which interleaves them).

        Examples
        --------
        >>> Bbox([-10, 35, 35, 72], target_crs=4326).extent
        (-10.0, 35.0, 35.0, 72.0)
        >>> Bbox.world().extent is None
        True

        """
        if self.is_world:
            return None
        if self.bbox is None:
            raise ValueError('Bbox not built yet.')
        gs = self.bbox
        if gs.crs is not None:
            gs = gs.to_crs('EPSG:4326')
        minx, miny, maxx, maxy = gs.total_bounds
        return (float(minx), float(maxx), float(miny), float(maxy))

    def _build(self, geometry, target_crs, pad: float) -> None:
        """
        Derive, reproject and pad the box, storing it as a one-box GeoSeries.

        Examples
        --------
        >>> b = Bbox(); b._build([0, 0, 10, 10], target_crs=4326, pad=0.1)

        """
        if isinstance(geometry, (list, tuple, np.ndarray)) and len(geometry) == 4:
            bounds = [float(x) for x in geometry]
            crs = target_crs
        else:
            geoseries = geometry.geometry if isinstance(geometry, gpd.GeoDataFrame) else geometry
            if target_crs is not None:
                geoseries = geoseries.to_crs(target_crs)
            crs = geoseries.crs
            bounds = list(geoseries.total_bounds)  # [minx, miny, maxx, maxy]

        w, h = bounds[2] - bounds[0], bounds[3] - bounds[1]
        padded = [bounds[0] - w * pad, bounds[1] - h * pad, bounds[2] + w * pad, bounds[3] + h * pad]
        self.bbox = gpd.GeoSeries([shapely_box(*padded)], crs=crs)

    @classmethod
    def from_any(cls, bbox) -> 'Bbox':
        """
        Coerce a name, a raw box, a geometry, an existing ``Bbox`` or None/'world' into a ``Bbox``.

        This is the single entry point ``BaseMap`` uses to normalise its ``bbox``
        argument; it always returns a ``Bbox`` (the whole world is a ``Bbox`` in the
        unbounded state, not ``None``).

        Parameters
        ----------
        bbox : str or list or GeoDataFrame or GeoSeries or Bbox or None
            A key of ``ROIS``; the name 'world' or None for the whole world; a
            ``[minx, miny, maxx, maxy]`` box; a geometry; or an existing ``Bbox``
            (returned unchanged).

        Returns
        -------
        Bbox

        Examples
        --------
        >>> Bbox.from_any('eu').extent
        (-10.0, 35.0, 35.0, 72.0)
        >>> Bbox.from_any(None).is_world
        True
        >>> Bbox.from_any('world').is_world
        True

        """
        if bbox is None:
            return cls.world()
        if isinstance(bbox, Bbox):
            return bbox
        if isinstance(bbox, str):
            return cls.world() if bbox == 'world' else cls.from_name(bbox)
        return cls(bbox)

    @classmethod
    def from_name(cls, name: str, pad: float = 0.0) -> 'Bbox':
        """
        Build a ``Bbox`` from a named region of interest in ``ROIS``.

        Parameters
        ----------
        name : str
            A key of ``ROIS`` (e.g. 'eu', 'pl').
        pad : float
            Fractional padding added to each side.

        Returns
        -------
        Bbox

        Raises
        ------
        KeyError
            If ``name`` is not a known region.

        Examples
        --------
        >>> Bbox.from_name('eu').extent
        (-10.0, 35.0, 35.0, 72.0)

        """
        try:
            bounds = ROIS[name]
        except KeyError:
            known = ', '.join(sorted(ROIS))
            raise KeyError(f'unknown bbox {name!r}; known bboxes: {known}') from None
        return cls(list(bounds), target_crs=4326, pad=pad)

    def plot(self, ax=None, edgecolor='red', linestyle='-', facecolor='none', zoom_in: bool = False, zoom_pad: float = 0.05, **kwargs):
        """
        Draw the box outline, optionally zooming the axes to it.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. Defaults to the current axes.
        edgecolor : str
            Outline colour.
        linestyle : str
            Outline style, e.g. '-', '--', '-.', ':'.
        facecolor : str
            Fill colour; 'none' leaves the box unfilled.
        zoom_in : bool
            Zoom the axes to the box.
        zoom_pad : float
            Fraction of width/height added around the box when zooming.
        **kwargs
            Passed to the underlying GeoSeries plot. On a plotea ``LonLatAxes`` the
            box (lon/lat degrees) needs no ``transform``; it lands correctly as-is.

        Returns
        -------
        matplotlib.axes.Axes

        Examples
        --------
        >>> ax = Bbox([-10, 35, 35, 72], target_crs=4326).plot(zoom_in=True)

        """
        if self.bbox is None:
            raise ValueError('Bbox not built yet.')
        if ax is None:
            ax = plt.gca()
        self.bbox.plot(ax=ax, edgecolor=edgecolor, linestyle=linestyle, facecolor=facecolor, **kwargs)

        if zoom_in:
            minx, miny, maxx, maxy = self.bbox.total_bounds
            w, h = maxx - minx, maxy - miny
            ax.set_xlim(minx - w * zoom_pad, maxx + w * zoom_pad)
            ax.set_ylim(miny - h * zoom_pad, maxy + h * zoom_pad)
        return ax

    def projected_aspect(self, crs) -> float:
        """
        The width/height ratio of the box once projected into ``crs``.

        This is what a layout needs to size panels: a map axes is locked to equal
        scaling, so its on-screen height is set by this ratio, not by the cell it sits
        in. The lon/lat box is projected with ``project_geometry`` -- the exact call
        cartopy's ``set_extent`` uses -- so the aspect matches the rendered axes to
        machine precision and equal-aspect panels tile without shrinking out of line.

        Examples
        --------
        >>> Bbox.from_any('fr_corsica').projected_aspect(Crs.laea_eu())   # France, ~1.0

        """
        lon0, lon1, lat0, lat1 = self.extent
        minx, miny, maxx, maxy = crs.project_geometry(shapely_box(lon0, lat0, lon1, lat1), ccrs.PlateCarree()).bounds
        return float((maxx - minx) / (maxy - miny))

    @classmethod
    def world(cls) -> 'Bbox':
        """
        The whole-world view: an unbounded ``Bbox`` whose ``extent`` is None.

        Notes
        -----
        A ``None`` extent is the signal ``BaseMap``/cartopy read as "draw the whole
        globe" (``set_global``), so the world is a first-class ``Bbox`` state rather
        than a ``None`` special case threaded through the call sites.

        Examples
        --------
        >>> Bbox.world().extent is None
        True

        """
        box = cls()
        box.is_world = True
        return box
