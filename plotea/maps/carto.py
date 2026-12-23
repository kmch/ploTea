"""
The cartopy backend: the map axes every plotea map is drawn on (``MapAxes``, ``LonLatAxes``).

Notes
-----
A coordinate reference system (CRS) can be *geographic* or *projected*, and the
difference decides what the numbers you plot actually mean.

A **geographic** CRS (e.g. EPSG:4326) stores coordinates as **longitude and latitude in degrees**. A point is ``(17.65, 47.79)``.
On the other hand, a **projected** CRS (e.g. Lambert Azimuthal Equal-Area, or LAEA for short) stores coordinates 
as **x/y in metres**. The *same* point becomes ``(572366, -438535)`` -- about 572 km east and 439 km 
south of the LAEA centre at (10 E, 52 N).

Note, the degree ticks you see on a map are a separate graticule overlay drawn on top by ``ax.gridlines`` purely for the reader -- the coordinate *values* a
projected axes works in are still in metres, e.g. ``ax.get_xlim()`` on a projected map returns metres.

Consequence for plotting: a cartopy ``GeoAxes`` treats untransformed data as being
in its own projected (metre) coordinates. So ``ax.scatter(lon, lat)`` with lon/lat
*degrees* and no ``transform`` is read as "x metres, y metres" -- every point
collapses into an invisible speck near the projection origin. No error, no
warning: a silently wrong map. The fix is ``transform=ccrs.PlateCarree()``, which
tells cartopy "these numbers are lon/lat degrees; you reproject them to metres".

Note, ``PlateCarree`` is cartopy's stand-in for raw lon/lat because in PlateCarree
x = lon and y = lat literally.

``LonLatAxes`` flips that default: on it, untransformed data is *assumed* to be
lon/lat, so bare ``ax.scatter(lon, lat)`` and ``gdf.plot(ax=ax)`` land correctly on
any projection without a per-call ``transform=``. See the class for the mechanism
and for why three separate hooks are irreducible. An explicit ``transform=`` always
wins, so the fast idiom ``gdf.to_crs(ax.projection).plot(ax=ax,
transform=ax.projection)`` is unaffected.

The layers drawn on these axes -- Natural Earth land, sea, coastline and borders, and the
graticule -- are in ``plotea.maps.layers``.

"""
import cartopy.crs as ccrs
from cartopy.mpl.feature_artist import FeatureArtist
from cartopy.mpl.geoaxes import GeoAxes
from cartopy.mpl.gridliner import Gridliner
import functools
from matplotlib.image import AxesImage
import matplotlib.pyplot as plt
import numpy as np
from plotea.log import get_logger
from plotea.maps.rois import Bbox
from shapely.geometry import box as shapely_box

__all__ = ['LONLAT', 'LonLatAxes', 'MapAxes']

_log = get_logger(__name__)

# The lon/lat CRS that untransformed data is assumed to be in (see LonLatAxes).
LONLAT = ccrs.PlateCarree()

# Artists hook 1 must NOT stamp the lon/lat transform on:
# - FeatureArtist / Gridliner reproject from their own .crs; stamping double-transforms
#   and silently corrupts the basemap.
# - AxesImage from imshow: cartopy's decorated imshow already warps the array into the
#   axes projection and needs transData; stamping PlateCarree instead reads the projected
#   metres as degrees and the image lands off-map (invisible). imshow is handled by hook 2.
_SKIP = (FeatureArtist, Gridliner, AxesImage)

# The GeoAxes methods cartopy wraps to default transform -> self.projection (metres).
# Verified against cartopy 0.25.0; a change here is silent misplacement, so the
# canary test in tests/test_transform.py pins this exact set.
_TRANSFORM_METHODS = ('imshow', 'contour', 'contourf', 'scatter', 'annotate', 'hexbin', 'pcolormesh', 'pcolor', 'quiver', 'barbs', 'streamplot')


# MapAxes comes before LonLatAxes, out of alphabetical order, because LonLatAxes subclasses it.
class MapAxes(GeoAxes):
    """
    A cartopy GeoAxes that keeps a map's aspect fixed at 'equal'.

    Notes
    -----
    A projected map must render with equal x/y scaling or the projection is
    distorted. GeoPandas' ``plot`` defaults to ``aspect='auto'``, which for
    lon/lat data calls ``set_aspect(1 / cos(lat))`` -- roughly 1.7 at European
    latitudes -- and that silently squashes a map drawn on the axes. This subclass
    ignores such external attempts and holds the aspect at 'equal', so a bare
    ``gdf.plot(ax=ax)`` no longer needs ``aspect=None``. Verified: cartopy itself
    does not set a numeric aspect via ``set_extent``, so forcing 'equal' never
    fights the backend.

    The static methods here (``imshow_on``, ``points_per_pixel``, ``window_for``) take any
    axes, a plain one included, since a raster can be drawn off a map too.

    Examples
    --------
    >>> ax = MapAxes.add_to(plt.figure(), Crs.equal_earth())
    >>> type(ax).__name__
    'LonLatAxes'

    """

    @classmethod
    def add_to(cls, fig, crs: ccrs.CRS, spec=None, rect=None) -> 'LonLatAxes':
        """
        Add a map axes for ``crs`` to ``fig``: a subplot, a GridSpec cell, or an explicit rectangle.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
            Figure to add the axes to.
        crs : cartopy.crs.CRS
            The projection the map is drawn in.
        spec : matplotlib.gridspec.SubplotSpec, optional
            A GridSpec cell (e.g. ``fig.add_gridspec(1, 2)[0, 1]``) to place the axes
            in. When None (and ``rect`` is None) the axes fills the figure as a subplot.
        rect : sequence of float, optional
            An explicit ``[left, bottom, width, height]`` in figure fractions. Used by
            a layout to place equal-aspect panels exactly, so they align without the
            drift a GridSpec cell allows. Takes precedence over ``spec``.

        Returns
        -------
        LonLatAxes
            Always this subclass, whose aspect is locked to 'equal' and on which
            untransformed data is assumed to be lon/lat.

        Notes
        -----
        Uses ``add_subplot`` rather than ``add_axes`` with a tight rectangle: the
        default subplot margins reserve room around the map so the gridline labels,
        which cartopy draws just outside the map boundary, are not clipped at the
        figure edge -- and without relying on ``bbox_inches='tight'`` at save time.
        Passing ``spec`` is what lets several maps -- or maps and plain panels -- share
        one figure, e.g. a Europe overview beside a country zoom.

        Examples
        --------
        >>> ax = MapAxes.add_to(plt.figure(), Crs.equal_earth())
        >>> fig = plt.figure(); gs = fig.add_gridspec(1, 2)
        >>> ax_left  = MapAxes.add_to(fig, Crs.equal_earth(), spec=gs[0, 0])
        >>> ax_right = MapAxes.add_to(fig, Crs.laea_eu(), spec=gs[0, 1])

        """
        proj = _MapProjection(crs)
        if rect is not None:
            ax = fig.add_axes(rect, projection=proj)
        elif spec is None:
            ax = fig.add_subplot(1, 1, 1, projection=proj)
        else:
            ax = fig.add_subplot(spec, projection=proj)
        ax._fix_title_position()
        return ax

    def _fix_title_position(self, y: float = 1.02) -> 'MapAxes':
        """
        Place the title by hand, because automatic placement lands it at infinity here.

        Matplotlib positions a title just above whatever the x-axis occupies, asking the axis
        for its tight bounding box. A cartopy ``GeoAxes`` hides the ordinary x-axis, which then
        reports the *empty* bbox -- ``(inf, inf, -inf, -inf)`` -- so the title, and the two
        corner titles beside it, are parked at ``y=inf``.

        Two things follow, both of which looked like separate bugs. ``set_title`` appears to do
        nothing: the text is set, is visible, and is drawn infinitely far above the figure. And
        the axes' own tight bounding box comes back as ``nan``, which poisons the figure's --
        so ``bbox_inches='tight'``, which the notebook inline backend uses by default, crops
        the figure down to whatever else in it is finite. A map with a colorbar then displays
        as the colorbar alone.

        Giving the title an explicit ``y`` switches automatic placement off, which is enough
        for both.

        Examples
        --------
        >>> ax._fix_title_position().set_title('Aussois')

        """
        self.set_title('', y=y)
        return self

    @staticmethod
    def imshow_on(ax, data, extent, origin: str = 'upper', **kwargs):
        """
        Draw a 2D array over its lon/lat ``extent`` on a map axes, or on a plain one.

        Parameters
        ----------
        ax : LonLatAxes or matplotlib.axes.Axes, optional
            Axes to draw on; the current axes if None.
        data : array-like
            The 2D array (or RGBA) to display; a masked array shows nodata as transparent.
        extent : sequence of float
            ``(lon_min, lon_max, lat_min, lat_max)`` in degrees -- the array's bounds.
        origin : str
            'upper' (row 0 at the top, the usual raster convention) or 'lower'.
        **kwargs
            Passed to ``imshow`` (e.g. ``cmap``, ``alpha``, ``zorder``, ``vmin``). On a map,
            ``regrid_shape`` sets the size of the warped image: cartopy's default of 750
            pixels on the shorter side blurs a finer raster, and drops thin streams.

        Returns
        -------
        matplotlib.image.AxesImage

        Notes
        -----
        On a map, cartopy warps the lon/lat array onto the projection when it draws, nearest
        neighbour, onto ``regrid_shape``. On a ``LonLatAxes`` the lon/lat ``extent`` needs no
        ``transform``; on a stock projected ``GeoAxes`` pass ``transform=ccrs.PlateCarree()``.

        Examples
        --------
        >>> MapAxes.imshow_on(ax, dem, extent=(-10, 35, 35, 72), cmap='gray')

        """
        if ax is None:
            ax = plt.gca()
        if not isinstance(ax, GeoAxes):
            # Cartopy's own keyword, for how finely an image is warped onto the projection;
            # a plain axes draws the array as it is and has no use for it.
            kwargs.pop('regrid_shape', None)
        return ax.imshow(data, extent=extent, origin=origin, **kwargs)

    @staticmethod
    def points_per_pixel(ax, extent, shape) -> float:
        """
        How many points of the figure one row of a raster window takes up on ``ax``.

        What turns a line width in points into one in pixels, so a raster stream is drawn as
        wide as a vector line of the same width would be. Read off the axes' drawn height
        and the share of it the window's latitude span covers.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
        extent : tuple of float
            The window's ``(xmin, xmax, ymin, ymax)``, in lon/lat on a map.
        shape : tuple of int
            The window's ``(rows, cols)``.

        Examples
        --------
        >>> MapAxes.points_per_pixel(ax, window.plotea.extent, window.shape)

        """
        ax.apply_aspect()                       # the drawn box of a fixed-aspect axes, not the cell it was given
        height_pt = ax.get_position().height * ax.figure.get_figheight() * 72
        if isinstance(ax, GeoAxes):
            view = MapAxes.visible_bbox(ax).extent
            span = view[3] - view[2]
        else:
            span = abs(ax.get_ylim()[1] - ax.get_ylim()[0])
        rows_shown = shape[0] * span / (extent[3] - extent[2])
        return height_pt / rows_shown

    def set_aspect(self, aspect, *args, **kwargs):
        """
        Force 'equal', ignoring the requested aspect so overlays cannot squash the map.

        Examples
        --------
        >>> ax.set_aspect(1.7)      # no-op; the map stays 'equal'

        """
        return super().set_aspect('equal', *args, **kwargs)

    def visible_bbox(self, samples: int = 201) -> Bbox:
        """
        The lon/lat ``Bbox`` actually shown in this projected map axes.

        A map panel is a rectangle in *projected* (metre) space, which back-projects to a
        *curved* lon/lat region reaching well beyond the lon/lat view box -- e.g. an
        Equal-Earth/LAEA Europe panel shows land far east and, in its corners, Iceland
        and Greenland. Reading rivers, a DEM, etc. to this box (instead of the view box)
        lets them fill the panel; the axes then clips them exactly at the frame, so
        nothing looks cut off mid-map.

        Works on any cartopy ``GeoAxes`` called as ``MapAxes.visible_bbox(ax)``.

        Parameters
        ----------
        samples : int
            Points per side of the frame that are projected back to lon/lat.

        Returns
        -------
        Bbox
            The lon/lat bounding box of the visible rectangle (EPSG:4326).

        Notes
        -----
        A straight edge of the projected frame bows across the parallels and meridians, so
        its lon/lat extreme often lies between the corners: the top edge of a Lambert
        azimuthal equal-area panel of northern France reaches 51.20 N midway along it but
        51.08 N at its corners. The box therefore bounds ``samples`` points along every side,
        together with ``project_geometry`` of the frame, and is never smaller than either.

        Examples
        --------
        >>> HydroRivers(path, bbox=ax.visible_bbox()).plot(ax=ax)   # rivers fill the panel

        """
        x0, x1 = self.get_xlim()
        y0, y1 = self.get_ylim()
        lonmin, latmin, lonmax, latmax = LONLAT.project_geometry(shapely_box(x0, y0, x1, y1), self.projection).bounds
        step   = np.linspace(0.0, 1.0, samples)
        xs     = np.concatenate([x0 + (x1 - x0) * step, np.full(samples, x1), x1 - (x1 - x0) * step, np.full(samples, x0)])
        ys     = np.concatenate([np.full(samples, y0), y0 + (y1 - y0) * step, np.full(samples, y1), y1 - (y1 - y0) * step])
        points = LONLAT.transform_points(self.projection, xs, ys)[:, :2]
        points = points[np.isfinite(points).all(axis=1)]
        if len(points):
            lonmin, latmin = min(lonmin, points[:, 0].min()), min(latmin, points[:, 1].min())
            lonmax, latmax = max(lonmax, points[:, 0].max()), max(latmax, points[:, 1].max())
        return Bbox([float(lonmin), float(latmin), float(lonmax), float(latmax)], target_crs=4326)

    @staticmethod
    def window_for(ax, bbox=None):
        """
        The window to read for drawing onto ``ax``: ``bbox`` if given, else what the map shows, else everything (None).

        Examples
        --------
        >>> raster.read_window(MapAxes.window_for(ax))

        """
        if bbox is not None:
            return bbox
        return MapAxes.visible_bbox(ax) if isinstance(ax, GeoAxes) else None


class LonLatAxes(MapAxes):
    """
    A map axes on which untransformed data is assumed to be lon/lat degrees.

    On a stock cartopy ``GeoAxes`` a plotting call with no ``transform`` is read in
    the axes' own projected (metre) coordinates, so ``ax.scatter(lon, lat)`` with
    degrees is silently misplaced. ``LonLatAxes`` flips that default to
    ``PlateCarree`` (raw lon/lat), so ``ax.scatter(lon, lat)`` and bare
    ``gdf.plot(ax=ax)`` land correctly on any projection. See the module docstring
    for the degrees-vs-metres explanation.

    Notes
    -----
    Three disjoint hooks are needed because there is no single choke point:

    1. ``_set_artist_props`` -- the collection/patch/line path (geopandas lines and
       polygons via ``add_collection``, a ``Rectangle`` via ``add_patch``). These
       artists are not decorated by cartopy; matplotlib would stamp ``transData``
       (metres), so we stamp lon/lat instead when no transform is set.
    2. cartopy's decorated methods (``_TRANSFORM_METHODS``) -- points via
       ``scatter`` and rasters via ``pcolormesh`` reach the axes already
       transform-set, so hook 1 is blind to them; we inject the default before
       cartopy reads it.
    3. ``text`` -- matplotlib's ``text`` sets ``transform=transData`` *explicitly*,
       so ``is_transform_set()`` is already True and hook 1 cannot see it.

    ``_SKIP`` protects cartopy's own ``FeatureArtist`` and ``Gridliner`` (the
    basemap and graticule), which reproject from their own CRS internally.
    An explicit ``transform=`` always wins; set the class attribute
    ``data_crs = None`` (via a subclass) to fall back to stock cartopy behaviour.

    Examples
    --------
    >>> ax = MapAxes.add_to(plt.figure(), Crs.laea_eu())
    >>> type(ax).__name__
    'LonLatAxes'
    >>> _ = ax.scatter([17.65], [47.79])            # lon/lat, no transform needed

    """

    data_crs = LONLAT

    @staticmethod
    def _lonlat_method(name):
        """
        Build an override of a cartopy-decorated method that defaults its transform to lon/lat (hook 2).

        Examples
        --------
        >>> LonLatAxes.scatter = LonLatAxes._lonlat_method('scatter')

        """
        parent = getattr(GeoAxes, name)

        @functools.wraps(parent)
        def method(self, *args, **kwargs):
            if self.data_crs is not None and kwargs.get('transform', None) is None:
                kwargs['transform'] = self.data_crs
            return parent(self, *args, **kwargs)

        return method

    def _set_artist_props(self, a):
        """
        Stamp the lon/lat transform on an untransformed non-cartopy artist (hook 1).

        Examples
        --------
        >>> # called by add_collection / add_patch / add_line, not directly

        """
        if self.data_crs is not None and not isinstance(a, _SKIP) and not a.is_transform_set():
            a.set_transform(self.data_crs)
        super()._set_artist_props(a)

    def text(self, *args, **kwargs):
        """
        Default ``text`` to lon/lat coordinates (hook 3).

        Examples
        --------
        >>> _ = ax.text(17.65, 47.79, 'Bratislava')     # placed by lon/lat

        """
        if self.data_crs is not None and 'transform' not in kwargs:
            kwargs['transform'] = self.data_crs
        return super().text(*args, **kwargs)


for _name in _TRANSFORM_METHODS:
    setattr(LonLatAxes, _name, LonLatAxes._lonlat_method(_name))


class _MapProjection:
    """
    Adapter so ``add_subplot(projection=...)`` builds a ``LonLatAxes`` for a given CRS.

    Notes
    -----
    matplotlib calls ``_as_mpl_axes`` on any non-string projection to learn which
    axes class and kwargs to use; this returns ``LonLatAxes`` instead of the stock
    ``GeoAxes`` cartopy's CRS would give.

    Examples
    --------
    >>> ax = plt.figure().add_subplot(projection=_MapProjection(Crs.equal_earth()))

    """

    def __init__(self, crs: ccrs.CRS) -> None:
        self.crs = crs

    def _as_mpl_axes(self):
        """
        Return ``(LonLatAxes, kwargs)`` for matplotlib's projection machinery.

        Examples
        --------
        >>> _MapProjection(Crs.equal_earth())._as_mpl_axes()[0].__name__
        'LonLatAxes'

        """
        return LonLatAxes, {'projection': self.crs}
