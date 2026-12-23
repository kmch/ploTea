"""
The map layers that need no data of yours: Natural Earth land, sea, coastline and borders, and the graticule.

Each layer is a plain dataclass with ``plot(ax)``, the same as every other layer -- relief and
stream rasters (``plotea.maps.raster_layers``), rivers and lakes (``plotea.maps.vector``), the
scale bar (``plotea.generic.scalebar``). ``BaseMap`` builds them from its keywords; any of them
can be drawn on a map afterwards, ``Borders().plot(ax)``, or passed in ``BaseMap(layers=[...])``.
Their colours and line widths default to ``BASEMAP_STYLE_DEFAULT`` and their drawing order to
``ZORDER``.

Notes
-----
``resolution='50m'`` is the default, not cartopy's ``'110m'``: the 50m land, ocean, coastline
and border layers are cached locally and render offline, whereas the 110m ocean and coastline
may be absent and would trigger a download. ``BaseMap`` asks for '10m' on a regional view.

The land, ocean, coastline and border features are all Natural Earth vector data, which
cartopy does not bundle -- it downloads each shapefile the first time it is needed and reuses
it thereafter. The cache lives under ``~/.local/share/cartopy/shapefiles/natural_earth/``,
split by theme: ``physical/`` holds ``ne_<res>_land``, ``ne_<res>_ocean`` and
``ne_<res>_coastline``; ``cultural/`` holds the country borders as
``ne_<res>_admin_0_boundary_lines_land``. So the first ever draw at a given resolution reaches
the network; every draw after that is offline. To warm the cache up front -- e.g. on a fresh
machine or in CI -- run ``cartopy_feature_download physical cultural``.

"""
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
from dataclasses import dataclass
import geopandas as gpd
import matplotlib.ticker as mticker
from plotea.maps.basemap_styles import BASEMAP_STYLE_DEFAULT, ZORDER
from plotea.maps.carto import MapAxes
from shapely.geometry import box as shapely_box

__all__ = ['Borders', 'Coastline', 'Graticules', 'Land', 'Ocean']

WHOLE_WORLD_DEGREES = 359.0              # a view this wide in longitude is drawn as the whole world


@dataclass
class Borders:
    """
    Country borders from Natural Earth (``admin_0_boundary_lines_land``), dash-dot by default.

    Parameters
    ----------
    resolution : str
        '10m', '50m' or '110m'.
    color : str
    width : float
        Line width in points.
    linestyle : str
        Matplotlib line style: dash-dot, so a border never reads as a river or a coast.
    zorder : float

    Examples
    --------
    >>> Borders().plot(ax)
    >>> Borders(resolution='10m', color='black', width=0.3).plot(ax)

    """

    resolution : str   = '50m'
    color      : str   = BASEMAP_STYLE_DEFAULT.border
    width      : float = BASEMAP_STYLE_DEFAULT.border_width
    linestyle  : str   = BASEMAP_STYLE_DEFAULT.border_linestyle
    zorder     : float = ZORDER['borders']

    def __repr__(self):
        return f'Borders(resolution={self.resolution!r})'

    def plot(self, ax):
        """
        Draw the borders on ``ax`` and return cartopy's feature artist.

        Examples
        --------
        >>> Borders().plot(ax)

        """
        return ax.add_feature(cfeature.BORDERS.with_scale(self.resolution), edgecolor=self.color, linewidth=self.width, linestyle=self.linestyle, zorder=self.zorder)


@dataclass
class Coastline:
    """
    The Natural Earth coastline.

    Off under fetched relief, whose own water mask draws the coast at the relief's resolution.

    Parameters
    ----------
    resolution : str
        '10m', '50m' or '110m'.
    color : str
    width : float
        Line width in points.
    zorder : float

    Examples
    --------
    >>> Coastline(resolution='10m').plot(ax)

    """

    resolution : str   = '50m'
    color      : str   = BASEMAP_STYLE_DEFAULT.coastline
    width      : float = BASEMAP_STYLE_DEFAULT.coastline_width
    zorder     : float = ZORDER['coastline']

    def __repr__(self):
        return f'Coastline(resolution={self.resolution!r})'

    def plot(self, ax):
        """
        Draw the coastline on ``ax`` and return cartopy's feature artist.

        Examples
        --------
        >>> Coastline().plot(ax)

        """
        return ax.add_feature(cfeature.COASTLINE.with_scale(self.resolution), edgecolor=self.color, linewidth=self.width, zorder=self.zorder)


@dataclass
class Graticules:
    """
    Lines of latitude and longitude, labelled on the left and bottom edges.

    Parameters
    ----------
    step : float, optional
        Degrees between lines; cartopy's choice if None. ``BaseMap`` passes
        ``Graticules.step_for(extent)``.
    labels : bool
        Label the lines on the left and bottom edges.
    inward : bool
        Put the labels inside the frame, so on abutting layout panels they do not stick
        out and collide with the neighbour.
    color : str
    width : float
        Line width in points.
    zorder : float

    Examples
    --------
    >>> Graticules(step=0.5).plot(ax)

    """

    step   : float = None
    labels : bool  = True
    inward : bool  = False
    color  : str   = BASEMAP_STYLE_DEFAULT.graticule
    width  : float = BASEMAP_STYLE_DEFAULT.graticule_width
    zorder : float = ZORDER['graticules']

    def __repr__(self):
        return f'Graticules(step={self.step}, labels={self.labels})'

    def plot(self, ax):
        """
        Draw the graticule on ``ax`` and return cartopy's gridliner.

        Examples
        --------
        >>> Graticules(step=1).plot(ax)

        """
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=self.labels, linewidth=self.width, color=self.color, alpha=0.6, linestyle='--')
        gl.set_zorder(self.zorder)
        if self.step is not None:
            gl.xlocator = mticker.MultipleLocator(self.step)
            gl.ylocator = mticker.MultipleLocator(self.step)
        if self.labels:
            gl.top_labels   = False
            gl.right_labels = False
            if self.inward:
                # Negative padding pulls the labels inside the frame.
                gl.xpadding     = -12
                gl.ypadding     = -12
                gl.xlabel_style = {'va': 'top', 'color': self.color}
                gl.ylabel_style = {'ha': 'left', 'color': self.color}
        return gl

    @staticmethod
    def step_for(extent, lines: int = 6) -> float:
        """
        A round graticule spacing giving at most about ``lines`` of them across the longer side.

        A fixed step cannot serve both ends of the range: 10 degrees draws nothing at all on
        a 0.3-degree region and a solid mesh on a hemisphere. Cartopy's own choice adapts but
        is not round -- 0.15 degrees on Beskid Maly -- so the step is picked from round numbers
        and the labels stay readable: 0.2 rather than 0.15. The longer side sets it, so a wide
        view -- a fjord 2.9 degrees long and 0.8 high -- does not crowd its longitude labels.

        Parameters
        ----------
        extent : tuple of float
            ``(xmin, xmax, ymin, ymax)``.
        lines : int
            Roughly how many lines to aim for.

        Examples
        --------
        >>> Graticules.step_for((-10, 30, 35, 72))
        10
        >>> Graticules.step_for((6.5, 7.1, 45.1, 45.4))
        0.1

        """
        span   = max(extent[1] - extent[0], extent[3] - extent[2])
        wanted = span / lines
        rounds = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 20, 30]
        return next((step for step in rounds if step >= wanted), rounds[-1])


@dataclass
class Land:
    """
    The Natural Earth land, filled; cut to the view before it is projected.

    Parameters
    ----------
    resolution : str
        '10m', '50m' or '110m'.
    color : str
    zorder : float

    Notes
    -----
    Cartopy's own feature projects every polygon that touches the view whole, and the land
    and ocean layers are a few polygons covering the globe: at 10 m, projecting the ocean for
    a map of Sardinia took over two minutes. Cutting each polygon to the view first leaves
    only what is drawn to project. The cut is also what makes the projection safe, since a
    global polygon reprojected onto a regional azimuthal map degenerates into a shape that
    floods the panel. A whole-world view draws cartopy's feature as it is.

    Examples
    --------
    >>> Land(resolution='10m', color='#d9d9d9').plot(ax)

    """

    resolution : str   = '50m'
    color      : str   = BASEMAP_STYLE_DEFAULT.land
    zorder     : float = ZORDER['land']

    def __repr__(self):
        return f'Land(resolution={self.resolution!r})'

    @staticmethod
    def fill(ax, name: str, resolution: str, **kwargs) -> None:
        """
        Fill a Natural Earth physical layer ('land', 'ocean') on ``ax``: cut to the view, or whole for the whole world.

        Examples
        --------
        >>> Land.fill(ax, 'ocean', '10m', facecolor='#cfe1f2', zorder=0)

        """
        view = MapAxes.visible_bbox(ax).bounds
        if view[2] - view[0] >= WHOLE_WORLD_DEGREES:
            feature = cfeature.LAND if name == 'land' else cfeature.OCEAN
            ax.add_feature(feature.with_scale(resolution), **kwargs)
            return
        path     = shpreader.natural_earth(resolution=resolution, category='physical', name=name)
        polygons = gpd.clip(gpd.read_file(path, bbox=view), shapely_box(*view))
        if len(polygons):
            polygons.to_crs(ax.projection).plot(ax=ax, transform=ax.projection, **{'edgecolor': 'none', **kwargs})

    def plot(self, ax) -> None:
        """
        Fill the land on ``ax``.

        Examples
        --------
        >>> Land().plot(ax)

        """
        self.fill(ax, 'land', self.resolution, facecolor=self.color, zorder=self.zorder)


@dataclass
class Ocean:
    """
    The Natural Earth ocean, filled; cut to the view before it is projected (see ``Land``).

    Drawn above shaded relief (``zorder=1``), it restores the sea where a hydrologically
    conditioned DEM leaves estuaries and tidal reaches as low land, so rivers flow into water
    rather than ending on grey ground.

    Parameters
    ----------
    resolution : str
        '10m', '50m' or '110m'.
    color : str
    zorder : float

    Examples
    --------
    >>> Ocean().plot(ax)
    >>> Ocean(resolution='10m', zorder=1).plot(ax)        # over a DEM hillshade

    """

    resolution : str   = '50m'
    color      : str   = BASEMAP_STYLE_DEFAULT.ocean
    zorder     : float = ZORDER['ocean']

    def __repr__(self):
        return f'Ocean(resolution={self.resolution!r})'

    def plot(self, ax) -> None:
        """
        Fill the ocean on ``ax``.

        Examples
        --------
        >>> Ocean().plot(ax)

        """
        Land.fill(ax, 'ocean', self.resolution, facecolor=self.color, zorder=self.zorder)
