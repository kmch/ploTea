"""
``BaseMap`` -- the entry point for a map. Start here.

One line draws a basemap of any region: shaded relief, the sea, lakes and wide rivers, streams
widening downstream, country borders, graticule and a scale bar, in a Lambert azimuthal
equal-area projection centred on the view. The relief and the rivers are downloaded for the
box on first use and cached (see ``plotea.maps.fetch``)::

    BaseMap('k2', relief=True).plot()
    BaseMap([76.42, 35.81, 76.61, 35.95], relief=True).plot()

Your own files draw the same way::

    BaseMap(relief='dem.tif', streams='upstream_area.tif', lakes='lakes.gpkg').plot()

A map is a list of layers, each a plain object with ``plot(ax)``: the keywords build the usual
ones (``default_layers``) and ``layers=`` adds your own, drawn after them. A layer can as well
be drawn on the returned axes::

    BaseMap('nile_delta', relief=True, layers=[Vector('plants.gpkg', color='black')]).plot()
    fig, ax = BaseMap('nile_delta', relief=True).plot()
    Vector('plants.gpkg', color='black').plot(ax)

A ``BaseMap`` is a *specification*, not a drawing: constructing one only records your
choices and draws nothing. Cartopy runs only when you call ``plot()``, which creates the
axes and paints the layers, so one ``BaseMap`` can be drawn into several figures.

How the map subpackage fits together (each lower module knows nothing of the ones above it)::

    BaseMap (this module)               the spec object + the .plot() entry point
       | draws its layers from
    layers  raster_layers  vector       Natural Earth and graticule; relief and stream rasters; rivers, lakes, points
       | onto
    carto (MapAxes, LonLatAxes)         the axes
       | normalising its inputs with
    crs (Crs)   rois (Bbox, ROIS)   basemap_styles (BasemapStyle, ZORDER)

Every loose argument (``'sardinia'``, ``'laea_eu'``, a path) is resolved exactly once, in
``__init__``, by that type's ``from_any`` -- ``Bbox.from_any``, ``Crs.from_any``,
``BasemapStyle.from_any``, ``Raster.from_any``, ``Lakes.from_any`` -- so the drawing code
never reasons about a loose string again.

``BaseMap`` never owns the figure. ``plot(ax=...)`` draws into any axes; ``plot()`` otherwise
makes its own. Either way the axes is a ``LonLatAxes`` (see ``plotea.maps.carto``), so your
own data goes on with native ``gdf.plot(ax=ax)`` / ``ax.scatter(lon, lat)`` calls too.

"""
import cartopy.crs as ccrs
import matplotlib.pyplot as plt
from pathlib import Path
from plotea.generic.cbar import Colorbar
from plotea.generic.scalebar import ScaleBar
from plotea.log import get_logger
from plotea.maps.basemap_styles import BasemapStyle
from plotea.maps.carto import MapAxes
from plotea.maps.crs import Crs
from plotea.maps.fetch import Copernicus
from plotea.maps.layers import Borders, Coastline, Graticules, Land, Ocean
from plotea.maps.raster import Raster
from plotea.maps.raster_layers import Relief, StreamRaster
from plotea.maps.rois import Bbox
from plotea.maps.vector import HydroRivers, Lakes, Streams

__all__ = ['BaseMap']

_log = get_logger(__name__)

DEFAULT_FIGSIZE  = (8, 5)
FIGURE_LONG_SIDE = 7.0                # inches, of a figure sized from the view
RASTER_SUFFIXES  = ('.tif', '.tiff', '.vrt')
FETCH_PAD        = 0.03               # fetched data reaches this fraction past the view, under its curved edges
REGIONAL_DEGREES = 20.0               # a view narrower than this gets the 10 m Natural Earth layers


class BaseMap:
    """
    A basemap specification. ``BaseMap()`` is the whole world in Equal Earth; ``BaseMap('sardinia')`` a regional map.

    Parameters
    ----------
    bbox : str or list or GeoDataFrame or GeoSeries or Bbox, optional
        The view. A key of ``ROIS`` (e.g. 'eu', 'k2'), a ``[minx, miny, maxx, maxy]``
        box, a geometry, or a ``Bbox``. None is the whole world -- or, with a relief file,
        that raster's own extent.
    crs : str or cartopy CRS, optional
        The projection. None is a Lambert azimuthal equal-area centred on the view, or
        Equal Earth for the whole world; see ``Crs.from_any``.
    style : str or BasemapStyle, optional
        Colours and line widths: 'relief' when ``relief`` is given, else 'default'.
    resolution : str, optional
        Natural Earth resolution, '10m', '50m' or '110m'. None picks '10m' for a view
        narrower than 20 degrees, where the 50 m coastline is visibly coarse, and '50m'
        otherwise.
    land, ocean, coastline : bool, optional
        The Natural Earth land and ocean fills and coastline. On by default, and off when
        ``relief`` is given: the raster's own edge is the coast then, and the sea is the
        axes background in the style's ocean colour, showing through the raster's nodata.
    borders, graticules : bool
        Layer toggles.
    graticule_step : float, optional
        Degrees between graticule lines; a round step fitting the view if None.
    relief : bool or str or Raster or Path, optional
        An elevation raster, drawn as pale shaded relief under everything else (``Relief``).
        True fetches the Copernicus DEM for the box (90 m), its sea, lakes and wide rivers as
        nodata, so they show the water colour at the relief's own resolution
        (``fetch.Copernicus``). A string is a path.
    streams : bool or Raster or Vector or str or Path, optional
        Upstream area on the stream pixels (a raster, NaN elsewhere), drawn as rivers that
        widen downstream; or stream lines (a ``Streams`` vector, a GeoDataFrame or a vector
        file), widened by their ``UPLAND_SKM`` if they have one. True fetches HydroRIVERS
        for the box (``HydroRivers.fetch``), cut where they cross the fetched relief's sea and
        lakes; None does so whenever ``relief`` is True.
    lakes : Vector or GeoDataFrame or str or Path, optional
        Lake polygons, filled in the style's lake colour over the streams.
    scalebar : bool, optional
        Draw a scale bar in the lower right corner; None draws one whenever there is relief.
    layers : sequence, optional
        More layers, drawn after the ones the keywords give: any object with ``plot(ax)`` --
        a ``Vector`` or ``Raster``, a ``Relief``, a ``ScaleBar`` -- in its own colours and
        drawing order (``ZORDER``).

    Examples
    --------
    >>> fig, ax = BaseMap().plot()
    >>> fig, ax = BaseMap('eu', crs='laea_eu').plot()
    >>> fig, ax = BaseMap('k2', relief=True).plot()
    >>> fig, ax = BaseMap(relief='dem.tif', streams='upstream_area.tif', lakes='lakes.gpkg').plot()
    >>> fig, ax = BaseMap('nile_delta', relief=True, layers=[Vector('plants.gpkg', color='black')]).plot()

    """

    def __init__(self, bbox=None, crs=None, style=None, resolution=None, land=None, ocean=None, coastline=None, borders=True, graticules=True, graticule_labels=True, graticule_step=None, graticule_inward=False, relief=None, streams=None, lakes=None, scalebar=None, layers=()) -> None:
        fetch = relief is True
        if (fetch or streams is True) and bbox is None:
            raise ValueError("fetched relief and streams need a box: give one, e.g. BaseMap('k2', relief=True)")
        if streams is None and fetch:
            streams = True                          # fetched relief brings fetched rivers, unless streams=False
        # A lon/lat box projected is a curved shape inside the rectangular view; fetching a little
        # more fills the slivers between them, which would otherwise show the water colour.
        fetch_box = self.fetch_box_for(bbox) if fetch or streams is True else None
        fetched   = Copernicus(fetch_box).fetch() if fetch else None
        relief    = fetched.relief_path if fetched else (None if relief is False else relief)
        streams   = HydroRivers.fetch(fetch_box) if streams is True else (None if streams is False else streams)
        if fetched is not None and isinstance(streams, HydroRivers):
            streams = streams.on_land(fetched.water_path)               # no flow lines across lakes and estuaries
        self.relief  = Raster.from_any(relief, label='Elevation', unit='m')
        self.streams = self.streams_from_any(streams)
        self.lakes   = Lakes.from_any(lakes)
        self.layers  = list(layers)
        if bbox is None and self.relief is not None:
            bbox = list(self.relief.bounds)
        self.bbox       = Bbox.from_any(bbox)
        self.extent     = self.bbox.extent
        self.crs        = Crs.from_any(crs, bbox=self.bbox if self.extent is not None else None)
        self.style      = BasemapStyle.from_any(style if style is not None else ('relief' if self.relief is not None else None))
        self.resolution = resolution if resolution is not None else self.resolution_for(self.extent)
        # With relief the raster draws the coast: Natural Earth's land, ocean and coastline are
        # at another resolution and disagree with it along the shore, so they are off unless
        # asked for, and the sea is the axes background showing through the raster's nodata.
        natural_earth         = self.relief is None
        self.land             = land if land is not None else natural_earth
        self.ocean            = ocean if ocean is not None else natural_earth
        self.coastline        = coastline if coastline is not None else natural_earth
        self.borders          = borders
        self.graticules       = graticules
        self.graticule_labels = graticule_labels
        self.graticule_step   = graticule_step if graticule_step is not None or self.extent is None else Graticules.step_for(self.extent)
        self.graticule_inward = graticule_inward
        self.scalebar         = scalebar if scalebar is not None else self.relief is not None

    def __repr__(self):
        layers = [type(layer).__name__ for layer in self.default_layers() + self.layers]
        return f'BaseMap(extent={self.extent}, crs={type(self.crs).__name__}, layers={layers})'

    def default_layers(self) -> list:
        """
        The layers the keywords ask for, in the map's style, in the order they are drawn.

        Natural Earth land and sea, the relief, the coastline, the borders, the graticule, the
        streams, the lakes and the scale bar, each only if asked for. The extras in
        ``self.layers`` are drawn after these.

        Examples
        --------
        >>> BaseMap('k2', relief=True).default_layers()

        """
        res, style = self.resolution, self.style
        layers = []
        if self.land:
            layers.append(Land(res, color=style.land))
        if self.ocean:
            layers.append(Ocean(res, color=style.ocean))
        if self.relief is not None:
            layers.append(Relief(self.relief))
        if self.coastline:
            layers.append(Coastline(res, color=style.coastline, width=style.coastline_width))
        if self.borders:
            layers.append(Borders(res, color=style.border, width=style.border_width, linestyle=style.border_linestyle))
        if self.graticules:
            layers.append(Graticules(self.graticule_step, labels=self.graticule_labels, inward=self.graticule_inward, color=style.graticule, width=style.graticule_width))
        if isinstance(self.streams, Raster):
            layers.append(StreamRaster(self.streams, color=style.river))
        elif self.streams is not None:
            layers.append(self.streams.with_defaults(color=style.river))
        if self.lakes is not None:
            layers.append(self.lakes.with_defaults(facecolor=style.lake))
        if self.scalebar:
            layers.append(ScaleBar())
        return layers

    @staticmethod
    def fetch_box_for(bbox) -> tuple:
        """
        The box fetched relief and rivers cover for a view: ``FETCH_PAD`` of its width and height past it on every side.

        Examples
        --------
        >>> BaseMap.fetch_box_for('k2')

        """
        return Bbox(list(Bbox.from_any(bbox).bounds), pad=FETCH_PAD).bounds

    def figsize_for_view(self) -> tuple:
        """
        A figure size matching the projected view: 7 inches on its long side.

        A map axes is locked to equal scaling, so a figure of the wrong shape leaves bands
        of white beside or above the map; this sizes the figure to the map instead.

        Examples
        --------
        >>> BaseMap('sardinia').figsize_for_view()

        """
        if self.extent is None:
            return DEFAULT_FIGSIZE
        aspect = self.bbox.projected_aspect(self.crs)        # width / height
        if aspect >= 1:
            return (FIGURE_LONG_SIDE, round(FIGURE_LONG_SIDE / aspect, 2))
        return (round(FIGURE_LONG_SIDE * aspect, 2), FIGURE_LONG_SIDE)

    @classmethod
    def from_any(cls, basemap, **defaults):
        """
        Coerce whatever a plotting method was handed into a ``BaseMap``, or into None.

        The counterpart of ``Bbox.from_any`` and ``Crs.from_any`` for the map itself, so
        that ``basemap=`` means one thing everywhere it appears -- on ``Raster``, ``Swath``
        and ``HealpixCells`` alike.

        =============  ==========================================================
        ``basemap``    result
        =============  ==========================================================
        ``False``      ``None`` -- draw the data with no map under it
        ``None``       a ``BaseMap`` built from ``defaults``
        ``True``       the same
        ``dict``       built from ``defaults``, with these entries overriding them
        ``BaseMap``    returned unchanged
        =============  ==========================================================

        ``None`` and ``False`` differ deliberately: ``None`` means "unspecified, use the
        default", which is what a ``plot_map`` wants, and ``False`` means "none at all",
        which is what a bare ``plot`` onto an existing axes wants. A method chooses between
        them by which one it takes as its own parameter default.

        Parameters
        ----------
        basemap : bool or dict or BaseMap or None
        **defaults
            Constructor arguments for the map to build when one is not supplied whole. A
            caller's dict entries win over these.

        Returns
        -------
        BaseMap or None

        Examples
        --------
        >>> BaseMap.from_any(None, bbox='eu')
        >>> BaseMap.from_any({'graticule_step': 5}, bbox='eu')
        >>> BaseMap.from_any(False) is None
        True

        """
        if isinstance(basemap, cls):
            return basemap
        if basemap is False:
            return None
        if isinstance(basemap, dict):
            return cls(**{**defaults, **basemap})
        if basemap is None or basemap is True:
            return cls(**defaults)
        raise TypeError(f'basemap is a BaseMap, a dict of its options, True/None for the '
                        f'default one or False for none; got {type(basemap).__name__}')

    def plot(self, ax=None, fig=None, spec=None, figsize=None):
        """
        Draw the basemap and return ``(fig, ax)``. Creates a figure and axes if ``ax`` is None.

        Parameters
        ----------
        ax : cartopy GeoAxes, optional
            Existing map axes to draw into. Created if None.
        fig : matplotlib.figure.Figure, optional
            Figure to add the axes to (with ``spec``) when ``ax`` is None. Created if None.
        spec : matplotlib.gridspec.SubplotSpec, optional
            A GridSpec cell (e.g. ``fig.add_gridspec(1, 2)[0, 1]``) to place the map in.
        figsize : tuple, optional
            Figure size in inches; :meth:`figsize_for_view` if None and a figure is made.

        Returns
        -------
        fig, ax

        Notes
        -----
        Sets the view, then draws ``default_layers()`` and then ``self.layers``, each by its
        ``plot(ax)``; their zorders, not this order, decide what lies on top. The view is set
        first because the stream widths are in points, which needs the axes' final size.

        Examples
        --------
        >>> fig, ax = BaseMap().plot()
        >>> fig, ax = BaseMap('eu').plot(figsize=(6, 6))
        >>> f = plt.figure(); gs = f.add_gridspec(1, 2)
        >>> _, ax_left = BaseMap('eu').plot(fig=f, spec=gs[0, 0])

        """
        if ax is None:
            if fig is None:
                fig = plt.figure(figsize=figsize if figsize is not None else self.figsize_for_view())
            ax = MapAxes.add_to(fig, self.crs, spec=spec)
        else:
            fig = ax.figure
        if self.extent is None:
            ax.set_global()
        else:
            # Degrees, so the lon/lat CRS: the axes' own would read them as metres.
            ax.set_extent(self.extent, crs=ccrs.PlateCarree())
        if self.relief is not None:
            ax.set_facecolor(self.style.ocean)          # the sea shows through the relief's nodata
        for layer in self.default_layers() + self.layers:
            layer.plot(ax)
        # DEBUG: one basemap is plumbing, and a layout draws eight of them per figure.
        _log.debug(f'{self!r}')
        return fig, ax

    def plot_data(self, data, label=None, title=None, cbar=True, ax=None, fig=None, figsize=None, **kwargs):
        """
        Draw the map, then ``data`` on it with a colour bar, and return ``(fig, ax)``.

        What the ``plot_map`` of ``Swath`` and ``HealpixCells`` share: ``data`` is anything
        whose ``plot(ax=..., **kwargs)`` returns a mappable.

        Parameters
        ----------
        data : object with ``plot(ax, **kwargs)``
        label : str, optional
            The colour bar's label.
        title : str, optional
        cbar : bool
            Attach a colour bar beside the map.
        ax, fig, figsize
            As for :meth:`plot`.
        **kwargs
            Passed to ``data.plot``.

        Examples
        --------
        >>> fig, ax = BaseMap('eu').plot_data(swath, label='Chlorophyll (mg m$^{-3}$)')

        """
        fig, ax  = self.plot(ax=ax, fig=fig, figsize=figsize)
        mappable = data.plot(ax=ax, **kwargs)
        if cbar:
            Colorbar.attach(mappable, ax, label=label)
        if title is not None:
            ax.set_title(title)
        return fig, ax

    @staticmethod
    def resolution_for(extent) -> str:
        """
        The Natural Earth resolution a view needs: '10m' under 20 degrees across, else '50m'.

        Examples
        --------
        >>> BaseMap.resolution_for((8.1, 9.85, 38.85, 41.3))
        '10m'

        """
        if extent is None:
            return '50m'
        span = max(extent[1] - extent[0], extent[3] - extent[2])
        return '10m' if span < REGIONAL_DEGREES else '50m'

    @staticmethod
    def streams_from_any(streams):
        """
        Resolve ``streams=``: a raster of upstream areas, or stream lines.

        A path is a raster by its suffix (.tif, .tiff, .vrt) and a vector file otherwise.

        Examples
        --------
        >>> BaseMap.streams_from_any('upstream_area.tif')
        >>> BaseMap.streams_from_any(rivers_gdf)

        """
        if streams is None or isinstance(streams, Raster):
            return streams
        if isinstance(streams, (str, Path)) and Path(streams).suffix.lower() in RASTER_SUFFIXES:
            return Raster(streams, label='Upstream area', unit='km$^2$')
        return Streams.from_any(streams)
