"""
``Raster``: a raster as a figure sees it -- values, units, colours -- with its constructors and its plotting.

All file I/O is in ``plotea.maps.raster_io``; a raster drawn as a map layer (shaded relief,
stream pixels) is in ``plotea.maps.raster_layers``.

"""
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from plotea.generic.cbar import Colorbar
from plotea.generic.cmap import ContinuousCmap, DiscreteCmap
from plotea.log import get_logger
from plotea.maps.basemap_styles import BASEMAP_STYLE_UNDER_RASTER, ZORDER
from plotea.maps.carto import MapAxes
from plotea.maps.crs import Crs
from plotea.maps.fetch import Copernicus, WorldCover
from plotea.maps.layers import Graticules
from plotea.maps.raster_io import RasterClipper, RasterFile
from plotea.maps.raster_layers import Relief
from plotea.maps.rois import Bbox

__all__ = ['Raster']

_log = get_logger(__name__)


class Raster:
    """
    A raster: a file, an in-memory array, or neither yet -- plus how to read and draw it.

    ``Raster()`` takes no arguments, so an empty one can be filled in later; with a ``path``
    the data is read lazily, on first access, and never on construction. Two ways in:
    ``data`` gives the whole thing as an xarray DataArray (for analysis), ``read_window`` a
    decimated window (for plotting a continent without loading a continent).

    Parameters
    ----------
    path : str or Path, optional
        The raster file (GeoTIFF, VRT, ...) in lon/lat (EPSG:4326).
    data : xarray.DataArray, optional
        In-memory data, e.g. the result of an operation on another raster.
    cmap : str or Colormap or DiscreteCmap
        Colormap; a ``DiscreteCmap`` (class raster) draws with its norm + colorbar labels.
    resampling : str
        rasterio resampling name for the decimated read ('average', 'nearest', ...). Use
        'nearest' for a class raster, so codes are not averaged into nonsense.
    label : str
        Colorbar label (defaults to the file stem); ``unit`` is appended as ``(unit)``.
    unit : str
        Physical unit of the (scaled) values, shown on the colorbar as ``label (unit)``.
    scale : float, optional
        Multiply read values by this to reach physical ``unit`` (e.g. ``0.01`` for a raster
        stored x100), so the colour scale and colorbar are in real units. ``None``, the
        default, takes the scale the file declares on its band, falling back to 1.0.
    robust : bool
        Robust (2-98%) colour limits for a continuous cmap.
    cbar_rect : tuple, optional
        Where the colorbar goes, as ``(x, y, w, h)`` in axes fractions. None puts it
        outside the map, which is the default because a bar inside covers data. A rect
        inside the axes, e.g. ``(0.04, 0.90, 0.30, 0.02)``, is the corner-bar overview
        style, and is drawn horizontally.
    view : str or list or Bbox, optional
        The box the raster is meant to be shown for: the map ``plot_map`` draws when given no
        box. A raster fetched for a region (``from_worldcover``, ``from_copernicus``) keeps
        that region here, so the region is named once. The raster's own bounds if None.
    max_px : int
        The size of the longer side a read is downsampled to, when ``plot``, ``plot_map`` or
        ``read_window`` are given none.

    Notes
    -----
    Every read and write goes through the ``RasterFile`` in ``self.file`` (``raster_io``);
    what is here is what a figure needs on top: units, colours, labels and drawing.

    Examples
    --------
    >>> Raster()                                                   # fill in later
    >>> Raster('/data/merit_elv.vrt', cmap='terrain', scale=0.01, unit='m').plot_map()
    >>> window = Raster('/data/merit_twi.vrt').read_window('eu', max_px=1000)

    """

    def __init__(self, path=None, data=None, cmap='viridis', resampling='average', label='', unit='', scale=None, robust=True, cbar_rect=None, view=None, max_px: int = 2000):
        self.file       = RasterFile(path) if path is not None else None
        self.path       = self.file.path if self.file is not None else None
        self._data      = data
        self.cmap       = cmap
        self.resampling = resampling
        self.label      = label
        self.unit       = unit
        # None means "whatever the file says", which is the only default that cannot silently
        # misreport units: a band written as scaled integers declares its scale, and a reader
        # that ignores it shows values a hundred or ten thousand times too large while looking
        # entirely plausible. An explicit scale still wins, for a file that declares none.
        from_file       = scale is None
        self.scale      = self.declared_scale() if from_file else scale
        # Said out loud whenever it is not 1, and only then: a scale is the difference between
        # metres and centimetres, and a reader who does not know one is being applied has no
        # way to tell a plausible number from a wrong one.
        if self.scale != 1.0:
            source = 'declared on the band' if from_file else 'given by the caller'
            _log.info(f'{self.name}: scale {self.scale:g} {source}; values are read as '
                      f'raw x {self.scale:g}')
        self.robust     = robust
        self.cbar_rect  = cbar_rect
        self.view       = view
        self.max_px     = max_px

    def __repr__(self):
        return f'Raster(path={self.path}, data={"loaded" if self._data is not None else "not loaded"})'

    @property
    def bounds(self):
        """
        ``(minx, miny, maxx, maxy)``, or None when there is no data yet.

        Examples
        --------
        >>> Raster('/data/merit_twi.vrt').bounds

        """
        return self.data.rio.bounds() if self.data is not None else None

    @property
    def crs(self):
        """
        The raster's CRS, or None when there is no data yet.

        Examples
        --------
        >>> Raster('/data/merit_twi.vrt').crs

        """
        return self.data.rio.crs if self.data is not None else None

    @property
    def data(self):
        """
        The whole raster as an xarray DataArray, read from ``path`` on first access.

        Examples
        --------
        >>> Raster('/data/merit_twi.vrt').data

        """
        if self._data is None and self.file is not None:
            self._data = self.file.open()
        return self._data

    @data.setter
    def data(self, value):
        self._data = value

    @property
    def details(self) -> pd.Series:
        """
        Everything ``gdalinfo`` would tell you about this file, as one labelled column.

        The same fields :meth:`RasterAnalyzer.describe` tabulates for many rasters, for one
        raster and printed down the page instead of across it -- twenty-two values in a row
        wrap into something unreadable, whereas a column can be read by eye and a single
        field picked out with ``r.details['block_x']``.

        What it is for: checking a file is what you were told it is, before it costs you
        hours. Whether the nodata is declared, whether the blocks are tiled or whole rows,
        whether the values are the units you expected, whether the compression survived a
        copy. ``size_gb`` is the file on disk, not the array in memory.

        Reading the statistics opens the band, so this is slower than the other properties.
        They are **exact**, not read off the overviews: an approximate maximum is wrong by
        whatever the overview averaged away -- 1766 against a true 1819 on the example DEM --
        and a value range you cannot trust is worse than none when the point is to check the
        file is what you were told. For many rasters, or a continental mosaic where an exact
        pass is expensive, :meth:`RasterAnalyzer.describe` takes ``approx=True``.

        Returns
        -------
        pandas.Series
            Indexed by field name: ``name``, ``path``, ``subdir``, ``size_gb``, ``driver``,
            ``width``, ``height``, ``n_bands``, ``dtype``, ``nodata``, ``val_min``,
            ``val_max``, ``val_mean``, ``compression``, ``block_x``, ``block_y``, ``crs``,
            ``res_x``, ``res_y``, ``x_min``, ``y_min``, ``x_max``, ``y_max``.

        Examples
        --------
        >>> Raster('sardinia_elv.tif').details
        >>> Raster('sardinia_elv.tif').details['nodata']

        """
        return self.describe_file(statistics=True)

    @property
    def info(self) -> pd.Series:
        """
        What the file is, without reading a single value: the free half of :attr:`details`.

        Same labelled column, same field names, minus ``val_min`` / ``val_max`` /
        ``val_mean``. Those three are the only part that opens the band, and on a continental
        mosaic computing them exactly is the difference between instant and minutes. So this
        is the one to reach for when you want to know the shape, type, nodata, projection,
        block layout or extent, and :attr:`details` when you also need to know what is
        actually in there.

        Returns
        -------
        pandas.Series
            Indexed by field name, as :attr:`details` is.

        Examples
        --------
        >>> Raster('sardinia_elv.tif').info
        >>> Raster('sardinia_elv.tif').info['nodata']

        """
        return self.describe_file(statistics=False)

    @property
    def name(self) -> str:
        """
        The file stem -- the default colorbar label and plot title.

        Examples
        --------
        >>> Raster('/data/merit_twi.vrt').name
        'merit_twi'

        """
        return self.path.stem if self.path is not None else ''

    @property
    def resolution(self):
        """
        Pixel size ``(x, y)``, or None when there is no data yet.

        Examples
        --------
        >>> Raster('/data/merit_twi.vrt').resolution

        """
        return self.data.rio.resolution() if self.data is not None else None

    @property
    def transform(self):
        """
        The affine transform, or None when there is no data yet.

        Examples
        --------
        >>> Raster('/data/merit_twi.vrt').transform

        """
        return self.data.rio.transform() if self.data is not None else None

    def align_to(self, reference, out_file, resampling=None) -> 'Raster':
        """
        Write a copy snapped onto ``reference``'s grid and return it. See :meth:`RasterFile.align_to`.

        Examples
        --------
        >>> Raster('bdod.tif').align_to(Raster('dem.tif'), 'bdod_on_dem.tif')

        """
        return Raster(self._file_or_raise('align_to').align_to(reference.file, out_file, resampling=resampling))

    def attach_cbar(self, image, ax, label=None, scheme=None, **kwargs):
        """
        A colorbar beside the map, labelled from the raster and ticked for its colormap.

        The placing is :meth:`plotea.generic.cbar.Colorbar.attach`, which anchors the bar
        to the axes' own box rather than to the space matplotlib reserved for it -- on a
        fixed-aspect map those differ, and the bar otherwise overhangs the map it explains.
        What is added here is what only the raster knows: its label and unit, and the class
        names of a discrete colormap.

        Parameters
        ----------
        image : matplotlib.image.AxesImage
        ax : the map axes the bar sits beside
        label : str, optional
            ``self.label`` (or the file stem), with ``self.unit`` in parentheses, if None.
        scheme : DiscreteCmap, optional
            Ticks the bar at the class values and labels them by name.
        **kwargs
            Passed to ``Colorbar.attach`` -- ``orientation``, ``width``, ``pad``.

        Examples
        --------
        >>> raster.attach_cbar(image, image.axes)
        >>> raster.attach_cbar(image, ax, orientation='horizontal')

        """
        base    = label if label is not None else (self.label or self.name)
        # A bar placed inside the map is the corner-bar style, which is horizontal; one
        # outside it matches every other plotea map, which is vertical.
        # None means "not asked for", so the instance's own placement still applies; a
        # per-call rect overrides it. That is what lets one Raster carry a corner bar for a
        # panel figure and still draw a normal outside bar on its own.
        rect    = kwargs.pop('rect', None)
        rect    = rect if rect is not None else self.cbar_rect
        default = 'horizontal' if rect is not None else 'vertical'
        bar     = Colorbar.attach(image, ax, label=f'{base} ({self.unit})' if self.unit else base,
                                  rect=rect, orientation=kwargs.pop('orientation', default),
                                  **kwargs)
        if scheme is not None:
            bar.set_ticks(scheme.values)
            bar.set_ticklabels(scheme.labels)
            # Class names are words, not numbers, and do not fit side by side on a bar.
            bar.ax.tick_params(labelsize=5, rotation=0 if bar.orientation == 'vertical' else 90)
        return bar

    def basemap_options(self, bbox=None) -> dict:
        """
        The basemap a raster gets when it asks for one without saying which.

        The view is the raster's own extent, and the rest follows from it, as ``BaseMap``
        would derive it: a Lambert azimuthal equal-area centred on it, and a round graticule
        step that fits.
        The style is the one for data drawn on top (grey land showing through nodata), and
        the coastline is off, because a raster covering its own frame already ends where the
        land does and a coastline drawn over it is a coarse line through fine data.

        Returned as options rather than as a ``BaseMap`` so that a caller's own
        ``basemap={...}`` can override single entries without rebuilding the rest.

        Parameters
        ----------
        bbox : str or list or Bbox, optional
            The view; the raster's ``view`` if None, else its own bounds.

        Examples
        --------
        >>> Raster('dem.tif').basemap_options()
        >>> BaseMap(**Raster('dem.tif').basemap_options(bbox='eu'))

        """
        view    = bbox if bbox is not None else self.view
        view    = Bbox.from_any(view if view is not None else list(self.bounds))
        options = {'bbox': view, 'style': BASEMAP_STYLE_UNDER_RASTER, 'coastline': False, 'scalebar': True}
        if view.extent is not None:
            # What BaseMap would derive anyway, spelt out so a caller can read the choice.
            options['crs']            = Crs.laea_for(view)
            options['graticule_step'] = Graticules.step_for(view.extent)
        return options

    def clip(self, mode, out_file, **kwargs) -> 'Raster':
        """
        Clip to a region and write it, returning the new Raster. See ``RasterClipper``.

        Examples
        --------
        >>> Raster('/data/merit_elv.vrt').clip('roi', out, roi='parnu')

        """
        return RasterClipper.clip(self._file_or_raise('clip').path, mode, out_file, **kwargs)

    def declared_scale(self) -> float:
        """
        The scale the file declares on its band, 1.0 if none or no file. See :meth:`RasterFile.declared_scale`.

        Examples
        --------
        >>> Raster('upstream_proportion_class10.tif').declared_scale()
        0.0001

        """
        return self.file.declared_scale() if self.file is not None else 1.0

    def describe_file(self, statistics: bool = True) -> pd.Series:
        """
        The row behind :attr:`info` and :attr:`details`. See :meth:`RasterFile.describe`.

        Examples
        --------
        >>> Raster('sardinia_elv.tif').describe_file(statistics=False)

        """
        if self.file is None:
            raise ValueError('describe_file needs a file on disk; this Raster was built from '
                             'an array and has no path, size or compression to report')
        return self.file.describe(statistics=statistics)

    def _file_or_raise(self, what) -> RasterFile:
        """
        The file behind this raster, or a clear error naming the method that needed one.

        Examples
        --------
        >>> Raster('dem.tif')._file_or_raise('reproject')

        """
        if self.file is None:
            raise ValueError(f'{what} needs a file: build the Raster with a path.')
        return self.file

    @classmethod
    def from_any(cls, raster, **kwargs) -> 'Raster | None':
        """
        Coerce a ``Raster``, a path, or None into a ``Raster`` (or None).

        Parameters
        ----------
        raster : Raster or str or Path or None
        **kwargs
            Passed to the constructor when ``raster`` is a path.

        Examples
        --------
        >>> Raster.from_any('dem.tif', label='Elevation', unit='m')
        >>> Raster.from_any(None) is None
        True

        """
        if raster is None or isinstance(raster, cls):
            return raster
        if isinstance(raster, (str, Path)):
            return cls(raster, **kwargs)
        raise TypeError(f'a raster is a Raster, a path or None; got {type(raster).__name__}')

    @classmethod
    def from_copernicus(cls, bbox, max_px: int = 2000) -> 'Raster':
        """
        The elevation of any box from the Copernicus DEM, water as nodata; downloaded on first use and cached.

        Examples
        --------
        >>> Relief(Raster.from_copernicus('k2')).plot(ax)

        """
        return cls(Copernicus(bbox, max_px).fetch().relief_path, label='Elevation', unit='m', view=bbox, max_px=max_px)

    @classmethod
    def from_worldcover(cls, bbox, max_px: int = 2000) -> 'Raster':
        """
        The land cover of any box from ESA WorldCover, in its class colours; downloaded on first use and cached.

        The box is fetched with the 3% margin BaseMap fetches relief with: a lon/lat box curves
        when projected, and the map of the box would otherwise show slivers of the land colour
        along its edges.

        Examples
        --------
        >>> fig, ax = Raster.from_worldcover('nile_delta').plot_map()

        """
        from plotea.maps.basemap import BaseMap        # basemap.py imports this module

        return cls(WorldCover(BaseMap.fetch_box_for(bbox), max_px).fetch().path, cmap=DiscreteCmap.esa_worldcover(), resampling='mode', label='Land cover', view=bbox, max_px=max_px)

    def mask_to_streams(self, stream_raster) -> "Raster":
        """
        Mask a raster to stream pixels only.

        Stream pixels are defined as cells where the stream raster is non-zero
        and not NaN. All other pixels are set to NaN.

        Parameters
        ----------
        stream_raster : Raster
            Stream network raster (e.g. from reproduce_hy90m).
            Non-zero, non-NaN cells are treated as stream pixels.

        Returns
        -------
        Raster
            New Raster with data only at stream pixels.
        """
        streams = stream_raster.data
        stream_mask = (streams.values != 0) & ~np.isnan(streams.values.astype(float))
        masked_data = self.data.where(stream_mask)
        return Raster(data=masked_data)

    def plot(self, ax=None, bbox=None, max_px=None, every=None, hillshade=False, blend_mode=None, cmap=None, vmin=None, vmax=None, resampling=None, vert_exag=2.5, basemap=False, cbar=False, cbar_rect=None, label=None, **kwargs):
        """
        Draw the raster on an axes: its values, or shaded relief made from them.

        The plotting entry point -- reads a decimated window and draws it, optionally onto a
        basemap it builds first. ``plot_map`` builds on this, adding a colorbar. Passed as a
        layer, ``BaseMap(layers=[raster])``, it draws its values over the map.

        Parameters
        ----------
        ax : LonLatAxes, optional
            Axes to draw on; the current axes if None.
        bbox : str or list or Bbox, optional
            Window to read and draw; the whole raster if None -- which for a continental
            VRT means reading every pixel, so pass one.
        max_px : int, optional
            Decimation target for the read; ``self.max_px`` if None.
        blend_mode : str, optional
            With ``hillshade``, blend the colours with the relief instead of drawing relief
            alone: ``'hsv'``, ``'overlay'`` or ``'soft'``. Setting it implies shading, so
            ``blend_mode='hsv'`` is enough on its own. The returned image is RGBA and
            carries no colormap, so ``cbar=True`` builds the bar its own mappable.
        hillshade : bool
            Draw shaded relief from the values instead of the values themselves -- grey,
            0 to 1, with the pixel spacing in metres worked out from the window. For a DEM
            this is the terrain backdrop; on anything else it is meaningless.
        cmap : str or Colormap or DiscreteCmap, optional
            Overrides ``self.cmap``; a ``DiscreteCmap`` draws with its own norm.
        vmin, vmax : float, optional
            Colour limits; ``self.robust`` picks the 2-98% range when neither is given, and
            neither applies when a ``norm`` is passed, which carries its own limits.
        resampling : str, optional
            Overrides ``self.resampling`` for the read behind this plot.
        vert_exag : float
            Vertical exaggeration, when ``hillshade``.
        basemap : bool or BaseMap
            What to draw the raster on. ``False`` draws the values alone, onto ``ax`` or the
            current axes. ``True`` builds one from :meth:`basemap_options` -- the raster's own extent,
            an equal-area projection centred on it, grey land showing through the nodata.
            A ``BaseMap`` instance is used as given, which is how anything about the map
            under the data is changed, and how several panels share one map.
        **kwargs
            Passed to ``MapAxes.imshow_on`` (``alpha``, ``zorder``, ...).

        Returns
        -------
        matplotlib.image.AxesImage
            Whatever was drawn, in every case -- ``im.axes`` and ``im.figure`` give back the
            axes and the figure, so the return type does not depend on ``basemap``.

        Examples
        --------
        >>> Raster(dem_path).plot(ax=ax, bbox='fr', hillshade=True)
        >>> Raster(dem_path).plot(basemap=True, cbar=True)
        >>> Raster(dem_path).plot(basemap={'coastline': True})

        """
        from plotea.maps.basemap import BaseMap        # basemap.py imports this module

        # extent= would otherwise land in **kwargs, leaving bbox None: the whole raster gets
        # read (minutes, for a continental VRT) before imshow rejects the duplicate keyword.
        if 'extent' in kwargs:
            raise TypeError('plot() takes bbox=, not extent= -- a region name, a '
                            '[minx, miny, maxx, maxy] box, or a Bbox.')
        basemap = BaseMap.from_any(basemap, **self.basemap_options(bbox))
        if basemap is not None:
            # Draws into ``ax`` when given, so a panel can be built before the raster lands
            # on it; otherwise it makes the figure and the axes.
            _, ax = basemap.plot(ax=ax)
            # The map is drawn for the box, but it shows a little more: a lon/lat box curves when
            # projected. So the window read is what the axes show, not the box, or the land
            # colour would show in slivers along the edges.
            bbox  = None
        # On a map with no window asked for, what the map shows: a raster drawn as a layer reads
        # only the view, not the whole of a continental file.
        ax     = ax if ax is not None else plt.gca()
        window = self.read_window(MapAxes.window_for(ax, bbox), max_px, every=every, resampling=resampling)
        data, extent = window.plotea.to_masked(), window.plotea.extent

        kwargs = {'zorder': ZORDER['raster'], **kwargs}
        if hillshade or blend_mode is not None:
            dx, dy = Relief.spacing_m(extent, data.shape)
            if blend_mode is None:
                shade  = Relief.hillshaded(data, vert_exag=vert_exag, dx=dx, dy=dy)
                kwargs = {'cmap': 'gray', 'vmin': 0, 'vmax': 1, **kwargs}
                return MapAxes.imshow_on(ax, shade, extent, **kwargs)
            # Colour and relief together. The norm has to be built here rather than left to
            # imshow, because an RGBA image has none and the colorbar needs one.
            cmap = cmap if cmap is not None else self.cmap
            if self.robust and vmin is None and vmax is None and data.count():
                vmin, vmax = (float(v) for v in np.nanpercentile(data.compressed(), [2, 98]))
            norm  = Normalize(vmin=vmin, vmax=vmax)
            rgb   = Relief.shaded_colour(data, cmap, norm=norm, vert_exag=vert_exag, dx=dx, dy=dy, blend_mode=blend_mode)
            image = MapAxes.imshow_on(ax, rgb, extent, **kwargs)
            if cbar:
                self.attach_cbar(ScalarMappable(norm=norm, cmap=plt.get_cmap(cmap)),
                                 image.axes, label=label, rect=cbar_rect)
            return image

        cmap   = cmap if cmap is not None else self.cmap
        scheme = cmap if isinstance(cmap, DiscreteCmap) else None
        if isinstance(cmap, ContinuousCmap):
            # The norm is built here rather than carried on the scheme, because it needs the
            # data: a diverging scheme falls back to a plain ramp where the values do not
            # straddle its centre. See ContinuousCmap.norm_for.
            label = label if label is not None else cmap.label
            if cmap.scale != 1:
                # Before the norm, so that a diverging centre and a log scale are both read
                # in the unit the bar is labelled with rather than the one on disk.
                data = data * cmap.scale
            built  = cmap.norm_for(data)
            kwargs = {'cmap': cmap.cmap, **({'norm': built} if built is not None else {}),
                      **kwargs}
            cmap   = cmap.cmap
        elif scheme is not None:
            kwargs = {'cmap': scheme.cmap, 'norm': scheme.norm, **kwargs}
        elif kwargs.get('norm') is not None:
            # A norm carries its own limits, and matplotlib refuses both at once. So neither
            # the robust percentiles nor a vmin/vmax of None may be added underneath it --
            # passing vmin=None with a norm is what raised "Passing a Normalize instance
            # simultaneously with vmin/vmax is not supported".
            if vmin is not None or vmax is not None:
                raise ValueError(f'vmin/vmax and norm= set the same thing; give the limits to '
                                 f'the norm instead, e.g. LogNorm(vmin={vmin}, vmax={vmax})')
            kwargs = {'cmap': cmap, **kwargs}
        else:
            if self.robust and vmin is None and vmax is None and data.count():
                vmin, vmax = (float(v) for v in np.nanpercentile(data.compressed(), [2, 98]))
            kwargs = {'cmap': cmap, 'vmin': vmin, 'vmax': vmax, **kwargs}
        image = MapAxes.imshow_on(ax, data, extent, **kwargs)
        if cbar:
            self.attach_cbar(image, image.axes, label=label, scheme=scheme, rect=cbar_rect)
        return image

    def plot_map(self, bbox=None, cmap=None, max_px=None, hillshade=False, vmin=None, vmax=None, resampling=None, label=None, title=None, figsize=None, basemap=None, cbar=True):
        """
        Plot the raster over ``bbox`` with a colorbar, and return ``(fig, ax)``.

        Reads a decimated window, then draws it over Europe: coloured land, ocean showing
        through nodata, black graticules and white borders. A ``DiscreteCmap`` for ``cmap``
        draws with its norm and class colorbar labels.

        Parameters
        ----------
        bbox : str or list or Bbox, optional
            View extent; the raster's ``view`` if None, else its own bounds.
        cmap : str or Colormap or DiscreteCmap, optional
            Override ``self.cmap`` for a one-off.
        max_px : int, optional
            Decimation target for the read; ``self.max_px`` if None.
        vmin, vmax : float, optional
            Colour limits for a continuous cmap (ignored for a ``DiscreteCmap``).
        label, title : str, optional
        figsize : tuple, optional
            Figure size in inches; shaped to the map if None (``BaseMap.figsize_for_view``).
        basemap : bool or dict or BaseMap, optional
            The map under the raster, with a scale bar; built from :meth:`basemap_options`
            if None. See :meth:`BaseMap.from_any`.
        cbar : bool
            Attach the colour bar; False to draw a legend of your own instead.

        Returns
        -------
        fig, ax

        Examples
        --------
        >>> Raster('/data/merit_elv.vrt', cmap='terrain').plot_map()
        >>> fig, ax = Raster.from_worldcover('nile_delta', max_px=3000).plot_map()   # the region named once

        """
        from plotea.maps.basemap import BaseMap        # basemap.py imports this module

        cmap    = cmap if cmap is not None else self.cmap
        scheme  = cmap if isinstance(cmap, DiscreteCmap) else None
        if isinstance(cmap, (ContinuousCmap, DiscreteCmap)) and label is None and cmap.label:
            label = cmap.label + (f' ({cmap.unit})' if getattr(cmap, 'unit', '') else '')
        basemap = BaseMap.from_any(basemap, **self.basemap_options(bbox))
        fig, ax = basemap.plot(figsize=figsize)
        # bbox=None: read what the axes show, which is a little more than the box (see plot).
        im = self.plot(ax=ax, bbox=None, max_px=max_px, hillshade=hillshade, cmap=cmap,
                       vmin=vmin, vmax=vmax, resampling=resampling, zorder=0.5)
        if cbar:
            self.attach_cbar(im, ax, label=label, scheme=scheme)
        if title is not None:
            ax.set_title(title)
        return fig, ax

    def read_window(self, bbox=None, max_px: int = None, every: int = None, resampling=None):
        """
        Read one decimated window, in physical units: see :meth:`RasterFile.read_window`.

        Decimates to about ``max_px`` on the longer side, so a continent-sized raster can be
        drawn without reading it at full resolution. Returns rather than stores: the window
        depends on every argument here, so caching it on the instance would leave ``data``
        and the properties derived from it meaning whatever was last asked for.

        Parameters
        ----------
        bbox : str or list or Bbox, optional
            The window: a region name, a ``[minx, miny, maxx, maxy]`` box, or a ``Bbox``.
            The whole raster if None. A region, not an extent: ``window.plotea.bbox``
            hands one read's footprint to another, where ``window.plotea.extent`` would be
            the same four numbers in matplotlib's order.
        max_px : int, optional
            Target size of the longer output side; ``self.max_px`` if None. Ignored when
            ``every`` is given.
        every : int, optional
            Read one pixel in every ``every``, in both directions: ``every=10`` of a
            2000 x 3000 window gives 200 x 300. Use it when the stride is what you mean --
            a quick look at a file, or a sample you want reproducible at a known spacing --
            and ``max_px`` when the output size is what you mean. They set the same thing
            from opposite ends, so ``every`` wins if both are given.

            It subsamples: the default resampling becomes ``'nearest'``, so the values are
            pixels that exist in the file rather than averages of their neighbours, which is
            what "every tenth" says. Pass ``resampling='average'`` to average each
            ``every`` x ``every`` block instead.
        resampling : str, optional
            Overrides ``self.resampling`` for this read -- 'average' for continuous values,
            'nearest' for a class raster, whose codes averaging would invent classes for.

        Returns
        -------
        xarray.DataArray
            The window, with the coordinates, CRS, transform and nodata of what was actually
            read -- which is not what was asked for, since a decimated read lands on cell
            boundaries. Everything a caller needs travels with the values, rather than
            beside them: ``window.plotea.extent`` for ``imshow``, ``window.plotea.bbox`` to
            feed another read, ``window.plotea.to_masked()`` for numpy.

            The file's dtype is kept, so an Int16 elevation comes back Int16 with its
            sentinel declared rather than promoted to float with NaN. A ``scale`` on the
            ``Raster`` is the exception: physical units are floats, and the nodata is scaled
            with them.

        Examples
        --------
        >>> window = Raster('/data/merit_twi.vrt').read_window('eu', max_px=800)
        >>> window.plotea.extent
        >>> window.plotea.to_masked().count()

        """
        if resampling is None:
            resampling = 'nearest' if every is not None else self.resampling
        max_px = max_px if max_px is not None else self.max_px
        return self._file_or_raise('read_window').read_window(bbox, max_px=max_px, every=every, resampling=resampling, scale=self.scale)

    def reproject(self, dst_crs: int, out_file=None) -> 'Raster':
        """
        Write a copy reprojected to ``dst_crs`` (an EPSG code) and return it. See :meth:`RasterFile.reproject`.

        Examples
        --------
        >>> Raster('/data/merit_elv.vrt').reproject(3035)

        """
        return Raster(self._file_or_raise('reproject').reproject(dst_crs, out_file))
