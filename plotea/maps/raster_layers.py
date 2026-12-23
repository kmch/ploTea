"""
Rasters drawn as map layers: shaded relief (``Relief``) and stream pixels widening downstream (``StreamRaster``).

Each is a plain dataclass holding a ``Raster`` and how to draw it, with ``plot(ax)``, like
every other layer. ``BaseMap`` builds them from ``relief=`` and ``streams=``;
``Relief(Raster('dem.tif')).plot(ax)`` adds one to any map. The shading itself works on plain
arrays (``Relief.hillshaded``, ``Relief.shaded_colour``), so ``Raster.plot`` shades with it too.

Notes
-----
What a draw does to the pixels: the window under the view is read from the file, averaged
down only if it is wider than ``max_px`` (which logs a warning), shaded or coloured in
lon/lat, and then warped onto the map projection by cartopy -- nearest neighbour, onto as
many pixels as the window has on its shorter side.

"""
from dataclasses import dataclass
import math
from matplotlib.colors import LightSource, to_rgb
import matplotlib.pyplot as plt
import numpy as np
from plotea.generic.cmap import DiscreteCmap
from plotea.maps.basemap_styles import BASEMAP_STYLE_DEFAULT, ZORDER
from plotea.maps.carto import MapAxes

__all__ = ['Relief', 'StreamRaster']


@dataclass
class Relief:
    """
    An elevation raster drawn as pale grey shaded relief: the backdrop a basemap lays under everything.

    Shaded with the light from the north-west, then stretched into a narrow pale band (see
    :meth:`grey`) so the terrain reads without darkening the lakes, streams and data drawn
    over it. Nodata stays transparent, so the sea shows through.

    Parameters
    ----------
    raster : Raster
        The elevation, in metres.
    max_px : int
        Decimation target for the read.
    vert_exag : float, optional
        Vertical exaggeration of the shading; None fits it to the terrain
        (:meth:`vert_exag_for`), so Everest is not black and Hawaii not blank.
    zorder : float
        Above the land fill and below coastlines and borders.

    Examples
    --------
    >>> Relief(Raster('dem.tif')).plot(ax)
    >>> BaseMap('mount_fuji', layers=[Relief(Raster.from_copernicus('mount_fuji'), vert_exag=4)]).plot()

    """

    raster    : object
    max_px    : int   = 2400
    vert_exag : float = None
    zorder    : float = ZORDER['relief']

    SMOOTH_ABOVE_PT = 1.0                # points per relief pixel past which the relief is interpolated

    def __repr__(self):
        return f'Relief({self.raster!r}, vert_exag={self.vert_exag})'

    @staticmethod
    def grey(shade, base: float = 0.58, contrast: float = 0.62, low: float = 0.36, high: float = 0.97):
        """
        Stretch a hillshade into a pale grey band, so relief sits behind a map rather than on it.

        A raw hillshade runs from black to white, and the black slopes swallow the blue of
        streams and lakes drawn over them. This keeps the shading's shape but squeezes it:
        ``base + contrast * (shade - 0.5)``, clipped to ``[low, high]``.

        Parameters
        ----------
        shade : array-like
            Intensity in ``[0, 1]``, from :meth:`hillshaded`; a mask is kept.
        base : float
            The grey of flat ground.
        contrast : float
            How much of the shading's range survives.
        low, high : float
            The darkest and the lightest grey allowed.

        Returns
        -------
        numpy.ma.MaskedArray
            Draw with ``cmap='gray', vmin=0, vmax=1``.

        Examples
        --------
        >>> grey = Relief.grey(Relief.hillshaded(dem, dx=90, dy=90))

        """
        shade = np.ma.asarray(shade)
        return np.ma.clip(base + contrast * (shade - 0.5), low, high)

    @staticmethod
    def hillshaded(dem, azdeg: float = 315.0, altdeg: float = 45.0, vert_exag: float = 1.0, dx: float = 1.0, dy: float = 1.0):
        """
        Return shaded-relief intensity in ``[0, 1]`` from an elevation array.

        Parameters
        ----------
        dem : array-like
            Elevation grid. A masked array keeps its mask (nodata -> transparent when
            drawn), and its masked cells are filled flat before shading so the coastline
            gets no false cliff.
        azdeg : float
            Illumination azimuth in degrees (315 = light from the north-west).
        altdeg : float
            Illumination altitude above the horizon, in degrees.
        vert_exag : float
            Vertical exaggeration; raise it to bring out relief in flat terrain.
        dx, dy : float
            Pixel spacing in the elevation's own units (e.g. metres). Passing the true
            spacing keeps the shading physically sensible across resolutions -- with the
            default ``1`` a coarse grid over-saturates, since a cell's rise is compared
            to a one-unit run.

        Returns
        -------
        numpy.ndarray or numpy.ma.MaskedArray
            Intensity in ``[0, 1]``; draw it with ``imshow(..., cmap='gray')``.

        Examples
        --------
        >>> shade = Relief.hillshaded(dem, vert_exag=1.5, dx=2000, dy=2000)   # ~2 km pixels

        """
        arr       = np.ma.asarray(dem).astype(float)
        mask      = np.ma.getmaskarray(arr)
        filled    = arr.filled(np.ma.median(arr)) if mask.any() else np.asarray(arr)
        intensity = LightSource(azdeg=azdeg, altdeg=altdeg).hillshade(filled, vert_exag=vert_exag, dx=dx, dy=dy)
        return np.ma.array(intensity, mask=mask)

    def plot(self, ax=None, bbox=None, **kwargs):
        """
        Draw the relief on ``ax`` (the current axes if None) and return the image.

        Parameters
        ----------
        ax : LonLatAxes, optional
        bbox : str or list or Bbox, optional
            Window to read; the axes' visible box on a map, else the whole raster, if None.
        **kwargs
            Passed to ``MapAxes.imshow_on``.

        Returns
        -------
        matplotlib.image.AxesImage

        Examples
        --------
        >>> _, ax = BaseMap('mount_fuji').plot()
        >>> Relief(Example('mount_fuji').relief).plot(ax)

        """
        ax        = ax if ax is not None else plt.gca()
        window    = self.raster.read_window(MapAxes.window_for(ax, bbox), self.max_px)
        data, extent = window.plotea.to_masked(), window.plotea.extent
        dx, dy    = self.spacing_m(extent, data.shape)
        vert_exag = self.vert_exag if self.vert_exag is not None else self.vert_exag_for(data, dx, dy)
        grey      = self.grey(self.hillshaded(data, vert_exag=vert_exag, dx=dx, dy=dy))
        # A small box shows each 90 m pixel several points across, and matplotlib draws so
        # strong an enlargement nearest-neighbour: a mountain of squares. Bilinear blends them.
        smooth    = {'interpolation': 'bilinear'} if MapAxes.points_per_pixel(ax, extent, data.shape) > self.SMOOTH_ABOVE_PT else {}
        kwargs    = {'cmap': 'gray', 'vmin': 0, 'vmax': 1, 'zorder': self.zorder, 'regrid_shape': min(data.shape), **smooth, **kwargs}
        return MapAxes.imshow_on(ax, grey, extent, **kwargs)

    @staticmethod
    def shaded_colour(dem, cmap, norm=None, azdeg: float = 315.0, altdeg: float = 45.0, vert_exag: float = 1.0, dx: float = 1.0, dy: float = 1.0, blend_mode: str = 'hsv'):
        """
        Return an RGBA image of ``dem`` coloured by ``cmap`` and modulated by its own relief.

        The usual choice for a published elevation figure, because colour and relief answer
        different questions -- how high, and what shape -- and a reader wants both at once.
        :meth:`hillshaded` gives the shape alone, in grey.

        What it costs: an RGBA image carries no colormap and no norm, so matplotlib cannot
        build a colorbar from it. The ``norm`` passed in here is the one a caller must also
        give to the bar; :meth:`Raster.plot` does that for you.

        Parameters
        ----------
        dem : array-like
            Elevation grid. A masked array keeps its mask, and masked cells come back fully
            transparent rather than shaded, so nodata does not read as flat ground.
        cmap : str or Colormap
            The colours. A ``DiscreteCmap`` is not accepted: shading a classified raster
            moves its colours off their class values, which is the one thing a class
            colour must not do.
        norm : matplotlib.colors.Normalize, optional
            The value-to-colour mapping; the array's own range if None.
        azdeg, altdeg : float
            Illumination azimuth and altitude, in degrees.
        vert_exag : float
            Vertical exaggeration. With true ``dx``/``dy`` the relief of gentle terrain is
            barely visible at 1; 3 brings out a mountain range, and past about 10 the
            shading starts to invent texture that is not in the data.
        dx, dy : float
            Pixel spacing in the elevation's own units, as for :meth:`hillshaded`.
        blend_mode : str
            ``'hsv'``, ``'overlay'`` or ``'soft'``, passed to matplotlib's ``LightSource``.
            ``'soft'`` is the gentlest and ``'hsv'`` shows the most relief.

        Returns
        -------
        numpy.ndarray
            An ``(M, N, 4)`` RGBA array; draw it with ``imshow`` and no cmap.

        Examples
        --------
        >>> rgb = Relief.shaded_colour(dem, ContinuousCmap.land_terrain(), vert_exag=3, dx=90, dy=90)

        """
        if isinstance(cmap, DiscreteCmap):
            raise TypeError('shaded_colour needs a continuous colormap: shading a '
                            'DiscreteCmap moves each class off its own colour. Draw the '
                            'classes flat, or shade a continuous covariate instead.')
        arr    = np.ma.asarray(dem).astype(float)
        mask   = np.ma.getmaskarray(arr)
        # Filled flat before shading, as in hillshaded, so the coastline gets no false cliff.
        filled = arr.filled(np.ma.median(arr)) if mask.any() else np.asarray(arr)
        rgb    = LightSource(azdeg=azdeg, altdeg=altdeg).shade(filled, cmap=plt.get_cmap(cmap), norm=norm, vert_exag=vert_exag, dx=dx, dy=dy, blend_mode=blend_mode)
        rgb[..., 3] = np.where(mask, 0.0, rgb[..., 3])
        return rgb

    @staticmethod
    def spacing_m(extent, shape) -> tuple:
        """
        Pixel spacing ``(dx, dy)`` in metres for a lon/lat window of ``shape`` over ``extent``.

        Shading needs the spacing in metres to get slopes right; a lon/lat raster's own
        degrees would make a coarse grid look like a cliff face. dx uses the cosine of the
        mid-latitude, so a window over Lapland is not treated as one over Iberia.

        Examples
        --------
        >>> Relief.spacing_m((10, 15, 45, 50), (200, 200))

        """
        lon0, lon1, lat0, lat1 = extent
        mid = 0.5 * (lat0 + lat1)
        return ((lon1 - lon0) / shape[1] * 111320.0 * np.cos(np.radians(mid)), (lat1 - lat0) / shape[0] * 110540.0)

    @staticmethod
    def vert_exag_for(dem, dx: float, dy: float, at: float = 2.5, reference: float = 0.32, limits=(1.0, 6.0)) -> float:
        """
        A vertical exaggeration fitting the terrain: ``at`` for terrain as steep as ``reference``, more for gentler.

        Steepness is the 90th percentile of the slope (rise over run). Beskid Maly's, 0.32,
        looks right at 2.5; the exaggeration goes with the square root of the ratio, so Everest
        (1.0) gets 1.4 instead of shading black, the shields of Hawaii (0.18) 3.3 instead of
        nearly nothing, and a delta's flats the upper limit.

        Parameters
        ----------
        dem : numpy.ndarray or numpy.ma.MaskedArray
            Elevation, metres; masked or NaN cells are ignored.
        dx, dy : float
            Pixel size in metres.
        at, reference : float
            The exaggeration that suits a 90th-percentile slope of ``reference``.
        limits : tuple of float
            The smallest and largest exaggeration returned.

        Examples
        --------
        >>> Relief.vert_exag_for(dem, dx=60, dy=90)

        """
        values = np.ma.filled(np.ma.asarray(dem, dtype=float), np.nan)
        gy, gx = np.gradient(values, dy, dx)
        slope  = np.hypot(gx, gy)
        slope  = slope[np.isfinite(slope)]
        if slope.size == 0:
            return at
        steep  = float(np.percentile(slope, 90))
        if steep <= 0:
            return limits[1]
        return float(np.clip(at * math.sqrt(reference / steep), *limits))


@dataclass
class StreamRaster:
    """
    A stream raster drawn as rivers widening downstream: values are upstream areas, NaN off the streams.

    Read with ``'max'`` resampling, so a decimated read keeps every stream it crosses (an
    average or a nearest pick would break them into dashes), then drawn as an RGBA image
    whose line widths are in points, like a vector line's: see :meth:`rgba`.

    Parameters
    ----------
    raster : Raster
        Upstream area on the stream pixels, NaN elsewhere.
    color : str
        The one colour every stream is drawn in.
    width_range : tuple of float
        Line width in points of the smallest and of the largest stream in the window,
        log-spaced between them by upstream area.
    min_area : float, optional
        Leave out streams draining less than this, in the raster's unit (km2, say).
    max_px : int
        Decimation target for the read.
    zorder : float
        Below the lakes, so a river ends at a lake's shore rather than crossing it.

    Notes
    -----
    The axes' size on the figure sets how many pixels a point is, so draw after the figure
    has its final size.

    Examples
    --------
    >>> StreamRaster(Raster('upstream_area.tif'), min_area=20).plot(ax)

    """

    raster      : object
    color       : str   = BASEMAP_STYLE_DEFAULT.river
    width_range : tuple = (0.15, 1.2)
    min_area    : float = None
    max_px      : int   = 3000
    zorder      : float = ZORDER['streams']

    def __repr__(self):
        return f'StreamRaster({self.raster!r}, min_area={self.min_area})'

    @staticmethod
    def dilate(mask, radius: float):
        """
        Grow every True pixel of ``mask`` into a disc of ``radius`` pixels.

        Examples
        --------
        >>> StreamRaster.dilate(np.eye(5, dtype=bool), 1.5).sum()
        13

        """
        reach  = int(np.floor(radius))
        padded = np.pad(mask, reach)
        grown  = np.zeros_like(mask)
        rows, cols = mask.shape
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                if dy * dy + dx * dx <= radius * radius:
                    grown |= padded[reach + dy:reach + dy + rows, reach + dx:reach + dx + cols]
        return grown

    def plot(self, ax=None, bbox=None, **kwargs):
        """
        Draw the streams on ``ax`` (the current axes if None) and return the image.

        Parameters
        ----------
        ax : LonLatAxes, optional
        bbox : str or list or Bbox, optional
            Window to read; the axes' visible box on a map, else the whole raster, if None.
        **kwargs
            Passed to ``MapAxes.imshow_on``.

        Returns
        -------
        matplotlib.image.AxesImage

        Examples
        --------
        >>> StreamRaster(Raster('upstream_area.tif')).plot(ax)

        """
        ax     = ax if ax is not None else plt.gca()
        window = self.raster.read_window(MapAxes.window_for(ax, bbox), self.max_px, resampling='max')
        area, extent = window.plotea.to_masked(), window.plotea.extent
        if self.min_area is not None:
            area = np.ma.masked_less(area, self.min_area)
        rgba   = self.rgba(area, MapAxes.points_per_pixel(ax, extent, area.shape), color=self.color, width_range=self.width_range)
        kwargs = {'zorder': self.zorder, 'regrid_shape': min(area.shape), **kwargs}
        return MapAxes.imshow_on(ax, rgba, extent, **kwargs)

    @staticmethod
    def rgba(area, pt_per_px: float, color: str = BASEMAP_STYLE_DEFAULT.river, width_range=(0.15, 1.2)):
        """
        An RGBA image of a stream raster, each stream as wide as its upstream area says.

        A line width is a vector idea, so it is built here: each stream pixel's width in
        points is log-spaced between ``width_range`` by its upstream area, converted to
        pixels with ``pt_per_px``, and the pixel is grown into a disc of that width. A stream
        thinner than a pixel cannot be drawn thinner, so it is drawn fainter instead, its
        opacity standing in for its width -- the way anti-aliasing draws a hairline.

        Parameters
        ----------
        area : numpy.ma.MaskedArray
            Upstream area on the stream pixels; masked (or NaN) elsewhere.
        pt_per_px : float
            From :meth:`MapAxes.points_per_pixel`.
        color : str
            The one colour every stream is drawn in.
        width_range : tuple of float
            Width in points of the smallest and of the largest stream.

        Returns
        -------
        numpy.ndarray
            ``(rows, cols, 4)``, transparent off the streams.

        Examples
        --------
        >>> rgba = StreamRaster.rgba(area, pt_per_px=0.15)

        """
        values = np.ma.masked_invalid(np.ma.asarray(area, dtype=float))
        on     = ~np.ma.getmaskarray(values)
        rgba   = np.zeros(values.shape + (4,))
        rgba[..., :3] = to_rgb(color)
        if not on.any():
            return rgba
        rows, cols = np.nonzero(on)
        logs   = np.log10(np.clip(values.data[on], 1e-6, None))
        span   = (logs.min(), logs.max()) if logs.max() > logs.min() else (logs.min(), logs.min() + 1)
        radius = np.interp(logs, span, width_range) / 2 / pt_per_px
        # Half-pixel steps: few enough to grow each set of pixels once, fine enough that a
        # river widens smoothly downstream. Level 0 is everything narrower than a pixel.
        levels = np.where(radius < 0.5, 0.0, np.maximum(0.5, np.round(radius * 2) / 2))
        alpha  = np.zeros(values.shape)
        for level in np.unique(levels):
            chosen = levels == level
            if level == 0:
                # Narrower than a pixel: one pixel, as faint as the stream is thin.
                alpha[rows[chosen], cols[chosen]] = np.clip(2 * radius[chosen], 0.15, 1.0)
                continue
            hit = np.zeros(values.shape, dtype=bool)
            hit[rows[chosen], cols[chosen]] = True
            alpha = np.maximum(alpha, StreamRaster.dilate(hit, level))
        rgba[..., 3] = alpha
        return rgba
