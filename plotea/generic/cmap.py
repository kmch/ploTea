"""
Colour schemes: what a colormap means, not only which colours it holds.

``ContinuousCmap`` and ``DiscreteCmap`` are the two kinds of scheme: a measured quantity with
its centre or log scale, and a classified raster with its class values and names. The named
schemes are their alternative constructors -- ``ContinuousCmap.soil_ph()``,
``DiscreteCmap.esa_worldcover()`` -- and ``DiscreteCmap.from_bounds`` bands any quantity by
boundaries you give.

"""
from dataclasses import dataclass
from matplotlib.colors import BoundaryNorm, Colormap, LinearSegmentedColormap, ListedColormap, Normalize, SymLogNorm, TwoSlopeNorm, from_levels_and_colors
import matplotlib.pyplot as plt
import numpy as np

__all__ = ['ContinuousCmap', 'DiscreteCmap']


@dataclass(frozen=True)
class ContinuousCmap:
    """
    A measured quantity's colour scheme: a colormap, and how its values map onto it.

    The continuous twin of :class:`DiscreteCmap`. A colormap alone is not a scheme -- soil pH
    needs its neutral point in the middle of the bar and population needs a logarithmic one,
    and a caller passing ``cmap='RdYlBu'`` has nowhere to say so.

    ``center`` and ``log`` are kept as *intentions* rather than as a built ``Normalize``,
    because a norm has to know the data. ``TwoSlopeNorm(vcenter=0)`` raises on a raster whose
    values never reach zero, which is an ordinary thing for a window of one island to do, so
    the norm is built per raster and quietly falls back to a linear one where the data does
    not straddle the centre. Pass ``norm`` to override all of that.

    Parameters
    ----------
    cmap : str or Colormap
    center : float, optional
        The value to put at the middle of the bar: 0 for a temperature in Celsius, 70 for a
        pH stored as pH x 10.
    log : bool, optional
        Logarithmic, for a quantity spanning orders of magnitude. Zero and negative values
        are kept rather than dropped, by way of a symmetric log scale.
    norm : matplotlib.colors.Normalize, optional
        An explicit norm, which overrides ``center`` and ``log``.
    label : str, optional
        What the quantity is, for the colorbar.
    unit : str, optional
        The unit the bar is labelled in, *after* ``scale`` -- so metres for an elevation
        stored in centimetres and drawn with ``scale=0.01``. Where the stored unit is kept,
        the label says so: ``'pH x 10'``.
    scale : float, optional
        Multiply the values by this before drawing, GDAL's own ``physical = raw * scale``.
        **Only for a band that declares no scale of its own**: a declared one is already
        applied by the read, and setting both multiplies twice -- a class proportion stored
        as int16 with ``scale=0.0001`` comes back as 0 to 1 and a second 0.0001 makes the
        whole map read as zero. This is for the case nothing declares, such as an elevation
        in centimetres whose band says nothing, where it is better than a bar reading 181703
        for a mountain 1817 m high.

    Examples
    --------
    >>> ContinuousCmap('RdYlBu', center=70, label='Soil pH', unit='pH x 10')
    >>> raster.plot(cmap=ContinuousCmap('inferno', log=True, label='Population'))

    """

    cmap   : object
    center : float     = None
    log    : bool      = False
    norm   : Normalize = None
    label  : str       = None
    unit   : str       = None
    scale  : float     = 1.0

    def __repr__(self):
        name = self.cmap if isinstance(self.cmap, str) else getattr(self.cmap, 'name', type(self.cmap).__name__)
        return f'ContinuousCmap({name!r}, label={self.label!r}, unit={self.unit!r})'

    @classmethod
    def bdod(cls) -> 'ContinuousCmap':
        """
        Soil bulk density: dense soil dark, light soil pale.

        SoilGrids stores it in centigrams per cubic centimetre, so 130 is 1.3 g/cm3.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.bdod())

        """
        return cls('copper_r', label='Bulk density', unit='cg/cm3')

    @classmethod
    def clay(cls) -> 'ContinuousCmap':
        """
        Soil clay content, in SoilGrids' grams per kilogram -- 470 is 47 %.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.clay())

        """
        return cls('Oranges', label='Clay content', unit='g/kg')

    @classmethod
    def distance_to_outlet(cls) -> 'ContinuousCmap':
        """
        Distance down the network to the sea, logarithmic, near the sea blue and far from it red.

        A rainbow rather than a sequential ramp, and linear rather than logarithmic: nearly every
        cell is tens to hundreds of kilometres from the sea, so both a darkening ramp and a log
        scale put the whole continent in one colour and show nothing.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.distance_to_outlet())

        """
        return cls('turbo', label='Distance to outlet', unit='m')

    @classmethod
    def elevation(cls, unit='m') -> 'ContinuousCmap':
        """
        Land elevation on the terrain ramp, lowlands green and summits white.

        Parameters
        ----------
        unit : str, optional
            What the values are stored in, for the bar. Metres by default -- but see
            :meth:`ContinuousCmap.elevation_cm`, because that default is wrong more often than it looks.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.elevation())

        """
        return cls(cls.land_terrain(), label='Elevation', unit=unit)

    @classmethod
    def elevation_cm(cls) -> 'ContinuousCmap':
        """
        Land elevation stored in **centimetres**, drawn in metres.

        A separate builder rather than an argument, because the unit is the whole point: the same
        island comes twice, once as a float32 DEM in metres reaching 1819 and once as an int32
        covariate in centimetres reaching 181703, and nothing on either band declares a scale. So
        the hundred lives here, and both come out as metres on the same bar.

        Examples
        --------
        >>> ContinuousCmap.elevation_cm().scale
        0.01

        """
        return cls(cls.land_terrain(), label='Elevation', unit='m', scale=0.01)

    @classmethod
    def flow_accumulation(cls) -> 'ContinuousCmap':
        """
        Upstream cells draining through each cell, logarithmic: a trunk river is six orders above a hillslope.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.flow_accumulation())

        """
        return cls('Blues', label='Flow accumulation', unit='cells', log=True)

    @staticmethod
    def land_terrain() -> 'Colormap':
        """
        The matplotlib ``terrain`` colormap with its blue underwater low end trimmed off: a colormap, not a scheme.

        For plotting land elevation, so lowlands read green rather than the bathymetry blue that
        ``terrain`` puts at its bottom. A continuous ``Colormap`` (not a ``DiscreteCmap``).

        Returns
        -------
        matplotlib.colors.Colormap

        Examples
        --------
        >>> ax.imshow(dem, cmap=ContinuousCmap.land_terrain())

        """
        base = plt.get_cmap('terrain')
        return LinearSegmentedColormap.from_list('land_terrain', base(np.linspace(0.25, 1.0, 256)))

    @classmethod
    def latitude(cls) -> 'ContinuousCmap':
        """
        Latitude as a covariate: south pale, north dark, with no quantity implied.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.latitude())

        """
        return cls('YlGnBu', label='Latitude', unit='°N')

    @classmethod
    def livestock(cls) -> 'ContinuousCmap':
        """
        Livestock density, logarithmic: a few herds carry most of the range.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.livestock())

        """
        return cls('YlOrRd', label='Livestock density', log=True)

    @classmethod
    def longest_upstream_distance(cls) -> 'ContinuousCmap':
        """
        Longest flow path above each cell, logarithmic like the other two network distances.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.longest_upstream_distance())

        """
        return cls('viridis', label='Longest upstream distance', unit='m', log=True)

    @classmethod
    def longitude(cls) -> 'ContinuousCmap':
        """
        Longitude as a covariate, diverging about the prime meridian so west and east read apart.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.longitude())

        """
        return cls('PuOr', label='Longitude', unit='°E', center=0)

    def norm_for(self, values):
        """
        The norm to draw these values with: explicit, diverging, logarithmic or none.

        Parameters
        ----------
        values : numpy.ndarray or numpy.ma.MaskedArray
            The data about to be drawn; only its finite extremes are used.

        Returns
        -------
        matplotlib.colors.Normalize or None
            None means "linear, limits from the data", which is matplotlib's own default.

        Examples
        --------
        >>> ContinuousCmap('RdYlBu', center=70).norm_for(values)

        """
        if self.norm is not None:
            return self.norm
        finite = np.asarray(values[np.isfinite(values)] if not np.ma.isMaskedArray(values)
                            else values.compressed())
        if finite.size == 0:
            return None
        low, high = float(finite.min()), float(finite.max())
        if self.center is not None:
            # Only where the data actually spans the centre. Otherwise a diverging bar would
            # show one half of itself, which says "all of this is on one side" far less
            # clearly than a plain ramp does.
            if low < self.center < high:
                return TwoSlopeNorm(vcenter=self.center, vmin=low, vmax=high)
            return None
        if self.log:
            # Symmetric rather than plain log: these counts include zeros, and LogNorm masks
            # every one of them, turning "nobody lives here" into "no data".
            return SymLogNorm(linthresh=1, vmin=low, vmax=high)
        return None

    @classmethod
    def population(cls) -> 'ContinuousCmap':
        """
        People per cell, logarithmic and keeping the empty cells.

        A city is four orders of magnitude above a hamlet, so a linear bar shows the city and
        nothing else. Zeros survive the log, because "nobody lives here" is a measurement.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.population())

        """
        return cls('inferno', label='Population', unit='people per cell', log=True)

    @classmethod
    def precipitation(cls, label='Precipitation') -> 'ContinuousCmap':
        """
        Precipitation in millimetres: dry pale, wet deep blue.

        Parameters
        ----------
        label : str, optional
            Which precipitation. The WorldClim bioclimatic set holds several, and they share a
            ramp so they can be compared against each other -- but not a caption, since a map of
            the wettest quarter and one of the driest are opposite halves of the year.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.precipitation())

        """
        return cls('YlGnBu', label=label, unit='mm')

    @classmethod
    def precipitation_annual(cls) -> 'ContinuousCmap':
        """
        WorldClim bio12: total precipitation over the year.

        Examples
        --------
        >>> ContinuousCmap.precipitation_annual().label
        'Annual precipitation'

        """
        return cls.precipitation('Annual precipitation')

    @classmethod
    def precipitation_driest_quarter(cls) -> 'ContinuousCmap':
        """
        WorldClim bio17: precipitation of the driest quarter.

        Examples
        --------
        >>> ContinuousCmap.precipitation_driest_quarter().label
        'Precipitation of driest quarter'

        """
        return cls.precipitation('Precipitation of driest quarter')

    @classmethod
    def precipitation_wettest_quarter(cls) -> 'ContinuousCmap':
        """
        WorldClim bio16: precipitation of the wettest quarter.

        Examples
        --------
        >>> ContinuousCmap.precipitation_wettest_quarter().label
        'Precipitation of wettest quarter'

        """
        return cls.precipitation('Precipitation of wettest quarter')

    @classmethod
    def ruggedness(cls) -> 'ContinuousCmap':
        """
        Terrain ruggedness index, flat pale and broken dark.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.ruggedness())

        """
        return cls('GnBu', label='Terrain ruggedness', unit='index x 100')

    @classmethod
    def sand(cls) -> 'ContinuousCmap':
        """
        Soil sand content, in grams per kilogram.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.sand())

        """
        return cls('YlOrBr', label='Sand content', unit='g/kg')

    @classmethod
    def seasonality(cls) -> 'ContinuousCmap':
        """
        Precipitation seasonality, the coefficient of variation across the months.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.seasonality())

        """
        return cls('viridis', label='Precipitation seasonality', unit='CV')

    @classmethod
    def sediment_thickness(cls, label='Sediment thickness') -> 'ContinuousCmap':
        """
        Soil and sedimentary deposit thickness in metres, thin pale and thick dark.

        Parameters
        ----------
        label : str, optional
            Which thickness. A dataset may hold several -- an average over all terrain and one
            restricted to valley bottoms -- and they share a ramp so they can be compared, but
            two maps captioned alike are two maps nobody can tell apart.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.sediment_thickness('Average sediment thickness'))

        """
        return cls('pink_r', label=label, unit='m')

    @classmethod
    def slope(cls) -> 'ContinuousCmap':
        """
        Terrain slope, gentle pale and steep red.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.slope())

        """
        return cls('YlOrRd', label='Slope', unit='degrees x 100')

    @classmethod
    def soil_carbon(cls) -> 'ContinuousCmap':
        """
        Soil organic carbon, logarithmic: peat is an order of magnitude above mineral soil.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.soil_carbon())

        """
        return cls('YlGn', label='Soil organic carbon', unit='dg/kg', log=True)

    @classmethod
    def soil_ph(cls) -> 'ContinuousCmap':
        """
        Soil pH, diverging about neutral -- acid red, alkaline blue.

        SoilGrids stores pH multiplied by ten, so neutral is 70 and the centre is set there. On a
        window that is acid throughout, the scheme falls back to a plain ramp rather than showing
        half a bar.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.soil_ph())

        """
        return cls('RdYlBu', label='Soil pH', unit='pH x 10', center=70)

    @classmethod
    def temperature(cls) -> 'ContinuousCmap':
        """
        Air temperature in Celsius, diverging about freezing.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.temperature())

        """
        return cls('RdBu_r', label='Mean annual temperature', unit='C', center=0)

    @classmethod
    def temperature_range(cls) -> 'ContinuousCmap':
        """
        Annual temperature range: an interval, so sequential rather than diverging.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.temperature_range())

        """
        return cls('magma', label='Annual temperature range', unit='C')

    @classmethod
    def upstream_area(cls) -> 'ContinuousCmap':
        """
        Upstream drainage area of a stream pixel, logarithmic: a trunk river drains thousands of km2.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.upstream_area())

        """
        return cls('Blues', label='Upstream area', unit='km$^2$', log=True)

    @classmethod
    def wetness_index(cls) -> 'ContinuousCmap':
        """
        Topographic wetness index, dry pale and converging purple.

        Examples
        --------
        >>> raster.plot(cmap=ContinuousCmap.wetness_index())

        """
        return cls('BuPu', label='Topographic wetness index', unit='index x 100')


@dataclass(frozen=True)
class DiscreteCmap:
    """
    A discrete colour scheme for a classified raster: cmap + norm + class values/labels.

    Parameters
    ----------
    cmap : matplotlib.colors.Colormap
        Listed colormap, one colour per class.
    norm : matplotlib.colors.Normalize
        Boundary norm mapping class values to their colours.
    values : list of int
        The class codes, in colormap order -- use as colorbar ticks.
    labels : list of str
        Human-readable class names matching ``values`` -- use as tick labels.
    label : str, optional
        What the classification *is*, for the bar's own label: the class names say which
        class, and this says which scheme they belong to.

    Examples
    --------
    >>> scheme = DiscreteCmap.esa_worldcover()
    >>> im = ax.imshow(lulc, cmap=scheme.cmap, norm=scheme.norm)
    >>> cb = fig.colorbar(im); cb.set_ticks(scheme.values); cb.set_ticklabels(scheme.labels)

    """

    cmap   : Colormap
    norm   : Normalize
    values : list
    labels : list
    label  : str = None

    def __repr__(self):
        return f'DiscreteCmap(label={self.label!r}, classes={len(self.values)})'

    @classmethod
    def binary_mask(cls, label=None) -> 'DiscreteCmap':
        """
        A two-class mask: absent pale, present green.

        Parameters
        ----------
        label : str, optional
            What the mask is of, for the bar -- "Tree cover", "Stream network".

        Examples
        --------
        >>> raster.plot(cmap=DiscreteCmap.binary_mask('Tree cover'))

        """
        cmap, norm = from_levels_and_colors([-0.5, 0.5, 1.5],
                                            [(0.93, 0.93, 0.93), (0.18, 0.49, 0.20)])
        return cls(cmap, norm, [0, 1], ['Absent', 'Present'], label=label)

    @classmethod
    def esa_worldcover(cls) -> 'DiscreteCmap':
        """
        ESA WorldCover land-cover colour scheme (official class colours).

        Returns
        -------
        DiscreteCmap
            The 11 land-cover classes (Tree .. Moss) with their official colours.

        Examples
        --------
        >>> DiscreteCmap.esa_worldcover().labels[0]
        'Tree'

        """
        values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]
        colors = ['#006400', '#ffbb22', '#ffff4c', '#f096ff', '#fa0000', '#b4b4b4',
                  '#f0f0f0', '#0064c8', '#0096a0', '#00cf75', '#fae6a0']
        labels = ['Tree', 'Shrub', 'Grass', 'Crop', 'Built', 'Bare', 'Snow/ice',
                  'Water', 'Wetland', 'Mangrove', 'Moss']
        levels = [5, 15, 25, 35, 45, 55, 65, 75, 85, 92.5, 97.5, 102.5]   # class-centred boundaries
        cmap, norm = from_levels_and_colors(levels, colors)
        return cls(cmap, norm, values, labels, label='Land cover')

    @classmethod
    def from_bounds(cls, bounds=None, sample=None, n: int = 4, cmap: str = 'Reds', low: float = 0.15, label: str = None) -> 'DiscreteCmap':
        """
        A banded scheme with ``len(bounds) + 1`` colour bands, for values classed by boundaries.

        Pass the class boundaries with ``bounds``, or derive them from a data ``sample`` as
        ``n`` equal-count quantile bands. With neither, four Reds bands split at 2, 5 and 10,
        the look of an exposure or hazard map. The boundaries come in as data, so the scheme
        carries no domain thresholds of its own.

        Parameters
        ----------
        bounds : sequence of float, optional
            The class boundaries (strictly increasing). ``k`` boundaries give ``k + 1``
            bands: below the first, between each pair, and above the last.
        sample : array-like, optional
            A data sample; when ``bounds`` is None the boundaries become its interior
            ``n``-quantiles.
        n : int
            Number of bands to derive from ``sample`` (ignored when ``bounds`` is given).
        cmap : str
            Any matplotlib colormap name to sample the band colours from (e.g. 'Reds').
        low : float
            Where in the colormap the lightest band starts (0-1); raising it drops the
            palest tints so the first band still reads as colour, not white.
        label : str, optional
            What the classified quantity is, for the bar.

        Returns
        -------
        DiscreteCmap
            Its ``values`` are the boundaries, where a bar puts its ticks, and its ``labels``
            the same boundaries as text.

        Notes
        -----
        ``k`` boundaries give ``k + 1`` bands: the interior ``k - 1`` are the listed colours,
        and the open-ended below-first and above-last bands are carried by the colormap's
        ``set_under``/``set_over`` colours. ``Colorbar.attach_discrete`` draws all of them as
        equal blocks.

        Examples
        --------
        >>> scheme = DiscreteCmap.from_bounds()                       # 4 Reds bands at 2/5/10
        >>> scheme = DiscreteCmap.from_bounds(bounds=[1, 25, 50, 100])
        >>> scheme = DiscreteCmap.from_bounds(sample=df.obs_value, n=5, cmap='YlOrRd')
        >>> ax.scatter(x, y, c=v, cmap=scheme.cmap, norm=scheme.norm)

        """
        if bounds is None:
            if sample is not None:
                qs     = np.linspace(0.0, 1.0, n + 1)[1:-1]
                bounds = list(np.quantile(np.asarray(sample, dtype=float), qs))
            else:
                bounds = [2.0, 5.0, 10.0]
        bounds = [float(b) for b in bounds]
        if len(bounds) < 2:
            raise ValueError(f'a banded scheme needs at least 2 boundaries (3 bands); got {bounds!r}')
        colours = plt.get_cmap(cmap)(np.linspace(low, 1.0, len(bounds) + 1))
        # The interior bands are the listed colours; the open-ended end bands are under and over.
        banded = ListedColormap(colours[1:-1]).with_extremes(under=colours[0], over=colours[-1])
        norm   = BoundaryNorm(bounds, ncolors=banded.N)
        return cls(banded, norm, bounds, [f'{b:g}' for b in bounds], label=label)

    @classmethod
    def koeppen_geiger(cls) -> 'DiscreteCmap':
        """
        Köppen-Geiger climate-classification colour scheme (Beck et al. 2018 standard colours).

        Returns
        -------
        DiscreteCmap
            The 30 climate classes (Af .. EF) with the Beck et al. (2018) standard colours.

        Examples
        --------
        >>> DiscreteCmap.koeppen_geiger().labels[14]
        'Cfb'

        """
        labels = ['Af', 'Am', 'Aw', 'BWh', 'BWk', 'BSh', 'BSk', 'Csa', 'Csb', 'Csc',
                  'Cwa', 'Cwb', 'Cwc', 'Cfa', 'Cfb', 'Cfc', 'Dsa', 'Dsb', 'Dsc', 'Dsd',
                  'Dwa', 'Dwb', 'Dwc', 'Dwd', 'Dfa', 'Dfb', 'Dfc', 'Dfd', 'ET', 'EF']
        rgb = [(0, 0, 255), (0, 120, 255), (70, 170, 250), (255, 0, 0), (255, 150, 150),
               (245, 165, 0), (255, 220, 100), (255, 255, 0), (200, 200, 0), (150, 150, 0),
               (150, 255, 150), (100, 200, 100), (50, 150, 50), (200, 255, 80), (100, 255, 80),
               (50, 200, 0), (255, 0, 255), (200, 0, 200), (150, 50, 150), (150, 100, 150),
               (170, 175, 255), (90, 120, 220), (75, 80, 180), (50, 0, 135), (0, 255, 255),
               (55, 200, 255), (0, 125, 125), (0, 70, 95), (178, 178, 178), (102, 102, 102)]
        colors = [(r / 255, g / 255, b / 255) for r, g, b in rgb]
        values = list(range(1, 31))
        levels = [c - 0.5 for c in values] + [30.5]
        cmap, norm = from_levels_and_colors(levels, colors)
        return cls(cmap, norm, values, labels, label='Koppen-Geiger class')
