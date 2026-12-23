"""
Coordinate reference systems (projections): ``Crs``, its presets, and ``Crs.from_any``, which resolves a ``crs=`` argument.

Notes
-----
The default follows the view. A regional map gets a Lambert azimuthal equal-area (LAEA)
projection centred on its box: equal-area, and least distorted where the map is. The whole
world gets Equal Earth, because a LAEA world is a disc whose antipode smears round the rim.
``Crs.laea_eu()`` (10 E, 52 N) is the fixed Europe preset, for panels that must share one
projection.

"""
import cartopy.crs as ccrs
from plotea.maps.rois import Bbox

__all__ = ['Crs']


class Crs:
    """
    Projections for maps: preset constructors, and ``Crs.from_any`` to coerce loose input into one.

    Notes
    -----
    ``Crs`` is never instantiated: its constructors return a bare cartopy ``ccrs.CRS``
    rather than a plotea wrapper, because the axes projection, ``transform=`` and
    ``to_crs`` all speak cartopy/pyproj CRSs directly, and wrapping would only force
    unwrapping at every call site. It keeps the projections reached through the same
    ``from_any`` verb as every other plotea value type.

    Examples
    --------
    >>> Crs.laea_eu()
    >>> Crs.laea_for('sardinia')
    >>> Crs.from_any(None)                      # -> Equal Earth, the world default
    >>> Crs.from_any(None, bbox='sardinia')     # -> LAEA centred on Sardinia

    """

    PRESETS = ('equal_earth', 'laea_eu')       # the names Crs.from_any accepts, besides 'laea'

    @classmethod
    def equal_earth(cls, central_longitude: float = 0.0) -> ccrs.EqualEarth:
        """
        Equal Earth projection -- plotea's whole-world default.

        Parameters
        ----------
        central_longitude : float
            Longitude at the centre of the map, in degrees.

        Examples
        --------
        >>> crs = Crs.equal_earth()
        >>> crs = Crs.equal_earth(central_longitude=10)

        """
        return ccrs.EqualEarth(central_longitude=central_longitude)

    @classmethod
    def from_any(cls, crs: str | ccrs.CRS | None, bbox=None) -> ccrs.CRS:
        """
        Coerce a preset name, a live cartopy CRS, or None into a cartopy CRS.

        Parameters
        ----------
        crs : str or cartopy.crs.CRS or None
            A name in ``Crs.PRESETS`` ('equal_earth', 'laea_eu'); 'laea' for a Lambert
            azimuthal equal-area centred on ``bbox``; an existing cartopy CRS, returned
            unchanged; or None for the default, which depends on the view.
        bbox : str or list or Bbox, optional
            The view. With one, the default is 'laea' centred on it: equal-area, and least
            distorted where the map is. Without one (the whole world), Equal Earth.

        Returns
        -------
        cartopy.crs.CRS

        Raises
        ------
        KeyError
            If ``crs`` is an unknown preset name.
        TypeError
            If ``crs`` is not a string, a cartopy CRS, or None.
        ValueError
            If ``crs`` is 'laea' and there is no regional ``bbox`` to centre it on.

        Examples
        --------
        >>> Crs.from_any('equal_earth')
        >>> Crs.from_any('laea', bbox=[8.1, 38.85, 9.85, 41.3])

        """
        if crs is None:
            crs = 'equal_earth' if bbox is None or Bbox.from_any(bbox).extent is None else 'laea'
        if isinstance(crs, ccrs.CRS):
            return crs
        if crs == 'laea':
            return cls.laea_for(bbox)
        if isinstance(crs, str):
            if crs not in cls.PRESETS:
                raise KeyError(f"unknown CRS preset {crs!r}; known presets: {', '.join(sorted([*cls.PRESETS, 'laea']))}")
            return getattr(cls, crs)()
        raise TypeError(f'unknown CRS type {type(crs).__name__}')

    @classmethod
    def laea(cls, lon: float, lat: float) -> ccrs.LambertAzimuthalEqualArea:
        """
        Lambert azimuthal equal-area projection centred on (lon, lat).

        Parameters
        ----------
        lon, lat : float
            Longitude and latitude of the projection centre, in degrees.

        Examples
        --------
        >>> crs = Crs.laea(10, 52)

        """
        return ccrs.LambertAzimuthalEqualArea(central_longitude=lon, central_latitude=lat)

    @classmethod
    def laea_eu(cls) -> ccrs.LambertAzimuthalEqualArea:
        """
        Lambert azimuthal equal-area centred on Europe (10 E, 52 N).

        Examples
        --------
        >>> crs = Crs.laea_eu()

        """
        return cls.laea(10, 52)

    @classmethod
    def laea_for(cls, bbox) -> ccrs.LambertAzimuthalEqualArea:
        """
        Lambert azimuthal equal-area centred on a box: the regional default.

        Raises
        ------
        ValueError
            For the whole world, which has no centre.

        Examples
        --------
        >>> crs = Crs.laea_for('mount_fuji')
        >>> crs = Crs.laea_for([8.1, 38.85, 9.85, 41.3])

        """
        extent = Bbox.from_any(bbox).extent if bbox is not None else None
        if extent is None:
            raise ValueError("a LAEA is centred on the view, and the whole world has no centre; "
                             "pass a regional bbox, or a CRS such as 'equal_earth'")
        return cls.laea(0.5 * (extent[0] + extent[1]), 0.5 * (extent[2] + extent[3]))
