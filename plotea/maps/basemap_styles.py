"""
Basemap styles: fill colours and line weights for the map layers.

In the ``BaseMap`` flow this module is the ``style`` resolver: ``BasemapStyle.from_any``
turns a style name ('default', 'relief', 'under_raster'), an existing ``BasemapStyle`` or
None into the record the drawing reads its colours and line widths from.

Notes
-----
``BasemapStyle`` is a frozen data record and the ``BASEMAP_STYLE_*`` constants are
ready-made instances; ``dataclasses.replace`` derives a variant of one. ``ZORDER`` is the
drawing order of the map layers, which each layer class takes its default from.

"""
from dataclasses import dataclass, replace

__all__ = ['BASEMAP_STYLE_DEFAULT', 'BASEMAP_STYLE_RELIEF', 'BASEMAP_STYLE_UNDER_RASTER', 'BasemapStyle', 'ZORDER']


@dataclass(frozen=True)
class BasemapStyle:
    """
    Fill colours and line weights for the basemap layers. A frozen data record.

    Parameters
    ----------
    land, ocean : str
        Fill colours for the land and ocean polygons.
    coastline, border : str
        Line colours for coastlines and country borders.
    coastline_width, border_width : float
        Line widths in points.
    border_linestyle : str
        Matplotlib line style of the country borders: dash-dot, so a border never reads as a
        river, a coastline or a graticule line.
    graticule : str
        Colour of the lon/lat gridlines.
    graticule_width : float
        Gridline width in points.
    lake : str
        Fill colour of lakes; the ocean's, so all water reads as one.
    river : str
        Colour of rivers, drawn from vectors or from a stream raster.

    Examples
    --------
    >>> BASEMAP_STYLE_DEFAULT.river
    '#3b7bbf'
    >>> from dataclasses import replace
    >>> thick_borders = replace(BASEMAP_STYLE_DEFAULT, border_width=0.8)

    """
    land             : str   = 'white'
    ocean            : str   = 'whitesmoke'
    coastline        : str   = '#333333'
    coastline_width  : float = 0.5
    border           : str   = '#666666'
    border_width     : float = 0.4
    border_linestyle : str   = '-.'
    graticule        : str   = 'grey'
    graticule_width  : float = 0.4
    lake             : str   = '#cfe1f2'
    river            : str   = '#3b7bbf'

    def __repr__(self):
        return f'BasemapStyle(land={self.land!r}, ocean={self.ocean!r}, river={self.river!r})'

    @classmethod
    def from_any(cls, style: 'str | BasemapStyle | None') -> 'BasemapStyle':
        """
        Coerce a style name, a ``BasemapStyle`` instance, or None into a ``BasemapStyle``.

        Parameters
        ----------
        style : str or BasemapStyle or None
            A key of the style table ('default', 'relief', 'under_raster'); an existing
            ``BasemapStyle``, returned unchanged; or None for the default.

        Returns
        -------
        BasemapStyle

        Raises
        ------
        KeyError
            If ``style`` is an unknown style name.
        TypeError
            If ``style`` is not a string, a ``BasemapStyle``, or None.

        Examples
        --------
        >>> BasemapStyle.from_any('default') is BASEMAP_STYLE_DEFAULT
        True
        >>> BasemapStyle.from_any(None) is BASEMAP_STYLE_DEFAULT
        True

        """
        if style is None:
            return BASEMAP_STYLE_DEFAULT
        if isinstance(style, BasemapStyle):
            return style
        if isinstance(style, str):
            try:
                return _STYLES[style]
            except KeyError:
                known = ', '.join(sorted(_STYLES))
                raise KeyError(f'unknown style {style!r}; known styles: {known}') from None
        raise TypeError(f'unknown style type {type(style).__name__}')


BASEMAP_STYLE_DEFAULT = BasemapStyle(
    land='darkgrey', ocean='#cfe1f2',
    coastline='#8c8c8c', coastline_width=1,
    border='white', border_width=1,
    graticule='white', graticule_width=1,
)

# Under shaded relief: the land fill only shows where the relief has no data, white borders
# read on any grey, and the graticule is dark, because a pale one vanishes over the relief.
BASEMAP_STYLE_RELIEF = replace(BASEMAP_STYLE_DEFAULT, land='#d9d9d9', coastline='#5f5f5f',
                               coastline_width=0.6, graticule='0.3', graticule_width=0.5)

# The backdrop for a raster drawn on top: grey land and blue ocean show through wherever the
# raster has nodata, so what is missing reads as ground rather than as a hole, and the
# graticule is dark enough to be seen over pale data.
BASEMAP_STYLE_UNDER_RASTER = replace(BASEMAP_STYLE_DEFAULT, land='#d9d9d9', graticule='black',
                                     border='white')

_STYLES = {'default': BASEMAP_STYLE_DEFAULT, 'relief': BASEMAP_STYLE_RELIEF, 'under_raster': BASEMAP_STYLE_UNDER_RASTER}

# The drawing order of the map layers, in one place. Each layer class takes its default zorder
# from here, so a layer drawn on the axes after BaseMap.plot() lands where it would inside it.
# The relief sits over the land fill and under the coastline and borders; the streams under the
# lakes, so a river ends at a lake's shore; the scale bar and panel labels (zorder 6, in
# plotea.generic) above everything.
ZORDER = {'land': 0, 'ocean': 0, 'relief': 0.5, 'raster': 0.5, 'coastline': 1, 'borders': 1, 'streams': 2.2, 'lakes': 2.4, 'graticules': 2, 'points': 3}
