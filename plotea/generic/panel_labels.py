"""
Panel labels -- the bold ``a``, ``b``, ``c`` tags that identify subplots in a figure.

"""
from dataclasses import dataclass

__all__ = ['PanelLabel']


@dataclass
class PanelLabel:
    """
    A bold panel tag (e.g. 'a') in a corner of an axes, placed in axes coordinates.

    Parameters
    ----------
    text : str
        The tag, e.g. 'a'.
    loc : str
        Corner: 'upper left', 'upper right', 'lower left' or 'lower right'.
    pad : float
        Inset from the corner, as a fraction of the axes.
    fontsize : float
        Tag font size in points.
    weight : str
        Font weight; bold by default.
    box : bool
        Draw a faint white background box behind the tag for legibility on busy maps.
    zorder : float
        Drawing order: above the map.

    Notes
    -----
    Positioned via ``transform=ax.transAxes``; on a plotea ``LonLatAxes`` that
    explicit transform is what keeps the tag in the corner rather than being read
    as a lon/lat point.

    Examples
    --------
    >>> PanelLabel('a').plot(ax)
    >>> PanelLabel('b', loc='upper right').plot(ax_zoom)

    """

    text     : str
    loc      : str   = 'upper left'
    pad      : float = 0.03
    fontsize : float = 11
    weight   : str   = 'bold'
    box      : bool  = True
    zorder   : float = 6

    def __repr__(self):
        return f'PanelLabel({self.text!r}, loc={self.loc!r})'

    def plot(self, ax, **kwargs):
        """
        Draw the tag on ``ax`` and return the text artist; ``kwargs`` go to ``ax.text``.

        Examples
        --------
        >>> PanelLabel('a').plot(ax, color='white')

        """
        x    = self.pad if 'left' in self.loc else 1.0 - self.pad
        y    = 1.0 - self.pad if 'upper' in self.loc else self.pad
        ha   = 'left' if 'left' in self.loc else 'right'
        va   = 'top' if 'upper' in self.loc else 'bottom'
        bbox = dict(boxstyle='square,pad=0.2', facecolor='white', edgecolor='none', alpha=0.7) if self.box else None
        return ax.text(x, y, self.text, transform=ax.transAxes, ha=ha, va=va, fontsize=self.fontsize, fontweight=self.weight, bbox=bbox, zorder=self.zorder, **kwargs)
