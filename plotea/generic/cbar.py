"""
``Colorbar`` -- one colorbar treatment shared by every figure, maps and sections alike, so they match.

Notes
-----
Two things a bare ``fig.colorbar(mappable, ax=ax)`` gets wrong on a map.

Its height is a guess. A map axes has a fixed aspect ratio -- it must, or the geography
distorts -- so the axes rarely fills the box matplotlib allocated it, and a colorbar sized
from that box overshoots the drawn map, often badly. ``shrink=`` is the usual response and
is a fudge: the right value depends on the data's aspect and changes whenever the view
does.

And its tick labels are formatted per figure, so one panel reads 0.05 and the next
5e-02. Fixing the formatter once here is what makes a set of figures look like a set.

"""
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, SymLogNorm
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from plotea.log import get_logger

__all__ = ['Colorbar']

_log = get_logger(__name__)


class Colorbar:
    """
    How a colorbar is attached to a map axes and how its numbers are written.

    Stateless; call :meth:`attach`.

    Examples
    --------
    >>> Colorbar.attach(mesh, ax, label='Radiance (mW m-2 sr-1 nm-1)')

    """

    @staticmethod
    def attach(mappable, ax, label='', width='3%', pad=0.02, labelsize=8, ticksize=7, powerlimits=(-3, 4), orientation='vertical', rect=None):
        """
        Add a colorbar whose height matches the drawn map exactly, and return it.

        Parameters
        ----------
        mappable
            What to take the colours from, e.g. the artist returned by ``pcolormesh``.
        ax
            The map axes to sit beside.
        width : str
            Bar thickness as a percentage of the axes width, or of its height for a
            horizontal bar.
        pad : float
            Gap between map and bar, in axes-width fractions, or axes-height fractions for
            a horizontal bar. A horizontal bar under a map with graticule labels needs about
            0.08 to clear them.
        powerlimits : tuple of int
            Decade range kept in plain digits. Outside it the ticks switch to a shared
            ``x10^n`` offset rather than each carrying an exponent. See
            :meth:`format_ticks`.
        rect : tuple of float, optional
            ``(x, y, w, h)`` in axes fractions, for a bar placed exactly. Outside the map
            when None, which is the default because a bar inside it covers data -- and where
            the free corner is depends on what the map happens to show. A rect inside the
            axes, such as ``(0.04, 0.90, 0.30, 0.02)``, is how an overview map carries its
            bar in a corner instead.

        Returns
        -------
        matplotlib.colorbar.Colorbar

        Notes
        -----
        The bar is an inset axes anchored to ``ax.transAxes``, so it is positioned against
        the axes' own coordinate system rather than against the box matplotlib reserved.
        On a fixed-aspect map those two differ, which is exactly why ``shrink=`` never
        quite lands. Anchoring instead means the bar tracks the map through any later
        change of view or figure size. A ``rect`` is anchored the same way, so a bar placed
        inside the map stays put as well.

        The map is left as the current axes, not the bar. Creating an inset makes it
        current, which would silently redirect the next pyplot call onto a strip a few
        pixels wide.

        Examples
        --------
        >>> Colorbar.attach(image, ax, label='Pixels per cell')
        >>> Colorbar.attach(image, ax, orientation='horizontal', rect=(0.04, 0.9, 0.3, 0.02))

        """
        horizontal = orientation == 'horizontal'
        if rect is not None:
            anchor = tuple(rect)
        else:
            # The anchor box is the bar itself, so its thickness is a fraction of the axes
            # directly. Taken as a percentage of a box already 0.05 of the axes high, as
            # horizontal bars once were, '3%' left a hairline.
            thick  = float(str(width).rstrip('%')) / 100
            anchor = (0.0, -pad - thick, 1, thick) if horizontal else (1 + pad, 0.0, thick, 1)
        cax = inset_axes(
            ax,
            width         = '100%',
            height        = '100%',
            loc           = 'lower left',
            bbox_to_anchor= anchor,
            bbox_transform= ax.transAxes,
            borderpad     = 0,
        )
        # inset_axes leaves the bar as the current axes, so a later plt.title, plt.scatter
        # or a second plot() with ax=None would land on the colorbar instead of the map.
        # The caller was drawing on ``ax``; leave it that way.
        if ax.figure is plt.gcf():
            plt.sca(ax)
        bar = ax.figure.colorbar(mappable, cax=cax, orientation=orientation)
        bar.set_label(label, fontsize=labelsize)
        bar.ax.tick_params(labelsize=ticksize)
        Colorbar.format_ticks(bar, powerlimits=powerlimits, ticksize=ticksize)
        return bar

    @staticmethod
    def attach_discrete(fig, cax, cmap, norm, label=None, orientation: str = 'vertical', **kwargs):
        """
        Draw the legend for a banded scale (``DiscreteCmap.from_bounds``) as equal-size blocks, with no end triangles.

        A banded scale carries its open-ended first and last bands as the colormap's
        under/over colours, so a plain colorbar renders them as thin triangles. This lays out
        every band, those two included, as a block of equal size, with the class boundaries
        ticked between blocks: the classified-legend look of an exposure or hazard map.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
            The figure the colorbar belongs to.
        cax : matplotlib.axes.Axes
            The axes to draw the colorbar into (e.g. an ``ax.inset_axes([...])``).
        cmap, norm : from ``DiscreteCmap.from_bounds``
            The classified colormap and boundary norm.
        label : str, optional
            Axis label for the colorbar.
        orientation : str
            'vertical' (default) or 'horizontal'.
        **kwargs
            Passed to ``fig.colorbar``.

        Returns
        -------
        matplotlib.colorbar.Colorbar

        Examples
        --------
        >>> scheme = DiscreteCmap.from_bounds()
        >>> cax = ax.inset_axes([0.9, 0.55, 0.03, 0.4])
        >>> bar = Colorbar.attach_discrete(fig, cax, scheme.cmap, scheme.norm, label='TN (mg L$^{-1}$)')

        """
        colours    = [cmap.get_under()] + [cmap(i) for i in range(cmap.N)] + [cmap.get_over()]
        n          = len(colours)
        block_norm = BoundaryNorm(list(range(n + 1)), n)   # equal integer-wide blocks
        bar = fig.colorbar(ScalarMappable(cmap=ListedColormap(colours), norm=block_norm), cax=cax, orientation=orientation, spacing='uniform', **kwargs)
        bar.set_ticks(range(1, n))                           # ticks sit between blocks
        bar.set_ticklabels([Colorbar.format_boundary(b) for b in norm.boundaries])
        if label is not None:
            bar.set_label(label)
        return bar

    @staticmethod
    def format_boundary(value: float) -> str:
        """
        A class boundary written compactly: an integer when whole, else a trimmed float.

        Examples
        --------
        >>> Colorbar.format_boundary(5.0), Colorbar.format_boundary(2.5)
        ('5', '2.5')

        """
        return str(int(value)) if float(value).is_integer() else f'{value:g}'

    @staticmethod
    def format_ticks(bar, powerlimits=(-3, 4), ticksize=7):
        """
        Write the tick numbers the same way on every figure.

        Plain digits within ``powerlimits`` decades, and beyond them a single ``x10^n``
        carried once at the end of the bar instead of an exponent on every tick.

        Notes
        -----
        Deliberately not scientific notation everywhere. Forcing it turns an honest 25 to
        200 into 2.5x10^1 to 2.0x10^2, which is harder to read and says nothing extra;
        it earns its place only when the numbers are genuinely tiny or huge. Automatic
        switching gives consistency without that cost, and ``useMathText`` renders the
        exponent properly rather than as '1e2'.

        A logarithmic bar is left alone. Its norm already installed a formatter that writes
        the decades as powers of ten, and a linear formatter over it turns 10^-2, 10^-1, 1
        into 0.0, 0.1, 1.0 -- three ticks that all read as nothing much. A symlog bar is
        worse: its linear region around zero prints -0 beside 0.

        Examples
        --------
        >>> Colorbar.format_ticks(bar, powerlimits=(-3, 4))

        """
        if isinstance(getattr(bar, 'norm', None), (LogNorm, SymLogNorm)):
            return bar
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits(powerlimits)
        try:
            bar.ax.yaxis.set_major_formatter(formatter)
            bar.ax.xaxis.set_major_formatter(formatter)
        except AttributeError:  # a categorical or otherwise non-numeric bar
            return bar
        bar.ax.yaxis.get_offset_text().set_fontsize(ticksize)
        bar.ax.xaxis.get_offset_text().set_fontsize(ticksize)
        return bar
