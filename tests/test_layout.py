"""
Tests for the discrete colour scale, projected aspect, and panel layout.

"""
import matplotlib
import numpy as np
import pytest

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plotea.generic.cbar import Colorbar
from plotea.generic.cmap import DiscreteCmap
from plotea.generic.panel_labels import PanelLabel
from plotea.maps.basemap import BaseMap
from plotea.maps.carto import MapAxes
from plotea.maps.crs import Crs
from plotea.maps.layout import PanelLayout
from plotea.maps.rois import Bbox


@pytest.fixture(autouse=True)
def _close_figures():
    """
    Close every figure after each test so the Agg backend does not leak.

    Examples
    --------
    >>> # applied automatically to every test in this module

    """
    yield
    plt.close('all')


def test_discrete_bands_and_boundaries():
    """
    ``DiscreteCmap.from_bounds`` yields ``len(bounds) + 1`` colour bands and a matching BoundaryNorm.

    Examples
    --------
    >>> test_discrete_bands_and_boundaries()

    """
    scheme     = DiscreteCmap.from_bounds()        # default 2/5/10 -> 4 bands
    cmap, norm = scheme.cmap, scheme.norm
    assert list(norm.boundaries) == [2.0, 5.0, 10.0]
    # 4 distinct band colours: under, two interior, over
    band_colours = {tuple(cmap.get_under())} | {tuple(cmap(i)) for i in range(cmap.N)} | {tuple(cmap.get_over())}
    assert len(band_colours) == 4
    # each band's value maps to its own colour
    assert int(norm(3.0)) == 0 and int(norm(7.0)) == 1
    assert tuple(cmap.get_under()) != tuple(cmap(0))
    with pytest.raises(ValueError):
        DiscreteCmap.from_bounds(bounds=[5])        # need >= 2 boundaries


def test_discrete_from_values():
    """
    With a ``sample`` and no ``bounds``, the boundaries are the interior quantiles.

    Examples
    --------
    >>> test_discrete_from_values()

    """
    vals = np.arange(1, 101)
    scheme     = DiscreteCmap.from_bounds(sample=vals, n=4)
    cmap, norm = scheme.cmap, scheme.norm
    assert len(norm.boundaries) == 3               # n - 1 boundaries for n bands
    assert cmap.N == 2                             # interior colours = boundaries - 1
    assert norm.boundaries[0] < norm.boundaries[1] < norm.boundaries[2]


def test_projected_aspect_positive():
    """
    Projected aspect is a positive width/height ratio; a wide box exceeds a square-ish one.

    Examples
    --------
    >>> test_projected_aspect_positive()

    """
    a_fr = Bbox.from_any('fr').projected_aspect(Crs.laea_eu())
    a_po = Bbox.from_any('po_valley').projected_aspect(Crs.laea_eu())
    assert a_fr > 0
    assert a_po > a_fr                              # Po valley is much wider than tall


def test_panel_layout_shape_and_placement():
    """
    ``PanelLayout.rows`` returns axes matching the row shape, main left of the zooms.

    Examples
    --------
    >>> test_panel_layout_shape_and_placement()

    """
    fig = plt.figure()
    rows = [['fr', 'greater_london'], ['poland_central', 'po_valley']]
    ax_main, zooms = PanelLayout.rows(fig, Crs.laea_eu(), main='eu', rows=rows)
    assert [len(r) for r in zooms] == [2, 2]
    assert type(ax_main).__name__ == 'LonLatAxes'
    # main is left of every zoom
    main_right = ax_main.get_position().x1
    for row in zooms:
        for ax in row:
            assert ax.get_position().x0 >= main_right - 1e-6


def test_visible_bbox_contains_view():
    """
    ``MapAxes.visible_bbox`` returns the true lon/lat footprint, strictly larger than the view box.

    Examples
    --------
    >>> test_visible_bbox_contains_view()

    """
    _, ax = BaseMap(bbox='eu', crs='laea_eu').plot()
    lo0, lo1, la0, la1 = ax.visible_bbox().extent
    vlo0, vlo1, vla0, vla1 = Bbox.from_any('eu').extent
    # the projected rectangle bulges beyond the lon/lat box on every side
    assert lo0 < vlo0 and lo1 > vlo1 and la0 < vla0 and la1 > vla1



def test_visible_bbox_reaches_the_bowed_middle_of_a_projected_edge():
    """
    The box reaches the lon/lat extreme of each frame edge even where it lies between the corners.

    A straight top edge of a Lambert azimuthal equal-area panel of northern France bows
    north of its corners; the corners alone stopped at 51.08 N while the edge reaches 51.20 N.

    Examples
    --------
    >>> test_visible_bbox_reaches_the_bowed_middle_of_a_projected_edge()

    """
    import cartopy.crs as ccrs
    ax = MapAxes.add_to(plt.figure(), Crs.laea(0.1, 49.05), rect=[0, 0, 1, 1])
    ax.set_extent([-4.8, 5.0, 47.0, 51.1], crs=ccrs.PlateCarree())
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    edge = ccrs.PlateCarree().transform_points(ax.projection, np.linspace(x0, x1, 101), np.full(101, y1))
    assert ax.visible_bbox().extent[3] >= edge[:, 1].max() - 1e-9 > 51.15
    plt.close('all')

def test_panel_layout_top_alignment():
    """
    The overview top edge aligns with the top of every panel in the upper zoom row.

    Examples
    --------
    >>> test_panel_layout_top_alignment()

    """
    fig = plt.figure()
    ax_main, zooms = PanelLayout.rows(fig, Crs.laea_eu(), main='eu',
        rows=[['fr', 'greater_london'], ['poland_central', 'po_valley']])
    top = ax_main.get_position().y1
    for ax in zooms[0]:
        assert abs(ax.get_position().y1 - top) < 1e-6
    # rows within a row share a height
    h0 = [round(ax.get_position().height, 6) for ax in zooms[0]]
    assert len(set(h0)) == 1


def test_beside_below_layout_holds_its_panels_and_unpacks_like_the_old_pair():
    """
    ``PanelLayout.beside_below`` keeps the overview, the panels in order and the layout's size.

    Examples
    --------
    >>> test_beside_below_layout_holds_its_panels_and_unpacks_like_the_old_pair()

    """
    crs    = Crs.laea_eu()
    layout = PanelLayout.beside_below(plt.figure(), crs, 'eu', beside=['fr'], below=['pl_cz', 'fi'])
    assert len(layout.panels) == 3
    assert layout.units == pytest.approx(PanelLayout.beside_below_units(crs, 'eu', ['fr'], ['pl_cz', 'fi']))
    ax_main, panels = layout
    assert ax_main is layout.main and panels is layout.panels
    assert ax_main.get_position().y0 > panels[1].get_position().y1      # the overview sits above the row below


def test_attach_discrete_draws_one_tick_per_class_boundary_between_equal_blocks():
    """
    ``Colorbar.attach_discrete`` renders one tick per class boundary between equal blocks.

    Examples
    --------
    >>> test_attach_discrete_draws_one_tick_per_class_boundary_between_equal_blocks()

    """
    scheme     = DiscreteCmap.from_bounds()        # boundaries 2/5/10
    cmap, norm = scheme.cmap, scheme.norm
    fig, ax = plt.subplots()
    cax = ax.inset_axes([0.9, 0.5, 0.03, 0.4])
    cb = Colorbar.attach_discrete(fig, cax, cmap, norm, label='TN')
    assert [t.get_text() for t in cb.ax.get_yticklabels()] == ['2', '5', '10']


def test_panel_label_corner():
    """
    ``PanelLabel`` places the tag in the requested axes corner.

    Examples
    --------
    >>> test_panel_label_corner()

    """
    fig, ax = plt.subplots()
    t = PanelLabel('a', loc='upper left').plot(ax)
    assert t.get_text() == 'a'
    assert t.get_ha() == 'left' and t.get_va() == 'top'


def test_graticule_labels_toggle():
    """
    ``graticule_labels=False`` draws the map with no gridline tick labels.

    Examples
    --------
    >>> test_graticule_labels_toggle()

    """
    fig = plt.figure()
    _, ax = BaseMap(bbox='fr', crs='laea_eu', graticule_labels=False).plot()
    fig.canvas.draw()
    assert not any(t.get_text() for t in ax.texts)
