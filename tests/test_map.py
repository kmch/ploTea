"""
Tests for ``plotea.BaseMap`` -- the whole-world basemap and the ``Bbox`` view.

"""
import cartopy.crs as ccrs
import geopandas as gpd
import matplotlib
import pytest
from matplotlib.patches import Rectangle
from shapely.geometry import Polygon

matplotlib.use('Agg')
import matplotlib.pyplot as plt

import plotea
from plotea.maps.basemap import BaseMap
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


def _feature_names(ax):
    """
    Return the Natural Earth feature names drawn on a map axes.

    Examples
    --------
    >>> 'admin_0_boundary_lines_land' in _feature_names(ax)

    """
    from cartopy.mpl.feature_artist import FeatureArtist
    names = []
    for artist in ax.get_children():
        if isinstance(artist, FeatureArtist):
            feature = artist._feature
            names.append(getattr(feature, 'name', type(feature).__name__))
    return names


def test_default_map_is_equal_earth_world():
    """
    ``BaseMap().plot()`` returns a GeoAxes spanning the whole world in Equal Earth.

    Examples
    --------
    >>> test_default_map_is_equal_earth_world()

    """
    fig, ax = BaseMap().plot()
    assert isinstance(ax.projection, ccrs.EqualEarth)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    assert x1 > 17e6 and abs(x0) > 17e6
    assert y1 > 8e6 and abs(y0) > 8e6
    assert BaseMap().bbox.is_world


def test_default_map_has_country_borders():
    """
    The default map draws country borders, and ``borders=False`` removes them.

    Examples
    --------
    >>> test_default_map_has_country_borders()

    """
    fig, ax = BaseMap().plot()
    assert 'admin_0_boundary_lines_land' in _feature_names(ax)

    fig2, ax2 = BaseMap(borders=False).plot()
    assert 'admin_0_boundary_lines_land' not in _feature_names(ax2)


def test_bbox_by_name():
    """
    ``BaseMap(bbox='eu')`` resolves the name to a ``Bbox`` and crops the view.

    Examples
    --------
    >>> test_bbox_by_name()

    """
    bm = BaseMap(bbox='eu')
    assert isinstance(bm.bbox, Bbox)
    assert bm.bbox.extent == (-10.0, 30.0, 35.0, 72.0)
    fig, ax = bm.plot()
    # A regional view defaults to LAEA centred on it; the view is a window, not the globe.
    assert isinstance(ax.projection, ccrs.LambertAzimuthalEqualArea)
    assert ax.projection.proj4_params['lon_0'] == 10.0 and ax.projection.proj4_params['lat_0'] == 53.5
    x0, x1 = ax.get_xlim()
    assert abs(x1 - x0) < 1.5e7


def test_bbox_from_bounds():
    """
    A raw ``[minx, miny, maxx, maxy]`` box builds a ``Bbox``.

    Examples
    --------
    >>> test_bbox_from_bounds()

    """
    bm = BaseMap(bbox=[-10, 35, 35, 72])
    assert bm.bbox.extent == (-10.0, 35.0, 35.0, 72.0)


def test_bbox_object_passthrough():
    """
    ``bbox=`` accepts an existing ``Bbox``.

    Examples
    --------
    >>> test_bbox_object_passthrough()

    """
    box = Bbox([-5, 40, 5, 50], target_crs=4326)
    bm = BaseMap(bbox=box)
    assert bm.bbox is box
    assert bm.bbox.extent == (-5.0, 5.0, 40.0, 50.0)


def test_bbox_from_geometry_with_padding():
    """
    ``Bbox`` derives a padded box from a GeoDataFrame.

    Examples
    --------
    >>> test_bbox_from_geometry_with_padding()

    """
    poly = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
    gdf = gpd.GeoDataFrame(geometry=[poly], crs='EPSG:4326')
    box = Bbox(gdf, pad=0.1)
    assert box.extent == pytest.approx((-1.0, 11.0, -1.0, 11.0))


def test_crs_override():
    """
    ``crs=`` overrides the default Equal Earth projection.

    Examples
    --------
    >>> test_crs_override()

    """
    from plotea.maps.crs import Crs
    fig, ax = BaseMap(bbox='eu', crs=Crs.laea_eu()).plot()
    assert isinstance(ax.projection, ccrs.LambertAzimuthalEqualArea)


def test_world_string_is_whole_world():
    """
    ``bbox='world'`` is the whole world, same as the default.

    Examples
    --------
    >>> test_world_string_is_whole_world()

    """
    assert BaseMap(bbox='world').bbox.is_world
    assert BaseMap(bbox='world').extent is None


def test_map_axes_resists_squash():
    """
    A bare ``gdf.plot(ax=ax)`` on the map axes cannot squash it -- aspect stays 'equal'.

    Examples
    --------
    >>> test_map_axes_resists_squash()

    """
    from plotea.maps.crs import Crs
    fig, ax = BaseMap(bbox='eu', crs=Crs.laea_eu()).plot()
    assert ax.get_aspect() == 1.0
    poly = Polygon([(-10, 35), (35, 35), (35, 72), (-10, 72)])
    gdf = gpd.GeoDataFrame(geometry=[poly], crs='EPSG:4326')
    gdf.plot(ax=ax, transform=ccrs.PlateCarree(), facecolor='none')  # no aspect=None
    assert ax.get_aspect() == 1.0


def test_unknown_bbox_raises():
    """
    An unknown bbox name fails loudly, not silently.

    Examples
    --------
    >>> test_unknown_bbox_raises()

    """
    with pytest.raises(KeyError):
        BaseMap(bbox='narnia')


def test_figsize_can_be_overridden():
    """
    ``plot(figsize=...)`` overrides the derived size.

    Examples
    --------
    >>> test_figsize_can_be_overridden()

    """
    fig, ax = BaseMap().plot(figsize=(5, 3))
    assert tuple(fig.get_size_inches()) == (5, 3)


def test_plot_into_existing_axes():
    """
    ``bm.crs`` composes into a GridSpec; a plain panel stays a plain Axes.

    Examples
    --------
    >>> test_plot_into_existing_axes()

    """
    from cartopy.mpl.geoaxes import GeoAxes
    bm = BaseMap(bbox='eu')
    fig = plt.figure()
    map_ax = fig.add_subplot(1, 2, 1, projection=bm.crs)
    plain_ax = fig.add_subplot(1, 2, 2)
    bm.plot(ax=map_ax)
    assert isinstance(map_ax, GeoAxes)
    assert not isinstance(plain_ax, GeoAxes)


def test_public_api():
    """
    The mandated names are importable from the top-level package.

    Examples
    --------
    >>> test_public_api()

    """
    assert plotea.BaseMap is BaseMap
    assert plotea.Bbox is Bbox
    assert callable(plotea.init_logging)
    assert callable(plotea.get_logger)


def _lines():
    """
    Two short lines in lon/lat, inside France.

    Examples
    --------
    >>> _lines().crs.to_epsg()
    4326

    """
    from shapely.geometry import LineString
    return gpd.GeoDataFrame({'UPLAND_SKM': [10.0, 5000.0]}, geometry=[LineString([(1, 46), (3, 47)]), LineString([(2, 45), (4, 45.5)])], crs='EPSG:4326')


def test_a_layer_plotted_after_the_map_lands_on_it_with_its_own_defaults():
    """
    ``fig, ax = BaseMap(...).plot(); Streams(...).plot(ax=ax)`` draws the rivers in metres on the map, at the streams' zorder.

    Examples
    --------
    >>> test_a_layer_plotted_after_the_map_lands_on_it_with_its_own_defaults()

    """
    from plotea.maps.basemap_styles import ZORDER
    from plotea.maps.vector import Streams
    fig, ax = BaseMap('fr').plot()
    before  = len(ax.collections)
    Streams(data=_lines()).plot(ax=ax)
    added   = ax.collections[before:]
    assert len(added) == 1 and added[0].get_zorder() == ZORDER['streams']
    x0, x1  = ax.get_xlim()
    assert all(x0 <= x <= x1 for x in added[0].get_paths()[0].vertices[:, 0])   # projected, not degrees


def test_layers_passed_to_the_map_draw_after_its_own_with_their_settings():
    """
    ``BaseMap(..., layers=[...])`` draws the extra layers last; a layer's keywords beat the defaults.

    Examples
    --------
    >>> test_layers_passed_to_the_map_draw_after_its_own_with_their_settings()

    """
    from plotea.generic.scalebar import ScaleBar
    from plotea.maps.vector import Streams
    rivers  = Streams(data=_lines(), color='red')
    basemap = BaseMap('fr', layers=[rivers, ScaleBar(length_km=100, segments=2)])
    assert 'Streams' in repr(basemap)
    fig, ax = basemap.plot()
    assert ax.collections[-1].get_edgecolor()[0].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert sum(isinstance(patch, Rectangle) for patch in ax.patches) == 2


def test_with_defaults_fills_only_what_the_layer_left_unset():
    """
    ``Vector.with_defaults`` gives the map's colour to a layer without one and leaves a set colour alone.

    Examples
    --------
    >>> test_with_defaults_fills_only_what_the_layer_left_unset()

    """
    from plotea.maps.vector import Streams
    plain = Streams(data=_lines())
    red   = Streams(data=_lines(), color='red')
    assert plain.with_defaults(color='blue').plot_kwargs == {'color': 'blue'}
    assert red.with_defaults(color='blue').plot_kwargs == {'color': 'red'}
    assert plain.plot_kwargs == {}                                    # a copy, the original untouched
