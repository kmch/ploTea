"""
Tests for the example regions included in the package: their files, and the one-line map they make.

"""
import cartopy.crs as ccrs
import matplotlib
import numpy as np
import pytest
import rasterio

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.image import AxesImage
from matplotlib.patches import Rectangle

from plotea.example_datasets import Example
from plotea.maps.basemap_styles import ZORDER
from plotea.maps.rois import ROIS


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


@pytest.mark.parametrize('name', Example.NAMES)
def test_every_example_has_int16_relief_and_its_water_mask_on_one_grid_covering_the_view(name):
    """
    Each region has Int16 elevation and a uint8 water mask on the same grid, at most 2000 px across, reaching past its view, and lakes in lon/lat.

    Examples
    --------
    >>> test_every_example_has_int16_relief_and_its_water_mask_on_one_grid_covering_the_view('k2')

    """
    example = Example(name)
    with rasterio.open(example.relief_path) as relief, rasterio.open(example.water_path) as water:
        assert relief.dtypes[0] == 'int16' and relief.nodata == Example.NODATA
        assert water.dtypes[0] == 'uint8'
        assert (relief.width, relief.height) == (water.width, water.height) and max(relief.width, relief.height) <= 2000
        assert relief.transform.almost_equals(water.transform)
        left, bottom, right, top = relief.bounds
        xmin, ymin, xmax, ymax = ROIS[name]
        assert left < xmin and bottom < ymin and right > xmax and top > ymax
    assert (example.relief.label, example.relief.unit) == ('Elevation', 'm')
    assert example.lakes.crs.to_epsg() == 4326


def test_an_unknown_example_is_refused_with_the_known_ones_listed():
    """
    A typo in the region names the regions there are.

    Examples
    --------
    >>> test_an_unknown_example_is_refused_with_the_known_ones_listed()

    """
    with pytest.raises(KeyError, match='mount_fuji'):
        Example('fuji')


def test_one_line_example_map_draws_relief_lakes_and_a_scale_bar_in_laea_centred_on_the_view():
    """
    ``Example(name).basemap(streams=False).plot()`` gives a LAEA map centred on the box with relief, lakes and a scale bar, offline.

    Examples
    --------
    >>> test_one_line_example_map_draws_relief_lakes_and_a_scale_bar_in_laea_centred_on_the_view()

    """
    fig, ax = Example('mount_fuji').basemap(streams=False).plot()
    assert isinstance(ax.projection, ccrs.LambertAzimuthalEqualArea)
    assert ax.projection.proj4_params['lon_0'] == pytest.approx(138.725)
    images = [artist for artist in ax.get_children() if isinstance(artist, AxesImage)]
    assert [image.get_zorder() for image in images] == [ZORDER['relief']]
    assert any(collection.get_zorder() == ZORDER['lakes'] for collection in ax.collections)
    assert sum(isinstance(patch, Rectangle) and patch.get_zorder() == 6 for patch in ax.patches) == 4


def test_the_example_relief_is_whole_metres_with_the_sea_as_nodata():
    """
    The delta's sea is nodata, its land whole metres.

    Examples
    --------
    >>> test_the_example_relief_is_whole_metres_with_the_sea_as_nodata()

    """
    with rasterio.open(Example('nile_delta').relief_path) as src:
        values = src.read(1)
    with rasterio.open(Example('nile_delta').water_path) as src:
        water = src.read(1)
    assert np.all(values[water == 1] == Example.NODATA)
    assert values[water == 0].max() > 0
