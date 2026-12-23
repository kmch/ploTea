"""
Smoke tests against the live data sources: skipped by default, run with ``pytest -m network``.

They catch what the offline tests cannot -- a bucket moved, a tile renamed, a format changed --
and write only to a temporary cache.

"""
import matplotlib
import numpy as np
import pytest
import rasterio

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plotea.maps.basemap import BaseMap
from plotea.maps.fetch import Copernicus, WorldCover

pytestmark = pytest.mark.network

ULURU = (130.99, -25.375, 131.085, -25.315)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """
    An empty cache in a temporary folder, so nothing is read from or written to the user's.

    Examples
    --------
    >>> def test_x(cache): ...

    """
    monkeypatch.setenv('PLOTEA_CACHE_DIR', str(tmp_path / 'cache'))
    return tmp_path / 'cache'


def test_copernicus_serves_relief_and_water_for_a_small_box(cache):
    """
    Uluru's box comes back as land, about 120 x 75 px, rising above the plain.

    Examples
    --------
    >>> pytest -m network -k copernicus_serves

    """
    fetched = Copernicus(ULURU).fetch()
    with rasterio.open(fetched.relief_path) as relief, rasterio.open(fetched.water_path) as water:
        values, classes = relief.read(1), water.read(1)
    assert values.shape == classes.shape and 70 <= values.shape[0] <= 80
    assert np.all(classes == 0) and values.max() - values.min() > 300


def test_worldcover_serves_classes_for_a_small_box(cache):
    """
    Uluru's box holds bare ground and shrubs among the WorldCover classes.

    Examples
    --------
    >>> pytest -m network -k worldcover_serves

    """
    with rasterio.open(WorldCover(ULURU).fetch().path) as src:
        classes = set(np.unique(src.read(1)))
    assert classes & {20, 60}


def test_one_line_basemap_with_fetched_relief_draws(cache):
    """
    ``BaseMap(box, relief=True, streams=False).plot()`` fetches and draws without error.

    Examples
    --------
    >>> pytest -m network -k fetched_relief_draws

    """
    fig, ax = BaseMap(ULURU, relief=True, streams=False).plot()
    fig.canvas.draw()
    assert ax.images
    plt.close(fig)
