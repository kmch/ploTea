"""
Relief and stream rasters: the grey stretch, the stream widths, and a decimated read that keeps the streams.

"""
import cartopy.crs as ccrs
import matplotlib
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

matplotlib.use('Agg')

from plotea.maps.crs import Crs
from plotea.maps.raster import Raster
from plotea.maps.raster_layers import Relief, StreamRaster
from plotea.maps.raster_io import RasterFile


def test_relief_grey_keeps_the_shading_inside_its_pale_band():
    """
    Black and white hillshade come out as the band's darkest and lightest grey, flat ground as its base.

    Examples
    --------
    >>> test_relief_grey_keeps_the_shading_inside_its_pale_band()

    """
    grey = Relief.grey(np.array([0.0, 0.5, 1.0]))
    assert np.allclose(grey, [0.36, 0.58, 0.89])


def test_streams_rgba_draws_the_largest_stream_widest_and_the_smallest_faintest():
    """
    Two parallel streams, one draining 10 km2 and one 10 000 km2: the large one is several pixels wide, the small one a faint single pixel.

    Examples
    --------
    >>> test_streams_rgba_draws_the_largest_stream_widest_and_the_smallest_faintest()

    """
    area = np.full((40, 40), np.nan)
    area[10, 5:35] = 10.0
    area[30, 5:35] = 10000.0
    alpha = StreamRaster.rgba(area, pt_per_px=0.2, width_range=(0.1, 1.2))[..., 3]
    small_width = (alpha[:20, 20] > 0).sum()
    large_width = (alpha[20:, 20] > 0).sum()
    assert small_width == 1 and alpha[10, 20] < 1
    assert large_width >= 5 and alpha[30, 20] == 1
    assert alpha[0, 0] == 0                                   # off the streams: transparent


def test_read_window_with_max_resampling_keeps_a_one_pixel_stream_through_decimation(tmp_path):
    """
    A diagonal one-pixel stream read at a tenth of its resolution still crosses every row: 'max' keeps it, 'nearest' drops it.

    Examples
    --------
    >>> test_read_window_with_max_resampling_keeps_a_one_pixel_stream_through_decimation(tmp_path)

    """
    area = np.full((500, 500), np.nan, dtype='float32')
    rows = np.arange(500)
    area[rows, (rows + 3) % 500] = rows + 1                    # off the cell centres nearest samples
    path = tmp_path / 'stream.tif'
    profile = dict(driver='GTiff', width=500, height=500, count=1, dtype='float32', nodata=float('nan'), crs='EPSG:4326', transform=from_origin(10, 50, 0.001, 0.001))
    with rasterio.open(path, 'w', **profile) as dst:
        dst.write(area, 1)
    kept    = np.isfinite(RasterFile(path).read_window(max_px=50, resampling='max').values)
    dropped = np.isfinite(RasterFile(path).read_window(max_px=50, resampling='nearest').values)
    assert kept.any(axis=1).all()
    assert dropped.sum() < kept.sum() / 2


def test_crs_defaults_to_laea_centred_on_a_regional_view_and_to_equal_earth_for_the_world():
    """
    ``Crs.from_any(None, bbox=...)`` centres a LAEA on the box; without a box it is Equal Earth, and 'laea' alone is refused.

    Examples
    --------
    >>> test_crs_defaults_to_laea_centred_on_a_regional_view_and_to_equal_earth_for_the_world()

    """
    crs = Crs.from_any(None, bbox='beskid_maly')
    assert isinstance(crs, ccrs.LambertAzimuthalEqualArea)
    assert crs.proj4_params['lon_0'] == pytest.approx(19.225) and crs.proj4_params['lat_0'] == pytest.approx(49.7)
    assert isinstance(Crs.from_any(None), ccrs.EqualEarth)
    with pytest.raises(ValueError):
        Crs.from_any('laea')


def test_raster_from_any_passes_a_raster_through_and_wraps_a_path():
    """
    ``Raster.from_any`` returns a Raster unchanged, builds one from a path, and keeps None.

    Examples
    --------
    >>> test_raster_from_any_passes_a_raster_through_and_wraps_a_path()

    """
    raster = Raster()
    assert Raster.from_any(raster) is raster
    assert Raster.from_any(None) is None
    assert Raster.from_any('missing.tif', label='Elevation').label == 'Elevation'
