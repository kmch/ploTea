"""
Data fetched for any box -- relief, water, rivers -- tested offline against a cache built in a temporary folder.
"""
import logging
import zipfile

import geopandas as gpd
import matplotlib
import numpy as np
import pytest
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from shapely.geometry import LineString

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from plotea.config import PATH
from plotea.maps import fetch
from plotea.maps.basemap import BaseMap
from plotea.maps.basemap_styles import BASEMAP_STYLE_RELIEF
from plotea.maps.fetch import Copernicus, Grid, WorldCover
from plotea.maps.layers import Graticules
from plotea.maps.raster import Raster
from plotea.maps.raster_layers import Relief
from plotea.maps.raster_io import RasterFile
from plotea.maps.rois import Bbox
from plotea.maps.vector import HydroRivers, Streams

ARC3 = (1 / 1200, 1 / 1200)                        # the Copernicus GLO-90 pixel below 50 degrees
BOX  = (10.0, 45.0, 10.1, 45.1)                    # 120 x 120 px at 3 arc seconds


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


@pytest.fixture
def offline(monkeypatch):
    """
    Fail any test that reaches for the network: Copernicus tiles or a download.

    Examples
    --------
    >>> def test_x(cache, offline): ...

    """
    monkeypatch.setattr(Copernicus, '_open', lambda self: pytest.fail('went to the network'))
    monkeypatch.setattr(fetch.urllib.request, 'urlopen', lambda *a, **k: pytest.fail('went to the network'))


def write_cached_relief(bbox, lake_cols=slice(50, 70)):
    """
    Put a relief and its water classes for ``bbox`` in the cache: a ramp, a lake across the middle columns.

    Examples
    --------
    >>> write_cached_relief(BOX)

    """
    rows, cols = 120, 120
    transform  = from_origin(bbox[0], bbox[3], (bbox[2] - bbox[0]) / cols, (bbox[3] - bbox[1]) / rows)
    water      = np.zeros((rows, cols), dtype='uint8')
    water[:, lake_cols] = Copernicus.LAKE
    relief     = np.tile(np.linspace(100, 900, cols, dtype='float32'), (rows, 1))
    relief[water > 0] = Copernicus.NODATA
    copernicus = Copernicus(bbox)
    RasterFile.write(copernicus.water_path, water, transform, 'EPSG:4326')
    RasterFile.write(copernicus.relief_path, relief, transform, 'EPSG:4326', nodata=Copernicus.NODATA)
    return copernicus


def write_cached_rivers(cache, region, lines, upland):
    """
    Put a HydroRIVERS-schema zip for ``region`` in the cache, laid out as the real ones are.

    Examples
    --------
    >>> write_cached_rivers(cache, 'eu', [LineString([(0, 0), (1, 1)])], [50.0])

    """
    stem   = f'HydroRIVERS_v10_{region}'
    folder = cache / 'build' / f'{stem}_shp'
    folder.mkdir(parents=True)
    gpd.GeoDataFrame({'UPLAND_SKM': upland}, geometry=lines, crs='EPSG:4326').to_file(folder / f'{stem}.shp')
    archive = cache / 'hydrorivers' / f'{stem}_shp.zip'
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, 'w') as zf:
        for part in folder.iterdir():
            zf.write(part, f'{stem}_shp/{part.name}')
    return archive


@pytest.fixture
def logged(caplog):
    """
    ``caplog`` hooked onto the 'plotea' logger, which does not propagate to the root.

    Examples
    --------
    >>> def test_x(logged): ...

    """
    log = logging.getLogger('plotea')
    log.addHandler(caplog.handler)
    yield caplog
    log.removeHandler(caplog.handler)


def test_cache_follows_the_environment_variable(cache):
    assert PATH.cache == cache
    assert Copernicus(BOX).relief_path.parent == cache / 'relief'


def test_bbox_bounds_are_minx_miny_maxx_maxy():
    assert Bbox.from_any('k2').bounds == (76.42, 35.81, 76.61, 35.95)
    assert Bbox.from_any(None).bounds is None


def test_copernicus_tile_names_carry_hemispheres():
    dem, mask = Copernicus.tile_urls(-3, -70)
    assert dem.endswith('Copernicus_DSM_COG_30_S03_00_W070_00_DEM/Copernicus_DSM_COG_30_S03_00_W070_00_DEM.tif')
    assert mask.endswith('AUXFILES/Copernicus_DSM_COG_30_S03_00_W070_00_WBM.tif')


def test_copernicus_tiles_cover_the_box_and_no_more():
    assert Copernicus((86.45, 27.7, 87.25, 28.3)).tiles == [(27, 86), (27, 87), (28, 86), (28, 87)]
    assert Copernicus((-0.5, -0.5, 0.5, 0.5)).tiles == [(-1, -1), (-1, 0), (0, -1), (0, 0)]


def test_worldcover_tiles_are_three_degrees():
    assert WorldCover((29.8, 29.85, 32.6, 31.65)).tiles == ['N27E027', 'N27E030', 'N30E027', 'N30E030']
    assert WorldCover((-70.6, -17.0, -68.4, -14.6)).tiles == ['S18W072', 'S18W069', 'S15W072', 'S15W069']


def test_fetching_the_whole_world_is_refused():
    with pytest.raises(ValueError, match='not the whole world'):
        Copernicus(None)


@pytest.mark.parametrize('bbox, regions', [('k2', ['as']), ('nile_delta', ['af', 'eu']), ((4.8, 60.85, 7.7, 61.65), ['eu']), ((-156.1, 18.85, -154.75, 20.3), [])])
def test_hydrorivers_regions_by_extent(bbox, regions):
    assert HydroRivers.regions_for(bbox) == regions


def test_min_upland_grows_with_the_view():
    assert HydroRivers.min_upland_for('k2') == 10.0
    assert round(HydroRivers.min_upland_for((14, 49, 24, 55))) == 91


def test_chaikin_rounds_corners_and_keeps_the_ends():
    line = np.array([[0, 0], [1, 0], [1, 1]])
    assert Streams.chaikin(line, passes=1).tolist() == [[0.0, 0.0], [0.75, 0.0], [1.0, 0.25], [1.0, 1.0]]
    twice = Streams.chaikin(line, passes=2)
    assert twice[0].tolist() == [0, 0] and twice[-1].tolist() == [1, 1] and len(twice) == 6


def test_on_land_cuts_the_stretch_over_a_lake(cache):
    copernicus = write_cached_relief(BOX)          # lake: columns 50-69, lon 10.0417 to 10.0583
    across = LineString([(10.01, 45.05), (10.09, 45.05)])
    beside = LineString([(10.01, 45.02), (10.03, 45.02)])
    lines  = Streams(data=gpd.GeoDataFrame({'UPLAND_SKM': [40.0, 12.0]}, geometry=[across, beside], crs='EPSG:4326'))
    land   = lines.on_land(copernicus.water_path)
    assert len(land.data) == 3 and len(lines.data) == 2      # the crossing split in two; the original untouched
    assert sorted(land.data.UPLAND_SKM) == [12.0, 40.0, 40.0]
    xs = np.concatenate([np.asarray(g.coords)[:, 0] for g in land.data.geometry])
    assert not ((xs > 10.0420) & (xs < 10.0580)).any()


def test_copernicus_reads_the_cache_without_the_network(cache, offline):
    copernicus = write_cached_relief(BOX)
    assert Copernicus(BOX).fetch().relief_path == copernicus.relief_path
    elevation = Raster.from_copernicus(BOX)
    assert (elevation.label, elevation.unit) == ('Elevation', 'm')


def test_hydrorivers_fetch_reads_a_cached_continent(cache, offline):
    write_cached_rivers(cache, 'eu', [LineString([(10.02, 45.02), (10.08, 45.08)]), LineString([(10.02, 45.08), (10.05, 45.05)])], [500.0, 5.0])
    rivers = HydroRivers.fetch(BOX)
    assert list(rivers.data.UPLAND_SKM) == [500.0]          # the 5 km2 reach is under HydroRIVERS' 10 km2 floor
    assert len(rivers.data.geometry.iloc[0].coords) == 2     # a straight line has no corners to round


def test_one_line_basemap_from_the_cache_draws_relief_and_land_only_rivers(cache, offline):
    write_cached_relief(BaseMap.fetch_box_for(BOX))
    write_cached_rivers(cache, 'eu', [LineString([(10.01, 45.05), (10.09, 45.05)])], [800.0])
    basemap = BaseMap(BOX, relief=True)
    assert basemap.scalebar and basemap.style == BASEMAP_STYLE_RELIEF
    assert not (basemap.land or basemap.ocean or basemap.coastline)
    assert len(basemap.streams.data) == 2          # split by the lake
    fig, ax = basemap.plot()
    assert [image.get_zorder() for image in ax.get_images()] == [0.5]
    assert matplotlib.colors.to_hex(ax.get_facecolor()) == basemap.style.ocean
    plt.close(fig)


def test_fetched_data_reaches_past_the_view():
    minx, miny, maxx, maxy = BaseMap.fetch_box_for(BOX)
    assert minx < BOX[0] and miny < BOX[1] and maxx > BOX[2] and maxy > BOX[3]
    assert (BOX[0] - minx) == pytest.approx(0.03 * 0.1)


def test_fetching_needs_a_box():
    with pytest.raises(ValueError, match='give one'):
        BaseMap(relief=True)


def test_streams_false_keeps_fetched_rivers_off(cache, offline, monkeypatch):
    write_cached_relief(BaseMap.fetch_box_for(BOX))
    monkeypatch.setattr(HydroRivers, 'fetch', classmethod(lambda cls, *a, **k: pytest.fail('fetched rivers')))
    assert BaseMap(BOX, relief=True, streams=False).streams is None


def test_vert_exag_fits_the_terrain():
    x = np.arange(200, dtype=float)
    gentle = np.tile(x * 0.1 * 90, (50, 1))        # slope 0.1 on 90 m pixels
    steep  = np.tile(x * 1.0 * 90, (50, 1))        # slope 1.0
    assert Relief.vert_exag_for(np.tile(x * 0.32 * 90, (50, 1)), 90, 90) == pytest.approx(2.5)
    assert Relief.vert_exag_for(gentle, 90, 90) > 2.5 > Relief.vert_exag_for(steep, 90, 90) >= 1.0
    assert Relief.vert_exag_for(np.zeros((10, 10)), 90, 90) == 6.0


def test_empty_streams_draw_nothing():
    fig, ax = plt.subplots()
    empty = Streams(data=gpd.GeoDataFrame({'UPLAND_SKM': []}, geometry=[], crs='EPSG:4326'))
    assert empty.plot(ax=ax, width_by='UPLAND_SKM') is ax
    plt.close(fig)


def test_graticule_step_follows_the_longer_side():
    assert Graticules.step_for((4.8, 7.7, 60.85, 61.65)) == 0.5
    assert Graticules.step_for((18.7, 19.75, 49.3, 50.1)) == 0.2


def test_raster_file_write_round_trip(tmp_path):
    values = np.arange(12, dtype='float32').reshape(3, 4)
    file = RasterFile.write(tmp_path / 'x.tif', values, from_origin(0, 3, 1, 1), 'EPSG:4326', nodata=-1.0)
    assert np.array_equal(file.open().values[0], values)
    assert not list(tmp_path.glob('*.part'))


def test_grid_is_native_until_max_px_then_coarsens_by_one_factor():
    k2 = Grid.for_box((76.42, 35.81, 76.61, 35.95), ARC3)
    assert k2.factor == 1.0 and k2.shape == k2.native_shape
    assert k2.res == pytest.approx(ARC3)
    delta = Grid.for_box((88.0, 21.5, 91.5, 24.5), ARC3)
    assert delta.native_shape == (3600, 4200) and delta.shape == (1714, 2000)
    assert delta.factor == pytest.approx(2.1)
    assert delta.transform.a == pytest.approx(3.5 / 2000) and delta.transform.c == 88.0


def test_grid_warns_how_many_pixels_a_coarser_fetch_loses(logged):
    caplog = logged
    Grid.for_box((76.42, 35.81, 76.61, 35.95), ARC3).warn_if_coarse('k2', Copernicus.RESAMPLING)
    assert not caplog.records
    Grid.for_box((88.0, 21.5, 91.5, 24.5), ARC3).warn_if_coarse('delta', Copernicus.RESAMPLING)
    message = caplog.records[-1].getMessage()
    assert caplog.records[-1].levelname == 'WARNING'
    assert '4200 x 3600' in message and '2000 x 1714' in message and 'max_px=4200' in message
    assert "'average' resampling for the elevation and 'mode' for the water mask" in message
    Grid.for_box((88.0, 21.5, 91.5, 24.5), ARC3).warn_if_coarse('classes', Resampling.mode)
    assert "by 'mode' resampling." in caplog.records[-1].getMessage()


def test_a_decimated_read_warns_and_says_how_to_read_every_pixel(tmp_path, logged):
    caplog = logged
    file = RasterFile.write(tmp_path / 'x.tif', np.ones((300, 400), dtype='float32'), from_origin(0, 3, 0.01, 0.01), 'EPSG:4326', nodata=-1.0)
    file.read_window(max_px=400)
    assert not caplog.records
    window = file.read_window(max_px=100)
    assert window.shape == (75, 100)
    assert 'max_px=400' in caplog.records[-1].getMessage()


def test_basemap_relief_true_fetches_copernicus(cache, offline):
    box = BaseMap.fetch_box_for(BOX)
    write_cached_relief(box)
    assert BaseMap(BOX, relief=True, streams=False).relief.path == Copernicus(box).relief_path
