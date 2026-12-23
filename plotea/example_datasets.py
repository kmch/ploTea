"""
Example data included in the package: relief, water and lakes for seven regions of the world.

``Example(name)`` is one region: its files, and the map they make. The regions, in
``Example.NAMES``, are the Ganges-Brahmaputra delta, the Grand Canyon, K2, the Mississippi
delta, Mount Fuji, the Nile delta and Uluru; each is also a key of ``ROIS``. Each has the
Copernicus DEM GLO-90 elevation (Int16, metres, water as nodata, at most 2000 px across), its
water-body mask (0 land, 1 ocean, 2 lake, 3 river) and the HydroLAKES polygons touching it. The
files cover the view plus the 3% margin ``BaseMap`` fetches, so a projected map has no empty
corners.

The rivers are not included -- HydroRIVERS may not be redistributed -- so
``Example(name).basemap()`` downloads them on first use; ``streams=False`` keeps it offline.
Sources and licences are in ``plotea/data/SOURCES.md``; ``Example.write_files`` (through
``scripts/write_example_data.py``) rebuilds them.

"""
from dataclasses import dataclass
import geopandas as gpd
import numpy as np
from pathlib import Path
from plotea.log import get_logger
from plotea.maps.basemap import BaseMap
from plotea.maps.fetch import Copernicus, Grid
from plotea.maps.raster import Raster
from plotea.maps.raster_io import RasterFile
from plotea.maps.vector import HydroRivers, Lakes
import rasterio

__all__ = ['Example']

_log = get_logger(__name__)

PATH_DATA = Path(__file__).resolve().parent / 'data'


@dataclass(frozen=True)
class Example:
    """
    One example region included in the package: its relief, water mask and lakes, and the basemap they make.

    Parameters
    ----------
    name : str
        One of ``Example.NAMES``.

    Examples
    --------
    >>> Example('mount_fuji').basemap().plot()
    >>> Example('uluru').basemap(streams=False).plot()          # offline
    >>> Example('k2').relief.plot_map()

    """

    name : str

    NAMES  = ('ganges_brahmaputra_delta', 'grand_canyon', 'k2', 'mississippi_delta', 'mount_fuji', 'nile_delta', 'uluru')
    NODATA = -9999                       # the Int16 elevation's

    def __post_init__(self):
        if self.name not in self.NAMES:
            raise KeyError(f"no example {self.name!r}; the examples are {', '.join(self.NAMES)}")

    def __repr__(self):
        return f'Example({self.name!r})'

    @property
    def lakes(self) -> Lakes:
        """
        The HydroLAKES polygons touching the region.

        Examples
        --------
        >>> Example('mount_fuji').lakes.data[['Lake_name', 'Lake_area']]

        """
        return Lakes(self.lakes_path)

    @property
    def lakes_path(self) -> Path:
        """
        Examples
        --------
        >>> Example('mount_fuji').lakes_path.name
        'mount_fuji_lakes.gpkg'

        """
        return PATH_DATA / f'{self.name}_lakes.gpkg'

    @property
    def relief(self) -> Raster:
        """
        The elevation, metres, water as nodata.

        A region more than 2000 px across at 3 arc seconds is included coarser, and a warning
        says by how much.

        Examples
        --------
        >>> Example('k2').relief.info

        """
        box = BaseMap.fetch_box_for(self.name)
        Grid.for_box(box, Copernicus(box).native, 2000).warn_if_coarse(f'{self!r} relief', Copernicus.RESAMPLING, f"The included file keeps at most 2000 px; BaseMap({self.name!r}, relief=Copernicus({self.name!r}, max_px=N).fetch().relief_path) draws every pixel")
        return Raster(self.relief_path, label='Elevation', unit='m')

    @property
    def relief_path(self) -> Path:
        """
        Examples
        --------
        >>> Example('k2').relief_path.name
        'k2_elv.tif'

        """
        return PATH_DATA / f'{self.name}_elv.tif'

    @property
    def water(self) -> Raster:
        """
        The Copernicus water-body classes on the relief's grid: 0 land, 1 ocean, 2 lake, 3 river.

        Examples
        --------
        >>> Example('nile_delta').water.plot()

        """
        return Raster(self.water_path, resampling='nearest', label='Water body')

    @property
    def water_path(self) -> Path:
        """
        Examples
        --------
        >>> Example('nile_delta').water_path.name
        'nile_delta_water.tif'

        """
        return PATH_DATA / f'{self.name}_water.tif'

    def basemap(self, **options) -> BaseMap:
        """
        The region as one map: relief, rivers, lakes, borders, graticule and a scale bar.

        The rivers come from HydroRIVERS, downloaded for the region's continent on first use
        and cut where they cross the included water mask; ``streams=False`` leaves them out
        and needs no network.

        Parameters
        ----------
        **options
            ``BaseMap`` keywords, overriding the example's own.

        Examples
        --------
        >>> fig, ax = Example('mississippi_delta').basemap().plot()
        >>> fig, ax = Example('k2').basemap(streams=False, graticule_step=0.05).plot()

        """
        streams = options.pop('streams', True)
        if streams is True:
            streams = HydroRivers.fetch(BaseMap.fetch_box_for(self.name)).on_land(self.water_path)
        spec = dict(bbox=self.name, relief=self.relief, streams=streams, lakes=self.lakes, scalebar=True)
        return BaseMap(**{**spec, **options})

    def write_files(self, hydrolakes, out_dir=PATH_DATA) -> Path:
        """
        Write the region's three files: the relief and water mask fetched from Copernicus, the lakes cut from HydroLAKES.

        The relief is rounded to whole metres as Int16, since a centimetre is invisible in
        shaded relief and halving the file size is not.

        Parameters
        ----------
        hydrolakes : str or Path
            ``HydroLAKES_polys_v10.gdb`` (or any HydroLAKES-schema file).
        out_dir : str or Path
            Where to write; the package's data folder by default.

        Examples
        --------
        >>> Example('k2').write_files('HydroLAKES_polys_v10.gdb')

        """
        out_dir = Path(out_dir)
        box     = BaseMap.fetch_box_for(self.name)
        fetched = Copernicus(box).fetch()
        with rasterio.open(fetched.relief_path) as src:
            values, transform, crs, nodata = src.read(1), src.transform, src.crs, src.nodata
        valid   = values != nodata
        metres  = np.where(valid, np.round(values), self.NODATA).astype('int16')
        RasterFile.write(out_dir / f'{self.name}_elv.tif', metres, transform, crs, nodata=self.NODATA)
        with rasterio.open(fetched.water_path) as src:
            RasterFile.write(out_dir / f'{self.name}_water.tif', src.read(1), src.transform, src.crs)
        lakes = gpd.read_file(hydrolakes, bbox=box, columns=['Hylak_id', 'Lake_name', 'Lake_area'])
        lakes.to_file(out_dir / f'{self.name}_lakes.gpkg', driver='GPKG')
        _log.info(f'{self.name}: {metres.shape[1]} x {metres.shape[0]} px, {valid.mean():.0%} land, {len(lakes)} lakes -> {out_dir}')
        return out_dir
