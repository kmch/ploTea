"""
plotea: publication-quality maps -- rasters, vectors, swaths and discrete global grids.

Notes
-----
The core contract is one line per map::

    import plotea
    fig, ax = plotea.BaseMap().plot()                                  # the world, Equal Earth
    fig, ax = plotea.BaseMap('k2', relief=True).plot()                 # any box: relief, water, rivers, borders, scale bar
    fig, ax = plotea.Example('mount_fuji').basemap().plot()            # the same from the example data

Logging is switched on automatically at import (INFO), so log lines show in a
notebook with no extra call; use ``plotea.init_logging(plotea.WARNING)`` to quiet
it or ``plotea.init_logging(plotea.DEBUG)`` for more.

The names below are the public API; everything else is reached through its module.

"""
from plotea import example_datasets
from plotea.config import PATH, Paths
from plotea.dggs.healpix import HealpixCells
from plotea.example_datasets import Example
from plotea.generic.cbar import Colorbar
from plotea.generic.cmap import ContinuousCmap, DiscreteCmap
from plotea.generic.panel_labels import PanelLabel
from plotea.generic.scalebar import ScaleBar
from plotea.log import CRITICAL, DEBUG, ERROR, INFO, WARNING, get_logger, init_logging, timed
from plotea.maps import carto, fetch
from plotea.maps.basemap import BaseMap
from plotea.maps.basemap_styles import BASEMAP_STYLE_DEFAULT, BASEMAP_STYLE_RELIEF, BASEMAP_STYLE_UNDER_RASTER, ZORDER, BasemapStyle
from plotea.maps.carto import LonLatAxes, MapAxes
from plotea.maps.crs import Crs
from plotea.maps.fetch import Copernicus, Grid, WorldCover, download
from plotea.maps.layers import Borders, Coastline, Graticules, Land, Ocean
from plotea.maps.layout import LayoutPreview, PanelLayout
from plotea.maps.raster import Raster
from plotea.maps.raster_io import RasterAnalyzer, RasterClipper, RasterFile
from plotea.maps.raster_layers import Relief, StreamRaster
from plotea.maps.rois import ROIS, Bbox
from plotea.maps.swath import Swath
from plotea.maps.vector import Country, HydroBasins, HydroLakes, HydroRivers, Lakes, Streams, Vector
from plotea.seismic.sections import Gather, PhaseMap, Section, Trace

__all__ = ['BASEMAP_STYLE_DEFAULT', 'BASEMAP_STYLE_RELIEF', 'BASEMAP_STYLE_UNDER_RASTER', 'CRITICAL', 'DEBUG', 'ERROR', 'INFO', 'PATH', 'ROIS', 'WARNING', 'ZORDER',
           'BaseMap', 'BasemapStyle', 'Bbox', 'Borders', 'Coastline', 'Colorbar', 'ContinuousCmap', 'Copernicus', 'Country', 'Crs', 'DiscreteCmap', 'Example',
           'Gather', 'Graticules', 'Grid', 'HealpixCells', 'HydroBasins', 'HydroLakes', 'HydroRivers', 'Lakes', 'Land', 'LayoutPreview', 'LonLatAxes', 'MapAxes',
           'Ocean', 'PanelLabel', 'PanelLayout', 'Paths', 'PhaseMap', 'Raster', 'RasterAnalyzer', 'RasterClipper', 'RasterFile', 'Relief', 'ScaleBar', 'Section',
           'StreamRaster', 'Streams', 'Swath', 'Trace', 'Vector', 'WorldCover', 'carto', 'download', 'example_datasets', 'fetch', 'get_logger', 'init_logging', 'timed']

init_logging()
