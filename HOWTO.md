# How to

Recipes for recurring tasks. Run them inside the environment: `pixi shell` in the clone (or
`conda activate plotea`).

## Redraw the README's figures

```bash
pixi run example                                                 # docs/_static/mount_fuji and nile_delta_land_cover, .png and .pdf
```

The Quick start map is drawn by `examples/plot_quick_start.py` and the land cover by `examples/plot_nile_delta_land_cover.py`; with the data cached, both take about 20 s.

## Download a box of the Copernicus DEM to a folder

`BaseMap(..., relief=True)` fetches into the cache by itself. To keep a box's DEM and
water-body mask as files of your own, `scripts/download_copernicus_dem.py` writes
`<name>_dem.tif` (Float32 metres) and `<name>_wbm.tif` (0 land, 1 ocean, 2 lake, 3 river) on
one grid, at most `--max-px` pixels on the long side (2000 by default):

```bash
./scripts/download_copernicus_dem.py k2 76.42 35.81 76.61 35.95 out
./scripts/download_copernicus_dem.py nile_delta 29.8 29.85 32.6 31.65 out --max-px 3400
```

It goes through `plotea.maps.fetch.Copernicus`, so the box is also left in the cache.

## Rebuild the example data

`scripts/write_example_data.py` fetches each region's relief and water-body mask from the
Copernicus DEM (through the cache), rounds the relief to whole metres as Int16, and cuts the
lakes touching the region out of HydroLAKES. The box is the region's entry in `plotea.ROIS`
plus the 3% margin `BaseMap` fetches.

```bash
./scripts/write_example_data.py $HYDROLAKES_GDB
./scripts/write_example_data.py $HYDROLAKES_GDB --names k2 uluru
```

`$HYDROLAKES_GDB` is `HydroLAKES_polys_v10.gdb`. The run rewrites `<region>_elv.tif`,
`<region>_water.tif` and `<region>_lakes.gpkg` in `plotea/data`. On 22 December 2026 the
seven regions took 33 s with the Ganges-Brahmaputra delta downloaded fresh and the rest
cached; the regions hold 0 (K2, Uluru) to 1091 (the Ganges-Brahmaputra delta) lakes.

## Draw the example basemaps

```bash
./scripts/plot_example_basemaps.py ~/projects/misc/plotea/plots/copernicus_examples_2026-12-22
./scripts/plot_example_basemaps.py out --names k2 uluru --offline
```

Writes `basemap_<region>.{svg,pdf,png}` for each region, in Arial.

## Run the tests against the live data sources

The default `pytest` run (`pixi run test`) is offline. `pytest -m network` (`pixi run test-network`) runs the smoke tests in
`tests/test_network.py`, which fetch a small box from the Copernicus and WorldCover buckets
into a temporary cache: 3 tests in 8 s (22 December 2026).

<!--
## Overlay water-quality sites on stream-pixel predictions

Two layers of points on one map: the stream pixels, small and drawn first, and the sampling
sites on top of them as larger circles with a black edge, so that a site stands out even
where its colour matches the river under it. Both are plain `ax.scatter` calls. The axes
`BaseMap.plot` returns read untransformed coordinates as longitude and latitude in any
projection, so neither layer needs `transform=`.

The example reads two tables: the predictions at the stream pixels, as GeoParquet with one
point per pixel (`geometry`, `prediction`), and the sites, with `longitude`, `latitude` and
the value to show (`observed` or `residual`). Data in other formats works the same once it is
in two frames with coordinates. Reading Parquet needs `pyarrow`, which `environment.yml`
includes. The box is a small one, about 24 by 22 km.

When the sites carry measurements, they are the same quantity as the predictions, so both
layers share one colour scale and one colour bar, and a site compares with the river under it
by colour:

```python
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from matplotlib.colors import Normalize
from plotea import BaseMap, Colorbar, ScaleBar

path_pixels = 'stream_pixels.parquet'
path_sites  = 'sites.parquet'
bbox        = [1.5, 43.4, 1.8, 43.6]                     # minx, miny, maxx, maxy in degrees

kept = []                                                # read the pixels in batches, keeping those in the box
for batch in pq.ParquetFile(path_pixels).iter_batches(batch_size=1_000_000, columns=['geometry', 'prediction']):
    xy    = shapely.get_coordinates(shapely.from_wkb(batch['geometry'].to_numpy(zero_copy_only=False)))
    batch = pd.DataFrame({'lon': xy[:, 0], 'lat': xy[:, 1], 'prediction': batch['prediction'].to_numpy()})
    kept.append(batch[batch.lon.between(bbox[0], bbox[2]) & batch.lat.between(bbox[1], bbox[3])])
pixels = pd.concat(kept, ignore_index=True)
sites  = pd.read_parquet(path_sites)
sites  = sites[sites.longitude.between(bbox[0], bbox[2]) & sites.latitude.between(bbox[1], bbox[3])]

values  = np.concatenate([pixels.prediction, sites.observed])
norm    = Normalize(*np.nanpercentile(values, [2, 98]))  # one scale for both layers
fig, ax = BaseMap(bbox=bbox).plot()
image   = ax.scatter(pixels.lon, pixels.lat, c=pixels.prediction, cmap='viridis', norm=norm, s=3, linewidths=0, zorder=3, rasterized=True)
ax.scatter(sites.longitude, sites.latitude, c=sites.observed, cmap='viridis', norm=norm, s=36, edgecolors='black', linewidths=0.6, zorder=4)
ax.scatter([], [], s=36, facecolor='white', edgecolors='black', linewidths=0.6, label=f'{len(sites):,} sites, observed')
ax.legend(loc='upper left', fontsize=7, framealpha=0.9, edgecolor='none')
Colorbar.attach(image, ax, label='Total nitrogen (mg/l)')
ScaleBar().plot(ax)
fig.savefig('overlay_observed.png', dpi=300, bbox_inches='tight')
```

When the sites carry residuals, they are a different quantity, so they get a scale of their
own: a diverging one centred on zero with equal limits either side, and a second colour bar
under the map. The sites are sorted so that the largest residuals are drawn last, on top. The
bar's label says which way the residual is taken; here it is predicted minus observed, so red
is over-prediction:

```python
sites   = sites.loc[sites.residual.abs().sort_values().index]
limit   = np.nanpercentile(sites.residual.abs(), 98)
fig, ax = BaseMap(bbox=bbox).plot()
image   = ax.scatter(pixels.lon, pixels.lat, c=pixels.prediction, cmap='viridis', norm=norm, s=3, linewidths=0, zorder=3, rasterized=True)
dots    = ax.scatter(sites.longitude, sites.latitude, c=sites.residual, cmap='RdBu_r', norm=Normalize(-limit, limit), s=36, edgecolors='black', linewidths=0.6, zorder=4)
Colorbar.attach(image, ax, label='Predicted total nitrogen (mg/l)')
Colorbar.attach(dots, ax, label='Residual, predicted − observed (mg/l)', orientation='horizontal', pad=0.08)
ScaleBar().plot(ax)
fig.savefig('overlay_residuals.png', dpi=300, bbox_inches='tight')
```

What the choices are for:

- **Marker sizes.** `s` is a marker's area in points², fixed on the page whatever the map
  shows, so it is set per map. On this box a point is about 70 m, so `s=3`, a circle 2 points
  across, makes neighbouring pixels touch: the rivers read as lines, with the steps of the
  90 m cells still visible. `s=36` makes a site three times a pixel's width. A larger box
  needs both smaller; on one 5° across, 0.7 and 14 keep the network visible between the sites.
- **Colour limits.** The shared scale spans the 2nd to 98th percentile of both layers
  together, so it covers the range this box shows, and a few extremes do not flatten the
  rest; anything beyond takes the end colour. The residual scale is symmetric about zero, out
  to the 98th percentile of the residuals' size.
- **`zorder`.** The pixels at 3 sit above the land and below the sites at 4.
- **`rasterized=True`.** A PDF or SVG then holds the pixels as one image while the sites,
  coastlines and text stay vector, so the file stays small.
- **Reading in batches.** A continental prediction file holds tens of millions of pixels, and
  a small box needs a few thousand of them. Read whole into a GeoDataFrame, a file of 26 M
  pixels peaked at 7.7 GB of memory; in batches of a million, keeping only the box, at 0.8 GB
  (5 November 2026).

## Redraw the logo and the banner

The logo is a hemispherical tea bowl that is half a globe, on a saucer that is its map; the
banner sets it beside the wordmark ploTea. Both are drawn from geometry by two scripts, so a
change is made in their constants (view elevation, tea level, colours, font) and redrawn:

```bash
./scripts/plot_logo.py docs/_static                                        # plotea_logo.{svg,pdf,png} and a 64 px PNG
./scripts/plot_banner.py docs/_static                                      # plotea_banner.{svg,pdf,png}, the README heading
./scripts/plot_banner.py docs/_static --font 'URW Gothic' --weight normal  # another weight, or a font file's path
```

The banner draws its wordmark as glyph outlines, so it shows in the chosen font on any
machine, GitHub included, without the font installed. Its two colours read on a light page
and a dark one, so one transparent file serves both GitHub themes. -->
