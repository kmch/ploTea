<h1 align="center">
  <img src="docs/_static/plotea_banner.svg" alt="plotea" width="520">
</h1>

Maps carry much of the evidence in the Earth and environmental sciences, from the catchments
of a hydrological study to the land a city has spread over. Drawing one fit for a journal
still takes more work than it should: the projection has to suit the region, elevation and
rivers have to be found, downloaded and cut to it, rasters too large to draw have to be
downsampled without inventing values, and every layer has to sit in the right order and
style. plotea is a Python package that draws such a map of any region in one line. Given a
named region or a longitude–latitude box, it centres an equal-area projection on the box,
fetches the Copernicus digital elevation model (European Space Agency, 2022) and HydroRIVERS
(Lehner & Grill, 2013) for it and caches them, downsamples only what is too large to draw,
with a warning saying how much was lost, and returns a matplotlib figure (Hunter, 2007), drawn
through cartopy (Elson et al., 2026), on which rasters, lines and points of one's own go on in
plain longitude and latitude. The figures of a paper then share one look, and each can be
redrawn from its script.

## Quick start

Install with [pixi](https://pixi.sh), which builds the environment from `pixi.lock`, with
plotea in it editable:

```bash
git clone https://github.com/kmch/plotea.git
cd plotea
pixi install
pixi run check                                                    # prints a path inside this clone
```

Then draw a map:

```python
import plotea

fig, ax = plotea.BaseMap('nile_delta', relief=True).plot()        # a named region: sorted(plotea.ROIS)
fig, ax = plotea.BaseMap([30.9, 30.75, 31.5, 31.25]).plot()       # any box: lon0, lat0, lon1, lat1
```

Run Python in the environment with `pixi run python script.py`, `pixi shell` or
`pixi run jupyter lab`. For conda, pip and troubleshooting, see [Installation](#installation).

## Installation

### With pixi

[Install pixi](https://pixi.sh/latest/installation/) (one command, no administrator rights),
then, in the clone:

```bash
pixi install                                                      # the default environment, from pixi.lock
pixi run check                                                    # plotea imports from this clone
pixi run test                                                     # the offline tests
```

`pixi.lock` pins the versions for Linux, macOS (Intel and Apple silicon) and Windows; it is
tested on Linux. The
environment holds plotea and its dependencies from conda-forge, with the HEALPix layer,
Jupyter and pytest. The tasks are `check`, `test`, `test-network` and `example`; `pixi task
list` describes them.

### With conda

```bash
conda env create -f environment.yml                               # a `plotea` environment, plotea in it editable
conda activate plotea
python -c "import plotea; print(plotea.__file__)"                 # the path printed is in this clone
```

### Into an existing environment

```bash
pip install --no-deps git+https://github.com/kmch/plotea.git      # the latest commit, not editable
pip install --no-deps -e path/to/plotea                           # or from a clone, editable
```

`--no-deps` keeps pip from installing its own builds of GDAL, PROJ and GEOS over
conda-forge's. Without conda, `pip install -e .` in the clone takes the dependencies from
`pyproject.toml`. The extras are `.[dggs]` for the HEALPix layer and `.[dev]` for the tests.

### Troubleshooting

- **`import plotea` fails in GDAL, PROJ or GEOS**, with a version mismatch or a missing
  symbol: pip has installed its own builds of them beside conda-forge's. Install into a fresh
  pixi or conda environment, or pass `--no-deps` to pip.
- **The first map of a region is slow, or fails offline.** The first call for a box downloads
  its relief and rivers, and later calls read them from the cache (`~/.cache/plotea`, or
  `$PLOTEA_CACHE_DIR`). Offline, draw a shipped example: `plotea.Example('uluru').basemap(streams=False).plot()`.
- **A warning says a box was downsampled.** A box more than 2000 px across is downsampled to
  2000 px, and the warning says by how much and how to keep every pixel
  (`plotea.Copernicus(box, max_px=N)`).
- **The text is not in Arial.** Arial is not installed, and matplotlib falls back to another
  sans-serif font.

## Examples

### What one line does

<p align="center">
  <img src="docs/_static/basemap_workflow_flowchart.png" alt="The steps BaseMap(roi).plot() takes, with and without relief=True" width="620">
</p>

`BaseMap(roi).plot()` centres the projection on the region and draws land and sea from
Natural Earth (Natural Earth, n.d.). With `relief=True` it fetches the Copernicus relief and
water mask and the HydroRIVERS rivers for the box plus a 3% margin, downsamples what is more
than 2000 px across, caches them, then shades the relief, reprojects it onto the map and draws
the rivers cut at the coast and at lakes. Data are grey boxes and steps white; dashed
connectors are taken only with `relief=True`.

### Land cover of the Nile delta

<p align="center">
  <img src="docs/_static/nile_delta_land_cover.png" alt="ESA WorldCover land cover of the Nile delta on a plotea basemap" width="720">
</p>

ESA WorldCover 10 m 2021 (Zanaga et al., 2022) for the `'nile_delta'` box, downsampled to
3000 px across by the most common class, on a basemap in the sea's colour. Drawn by
[`examples/plot_nile_delta_land_cover.py`](examples/plot_nile_delta_land_cover.py)
(`pixi run example`); its core, without the legend and the recoloured water, is:

```python
cover   = plotea.Raster.from_worldcover('nile_delta', max_px=3000)     # fetched once, then cached
fig, ax = plotea.BaseMap(**cover.basemap_options('nile_delta')).plot()  # the map the raster goes on
cover.plot(ax=ax, max_px=3000)                                          # reads only what the map shows
plotea.ScaleBar(length_km=50, location='lower right').plot(ax)
```

### More

Every part of a map is a layer, an object with `plot(ax)`, so more can go on after the map is
drawn, or be handed to it: `plotea.Streams('rivers.gpkg').plot(ax=ax)`, or
`plotea.BaseMap('nile_delta', layers=[...])`. Each layer carries its own colour and drawing
order (`plotea.ZORDER`), and keywords given to it override them.

- [`examples/plot_basemap.ipynb`](examples/plot_basemap.ipynb): the shipped examples, one
  offline; the layers one by one; a land-cover raster; treatment plants on top, as a layer.
- [`examples/plotea.ipynb`](examples/plotea.ipynb): the Mount Fuji tour of what a raster says
  about itself, decimated reads, colour blended with relief, a panel layout and the same DEM
  on HEALPix cells.
- [`HOWTO.md`](HOWTO.md): recipes, such as downloading a box of the Copernicus DEM or
  rebuilding the example data.

## Citing

To cite this repository:

> Chrapkiewicz, K. (2026). *plotea: Publication-quality maps* (Version 0.1.0) [Computer
> software]. GitHub. https://github.com/kmch/plotea

```bibtex
@software{chrapkiewicz2026plotea,
  author  = {Chrapkiewicz, Kajetan},
  title   = {plotea: Publication-quality maps},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/kmch/plotea},
}
```

If you use any part of this repository in your research, please also cite:

> Chrapkiewicz K., Lipp A.G., Barron L.P., Barnes R., Roberts G.G. (2024). **Apportioning
> sources of chemicals of emerging concern along an urban river with inverse modelling.**
> *Science of the Total Environment*. https://doi.org/10.1016/j.scitotenv.2024.172827

```bibtex
@article{chrapkiewicz2024apportioning,
  author  = {Chrapkiewicz, Kajetan and Lipp, Alex G. and Barron, Leon P. and
             Barnes, Richard and Roberts, Gareth G.},
  title   = {Apportioning sources of chemicals of emerging concern along an urban
             river with inverse modelling},
  journal = {Science of the Total Environment},
  year    = {2024},
  doi     = {10.1016/j.scitotenv.2024.172827},
}
```

Cite the data you draw, too: the Copernicus DEM, HydroRIVERS, HydroLAKES (Messager et al.,
2016) and ESA WorldCover, in the references below. The Copernicus DEM asks for the notice
"© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS
by the European Union and ESA; all rights reserved". HydroRIVERS is free to use but not to
redistribute, so plotea ships none of it; the sources of the shipped example data are in
[`plotea/data/SOURCES.md`](plotea/data/SOURCES.md).

## References

Elson, P., Sales de Andrade, E., Lucas, G., May, R., Comer, R., Hattersley, R., et al. (2026).
*SciTools/cartopy* (Version 0.26.0) [Computer software]. Zenodo.
https://doi.org/10.5281/zenodo.1182735

European Space Agency. (2022). *Copernicus DEM* [Data set]. https://doi.org/10.5270/ESA-c5d3d65

Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science &
Engineering, 9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55

Lehner, B., & Grill, G. (2013). Global river hydrography and network routing: Baseline data
and new approaches to study the world's large river systems. *Hydrological Processes, 27*(15),
2171–2186. https://doi.org/10.1002/hyp.9740

Messager, M. L., Lehner, B., Grill, G., Nedeva, I., & Schmitt, O. (2016). Estimating the volume
and age of water stored in global lakes using a geo-statistical approach. *Nature
Communications, 7*, 13603. https://doi.org/10.1038/ncomms13603

Natural Earth. (n.d.). *Natural Earth: Free vector and raster map data at 1:10m, 1:50m, and
1:110m scales*. https://www.naturalearthdata.com

Zanaga, D., Van De Kerchove, R., Daems, D., De Keersmaecker, W., Brockmann, C., Kirches, G., et
al. (2022). *ESA WorldCover 10 m 2021 v200* [Data set]. Zenodo.
https://doi.org/10.5281/zenodo.7254221
