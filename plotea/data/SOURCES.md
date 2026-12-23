# Example data: sources and licences

Seven regions, each a key of `plotea.ROIS` and an `Example` in `plotea.example_datasets`: the Ganges-Brahmaputra delta, the Grand Canyon, K2, the Mississippi delta, Mount Fuji, the Nile delta and Uluru. Each file covers the region plus the 3% margin `BaseMap` fetches, at most 2000 px across.

| Files | What | Source | Licence |
| --- | --- | --- | --- |
| `*_elv.tif` | Elevation, m, Int16, water as nodata (-9999); 3 arc seconds, coarser where a region is more than 2000 px across | Copernicus DEM GLO-90, from the public AWS bucket `copernicus-dem-90m` | Free to reproduce and distribute with the notice below |
| `*_water.tif` | Water-body classes, uint8: 0 land, 1 ocean, 2 lake, 3 river; on the elevation's grid | The Copernicus DEM GLO-90 water-body mask (WBM) | As the elevation |
| `*_lakes.gpkg` | Lake polygons touching the region: `Hylak_id`, `Lake_name`, `Lake_area` | HydroLAKES v1.0 (Messager et al. 2016, Nature Communications 7:13603, doi:10.1038/ncomms13603) | CC BY 4.0 |

Copernicus notice: "© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved". The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of the Copernicus WorldDEM-90.

Rivers are not included: HydroRIVERS may not be redistributed, so `Example(name).basemap()` downloads them on first use.

Rebuilt by `scripts/write_example_data.py`.
