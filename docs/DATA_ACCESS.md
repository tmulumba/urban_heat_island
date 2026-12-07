# Data access and licensing

## Public records

We provide the analysis-ready data, fixed machine-readable results, source geometry,
documentation, and a versioned code snapshot through the companion Zenodo record:
<https://doi.org/10.5281/zenodo.23282653>. We maintain the analysis code at
<https://github.com/tmulumba/urban_heat_island> under the MIT License.

## Redistribution boundary

We release the project-generated tabular data, derived results, documentation, and
original geospatial vector layers in the Zenodo record under CC BY 4.0. We release the
analysis code separately under the MIT License. These licenses apply only to materials
we created and have authority to license.

The analysis-ready panel is derived from Landsat products processed in Google Earth
Engine. USGS states that Landsat data may be used and redistributed without restriction
with source acknowledgement. Original Landsat scenes remain subject to USGS terms.
We do not redistribute training/reference imagery, proprietary basemap tiles, ArcGIS
project files, third-party software, collaborator correspondence, or internal project
records. The published paper preserves the manually styled maps; the Zenodo record
provides the underlying project-generated GeoPackages instead of rendered basemap
imagery.

Relevant source identifiers:

- Landsat 8 Collection 2 Level-2 products: DOI `10.5066/P9OGBGM6`
- Landsat Collection 2 Level-1 products: DOI `10.5066/P975CC9B`
- Google Earth Engine data-processing environment: <https://earthengine.google.com/>

## Reproducibility boundary

The package reproduces the statistical analyses from the curated panel. Exact upstream
NDVI reconstruction is not currently possible because the execution-matched monthly
script and scene inventory were not retained. LST can be approximately reconstructed
from documented product, masking, conversion, temporal-compositing, boundary, and grid
information; see the data record's `docs/source_reconstruction.md`.

## Prior-work disclosure

Two members of this author team also contributed to Dahy et al. (2025), which examines
Abu Dhabi land-cover and seasonal land-surface-temperature trends over an overlapping
calendar period. The retained processing records do not establish whether the two
studies reused any monthly source rasters, LULC products, study boundary, extraction
grid, or preprocessing code. We therefore disclose potential upstream-data and
preprocessing overlap and do not represent the upstream inputs as independently
generated. The event-time estimands, spatial analyses, and machine-readable outputs in
the companion record correspond to the associated *Urban Climate* article.
