# Data access and release status

## During peer review

The code repository remains private, and the companion package is being prepared for
upload to an unpublished Zenodo draft. Once the files have been uploaded and verified,
a confidential preview link may be supplied to the editor under the journal's review
procedure. We have reserved dataset DOI `10.5281/zenodo.23282653` for the draft, but it
will not resolve publicly until the record is published.

## Upon acceptance

We intend to publish the eligible, non-restricted analysis-ready data and
machine-readable results on Zenodo, make this repository public, tag a fixed software
release, and archive that release separately. The final article and this file will then
contain the public dataset and software DOIs.

## Redistribution boundary

The analysis-ready panel is derived from Landsat products processed in Google Earth
Engine. USGS states that Landsat data may be used and redistributed without restriction
with source acknowledgement. Nevertheless, public release of project-generated derivatives,
the LULC output, the manually drawn boundary, and collaborator-contributed materials is
conditional on final contributor approval and provenance review.

The data record therefore uses a review-stage data notice rather than assigning a
blanket open-data license prematurely. No training/reference imagery, proprietary
basemap tiles, collaborator correspondence, or internal project records are included.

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
