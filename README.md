# Urban heat island analysis for Abu Dhabi

This repository contains the analysis code for **“Temperature Trajectories and
Spatial Signatures Around Sustained Urban Greening in Abu Dhabi.”** It reproduces
the reported statistical analyses, machine-readable tables, and programmatically
generated figures from a curated analysis-ready dataset.

## Scope

The reproducible starting point is the harmonized monthly pixel panel. The package
does **not** claim bitwise reconstruction of the upstream Landsat exports: the exact
historical NDVI workflow, scene inventory, and some export settings were not retained.
For the four maps styled in ArcGIS Pro, we supply the source GeoPackages rather than
the rendered basemap images. Their manual cartographic styling is not automated.

The release is split deliberately:

- this GitHub repository contains code, documentation, configuration, synthetic
  smoke-test data, and small non-sensitive provenance metadata;
- the companion Zenodo dataset contains the approximately 11.1 GB analysis panel,
  supporting geometry, event clocks, and machine-readable results.

We archive the companion data and fixed analysis outputs on Zenodo at
<https://doi.org/10.5281/zenodo.23282653>. The Zenodo record also contains an exact
snapshot of the versioned code release represented by this repository.

## Quick start

```bash
conda env create -f environment.yml
conda activate uhi
python -m unittest discover -s tests -v
python scripts/validate_release.py --code-root .
```

Download the companion data record, verify its annual panel shards, and use the
record's `tools/assemble_panel_shards.py` helper to create the single-file analysis
layout. Then copy only its `data/analysis`, `data/context`, and `data/provenance`
directories into this repository's `data/` directory. Confirm that
`data/analysis/panel_enriched.parquet` exists, then follow
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Directory layout

```text
config/                 analysis constants and the ordered execution manifest
data/                   documentation and Zenodo extraction location (large files ignored)
docs/                   data access, methods, and reproduction instructions
scripts/                allowlisted analysis and release-validation code
tests/                   dependency and logic smoke tests using synthetic data
reports/                 generated results (ignored, except directory placeholders)
```

## Computing requirements

The full workflow processes 825,525,531 pixel-month rows. A conservative starting
configuration is 64 GB RAM, 8 CPU cores, and at least 80 GB free working storage.
Several spatial steps are compute- and storage-intensive; runtimes depend strongly on
hardware. The supplied machine-readable results allow verification and figure/table
rebuilding without rerunning every expensive model.

## Release status and limitations

- Code license: MIT; see [`LICENSE`](LICENSE).
- Data and documentation license: CC BY 4.0 for project-generated materials that we
  have authority to license; see [`docs/DATA_ACCESS.md`](docs/DATA_ACCESS.md) for the
  component-specific boundary and third-party exclusions.
- No manuscript source, reviewer correspondence, internal workflow files, caches,
  credentials, or machine-specific paths belong in this repository.
- For questions about reuse, please contact us through the corresponding-author details
  listed in the article.

## Citation

Please cite the associated article and the companion Zenodo dataset. Machine-readable
citation information is provided in [`CITATION.cff`](CITATION.cff).
