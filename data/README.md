# Companion data

Large files are distributed through the companion Zenodo data record and are not
tracked in Git. Copy only the record's `data/analysis`, `data/context`, and
`data/provenance` directories into this directory. The minimum full-run layout is:

```text
data/
  analysis/panel_enriched.parquet
  analysis/coordinates.parquet
  context/lulc_all.parquet
  provenance/operator_grid_metadata.json
  provenance/remote_sensing_provenance.json
  provenance/source_header_manifest.json
  provenance/study_boundary.gpkg
```

The record's top-level `derived/` and `machine_readable_results/` directories contain
frozen reference outputs. They are useful for inspection and numerical comparison but
are not cold-run inputs and should not be copied under this repository's `data/` tree.

The reserved dataset DOI will be inserted after the private Zenodo draft is finalized.
Verify downloaded files using the `SHA256SUMS` file supplied with that record.
