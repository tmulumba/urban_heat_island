# Companion data

Large files are distributed through the companion Zenodo data record and are not
tracked in Git. The panel is transferred as twelve annual Parquet files. From the
downloaded record's root, first run `python tools/assemble_panel_shards.py --root .`.
Then copy only the record's `data/analysis`, `data/context`, and `data/provenance`
directories into this directory. The minimum full-run layout after assembly is:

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

We have reserved dataset DOI `10.5281/zenodo.23282653` for the unpublished Zenodo
draft. It is not yet a publicly resolvable download link. Verify files obtained through
authorized review access, or after publication, using the record's `SHA256SUMS` file.
