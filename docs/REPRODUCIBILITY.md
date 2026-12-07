# Reproducing the analyses

## 1. Install the tested environment

```bash
conda env create -f environment.yml
conda activate uhi
python -m unittest discover -s tests -v
```

The file records the direct dependencies installed in the `uhi` environment we used
on 9 October 2026. Conda will resolve platform-specific compiled dependencies.

## 2. Install the companion data

The companion record is titled *Replication data for Temperature Trajectories and
Spatial Signatures Around Sustained Urban Greening in Abu Dhabi*. We have reserved DOI
`10.5281/zenodo.23282653` for its unpublished Zenodo draft; the DOI is not yet a public
download link. Obtain the dataset through authorized review access or, after
publication, through the DOI, and verify `SHA256SUMS`. Copy only its `data/analysis`,
`data/context`, and `data/provenance` directories into this repository's `data/`
directory. The logical panel is transferred as twelve annual Parquet files. Before
copying the data directories, run `python tools/assemble_panel_shards.py --root .` from
the downloaded record's root to create the single-file layout used by the tested
scripts. Do not extract the record's top-level README, `docs/`, or `code/`
directories over the code repository. Then run:

```bash
python scripts/validate_release.py --code-root . --require-data
```

The workflow starts from `data/analysis/panel_enriched.parquet`, a harmonized panel of
825,525,531 pixel-month records from April 2013 through December 2024. Raw Landsat/GEE
export reconstruction is outside the executable scope; see `docs/DATA_ACCESS.md`.

## 3. Run the ordered workflow

`config/pipeline_commands.txt` is the canonical command manifest. Execute one command
at a time from the repository root. Each non-comment line is a shell command and each
section records the result family it creates.

```bash
sed -n '1,260p' config/pipeline_commands.txt
```

The main stages are:

1. construct the ever-green risk-set cache and treatment clocks;
2. estimate the three direct-temperature estimands and specification family;
3. estimate seasonality and calendar-context summaries;
4. run receiver-side spatial, tile-month, and operator-envelope checks;
5. run untreated-neighbor event-time diagnostics;
6. build historical-support and scenario-sensitivity outputs;
7. rebuild reader-facing tables, figures, and GeoPackages.

All generated artifacts are written beneath `reports/`. They are ignored by Git so a
local full run cannot accidentally add gigabytes of caches to the repository.

## 4. Verify the outputs

The Zenodo record supplies frozen machine-readable results and checksums. Check that a
new run produced the five expected machine-readable JSON reports and that each parses
successfully with:

```bash
python scripts/validate_release.py --code-root . --require-data --results-root reports
```

This command is a structural validation, not a numerical comparison. For numerical
verification, compare the newly generated CSV/JSON fields against the corresponding
files listed in the record's `docs/result_index.csv`; floating-point output can differ
at the last displayed decimal across BLAS/platform implementations. The manuscript
reports values at the precision shown in the frozen summaries.

## Expected limitations

- The full run is large: 825.5 million panel rows and spatial caches that can exceed
  30 GB. Use at least 80 GB of free working storage.
- Cache files are rebuildable intermediates and are not archived.
- Four final maps were manually styled in ArcGIS Pro. Their clean source GeoPackages
  and frozen JPEGs are archived; exact typography and basemap styling are not scripted.
- The operator-envelope analysis uses documented grid geometry rather than replaying an
  unavailable upstream thermal-resampling chain.
