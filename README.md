# UNSEEN NBS: Morondava

Stress-testing nature-based solutions against unprecedented extremes. The JULES land
surface model is forced with SEAS5.1 extreme-event realisations under several land
covers, and the hydrology (runoff, ET, soil moisture, subsurface runoff) compared
against a 1980-2014 historical baseline.

As of the 2026-08-05 delivery: all 7 storylines of the Morondava flood catalogue times
3 land covers, plus a daily 1980-2014 historical run per land cover. The two
afforestation scenarios remain undelivered, so nothing here speaks to misguided
afforestation.

Two notebooks:

- `notebooks/02_Seven_Events.ipynb` is the analysis: seven events, nine sub-basins,
  elevation as an explanatory axis. Self-contained, and the one to read.
- `notebooks/01_morondava_pilot.ipynb` covers a superseded pre-catalogue storyline,
  kept only for its dump-sensitivity decomposition, delivered for that storyline alone.

A run is a (land cover, event) pair, so filenames live under each storyline's `runs`
block in `config.yaml`, not on the scenario. Absorbing a new delivery is a YAML edit.


## Setup

Everything runs through [uv](https://docs.astral.sh/uv/), which downloads its own
interpreter (3.12, pinned in `.python-version`). No system Python needed.

macOS and Linux, in a terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

Windows, in PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv sync
```

Open a fresh terminal between those two commands: the installer puts `uv` on PATH and
the running shell will not have picked that up. On Windows,
`winget install --id=astral-sh.uv -e` is an alternative, and
`winget install --id=Git.Git -e` gets git if the repo still has to be cloned.

`uv.lock` carries wheels for macOS (arm64 and Intel), Linux and 64-bit Windows, so no
compiler and no system GDAL are involved. Windows on ARM is the exception: cartopy and
rasterio publish no `win_arm64` wheel at the pinned versions, so the build falls back to
source and fails. Use an x86-64 Windows machine.

Never `pip install` or `conda install` into the environment. Use `uv add <package>` and
`uv run <command>`.

Every command below is a single line, and `$PWD` expands in bash, zsh and PowerShell
alike. Run them from the repo root.

### Data

`data/` and `docs/` are git-ignored, so a fresh clone has code but no model output. Copy
both in next to `config.yaml`. The delivery arrives cropped to a 12 x 16 box containing
the whole catchment (22 MB per storyline run, 1.36 GB per historical run).
`config.yaml` names every expected file and `load_config` reports all missing ones at
once, so a partial copy fails clearly rather than halfway through the analysis.

- `Seven_events/Event_A/` .. `Event_G/`: one directory per catalogue event, holding the
  three land-cover runs and that event's raw `Rainf.nc` forcing.
- `pilot/`: the superseded pilot storyline's three runs, for notebook 01.
- `e2o_Ddata_*_1980-2014.Daily.nc`: the three historical runs.
- `Morondava_subcatchments/`, `Morondava_2/`, `Morondava_Basin/`: the boundaries.
- `dump_sensitivity/`: the pilot's land covers re-run from the degraded run's restart
  state. What lets notebook 01 separate the vegetation acting during the event from the
  soil moisture that vegetation produced during spin-up.
- `landcover_arcgis.gdb` and `colours_lc_classes.xlsx`: source land cover, for the
  optional figure below.
- `derived/`: written by the two one-time scripts, not delivered.
- `docs/Events_from_Morondava_River_Catalogue.pdf`: how the seven events were selected.
  Read it before quoting a return period. No code reads it, so its absence breaks
  nothing; `data_notes.md` summarises it under "Storylines".

The analysis unit is the Morondava catchment, the union of the nine
`Morondava_subcatchments` sub-basins (21,658 km2). The `Morondava_2` ADM2 district is
drawn on every map for orientation but never selects a cell. Exactly one layer in
`boundaries.layers` carries `role: analysis`, and `load_config` refuses a config where
that is ambiguous. `Morondava_Basin` duplicates the dissolved sub-basins and is unused.

The two notebooks aggregate differently on purpose, so their numbers are not
interchangeable. Notebook 01 keeps whole cells whose centre falls inside the catchment
(29 cells). Notebook 02 also reports each sub-basin separately, and two sub-basins hold
no cell centre at all, so it clips generously (51 cells) and weights each cell by the
fraction of it inside the basin. That makes its catchment totals about 1.4% lower;
section 3 of notebook 02 prints both. See "Sub-basins as an analysis unit" in
`data_notes.md`.

Maps also draw a coastline, the one piece of map data not in `data/`: cartopy downloads
Natural Earth on first use (~1 MB) and caches it under `~/.local/share/cartopy`.
Without network the figures still render, minus the coastline, with one note printed.

### Jupyter kernel

Register once:

```bash
uv run python -m ipykernel install --user --name unseen-nbs --display-name "UNSEEN NBS (uv)"
```

Then open a notebook and pick the UNSEEN NBS (uv) kernel (top-right in VS Code, or
Kernel > Change Kernel). VS Code needs its Python and Jupyter extensions for that menu
to appear. Re-run the command if the project directory moves: the kernelspec stores an
absolute path to the venv, and a stale one fails with a confusing `FileNotFoundError`.

## Running it

Each notebook is paired via jupytext with a `.py` of the same name, and both paths must
work. From the repo root:

```bash
uv run python -m pytest tests/ -q                     # 65 tests
uv run python notebooks/02_Seven_Events.py            # headless
uv run python notebooks/01_morondava_pilot.py         # headless
```

Rebuild a notebook from its `.py` and run it with outputs:

```bash
uv run python -m jupytext --sync $PWD/notebooks/02_Seven_Events.py
uv run python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=unseen-nbs notebooks/02_Seven_Events.ipynb
```

jupytext needs an absolute path there; a relative one fails. A full pass over both
notebooks takes about 40 minutes.

Notebook 01 writes to `outputs/figures/` and `outputs/tables/`; notebook 02 writes to a
`seven_events/` subdirectory of each, so neither overwrites the other. The CSVs come out
byte-identical whichever path produced them, and `.gitattributes` normalises line
endings so a Windows run does not return a diff in every table.

Before calling a change done, check all four: tests pass, both headless `.py` files exit
0, the executed notebooks have no error cells and one image per figure (37 for notebook
01, 44 for notebook 02), and the CSVs match between the two paths.


## Optional: elevation

Needed only for the thematic map and the elevation analysis in notebook 02 (sections 2
and 7c). Without it the notebook prints a note and carries on.

JULES writes no orography field, so elevation comes from Copernicus DEM GLO-90:

```bash
uv run python scripts/fetch_elevation.py
```

Needs network once, about 40 MB, and writes `data/derived/elevation.tif`. No external
GDAL required: the tiles are cloud-optimised GeoTIFF on AWS open data with no
authentication, and the pinned `rasterio` reads them over `/vsicurl/`. Re-run only if
`elevation.bbox` in `config.yaml` changes.


## Optional: land-cover figure

Needed only for `09_land_cover_by_scenario.png`. Without it the notebooks print a note
and carry on.

The land cover ships as rasters inside an ArcGIS geodatabase
(`data/landcover_arcgis.gdb`). Reading those needs GDAL 3.7+ with raster support in its
`OpenFileGDB` driver, which this project's `rasterio` wheel lacks. Adding the `gdal`
package would drag in system headers and a compiler and break differently on every
machine, so extraction is a one-time step outside the environment:

```bash
uv run python scripts/export_land_cover.py
```

It writes GeoTIFFs and a class/colour table to `data/derived/`, one raster per scenario,
remapped onto one shared code scheme so a single colour lookup is correct for all of
them. Re-run if the geodatabase or `data/colours_lc_classes.xlsx` changes.

The script finds a usable GDAL itself, testing candidates by opening the geodatabase
rather than trusting version numbers: PATH first, then conda and mamba environments
under your home directory, then Homebrew on macOS and OSGeo4W or QGIS on Windows. If it
finds none it says so and stops. Get one with:

```bash
conda create -n gdal -c conda-forge gdal
```

`brew install gdal` on macOS and the OSGeo4W installer on Windows are alternatives.
Nothing needs activating: the script only borrows `gdalinfo` and `gdal_translate`.

## Layout

- `config.yaml`: single source of truth. Paths, scenarios, storylines and their run
  files, windows, variables, unit conventions, boundary layers and clip rules, map line
  styling.
- `src/`: `io.py` (load, units, boundaries, clipping, elevation), `events.py`
  (event-relative time), `metrics.py` (metrics and spatial aggregation), `plotting.py`
  (figures).
- `tests/test_pipeline.py`: fast unit tests on synthetic data. Locks in what is easy to
  get wrong silently: the flux-vs-state unit rule, the end-of-period time fix, and the
  sub-basin weighting.
- `scripts/fetch_elevation.py`: Copernicus DEM to GeoTIFF. One-time, needs network.
- `scripts/export_land_cover.py`: geodatabase rasters to GeoTIFF. One-time, needs an
  external GDAL (above).
- `scripts/subset_to_hub.py`: crops a full-domain run to the catchment. Dormant, since
  the delivery already arrives cropped.
- `notebooks/`: `02_Seven_Events.ipynb` and `01_morondava_pilot.ipynb`, each paired with
  a percent-format `.py` for headless runs.
- `outputs/figures`, `outputs/tables`: rewritten on every run. 37 figures and 7 tables
  from notebook 01; 44 figures and 9 tables from notebook 02 under `seven_events/`.
- `data_notes.md`: running log of data quirks and provenance.


## What it shows

### The seven events (notebook 02)

Whole catchment, degraded baseline, max 1-day runoff:

- Restoration lowers peak runoff in every case. All 126 (event, sub-basin, land cover)
  comparisons are reductions, between -15.1% and -39.4% at catchment scale, holding
  across a fourfold range of event magnitude and across upstream-driven,
  downstream-driven and double-peaked storms.
- The effect is stronger in the higher sub-basins, from about -3% in the lowest to -47%
  in the highest. Rank correlation with mean elevation runs -0.57 to -0.97, significant
  in six of the seven events. Elevation is a proxy here, not a mechanism: the high
  sub-basins are also where the land cover changes most, and nothing yet separates the
  two.
- The reduction is entirely infiltration-excess runoff, in all 14 (event, cover)
  comparisons, with soil water gained across the event up in all 14 and the ET change an
  order of magnitude smaller. Faster infiltration, not more storage or more evaporation.
- Three events (A, D, F) exceed every one of the 35 historical years on both rainfall
  and runoff. The rest do not, because the catalogue selects on GloFAS discharge at one
  river cell while we measure catchment-mean runoff over 21,658 km2. Return period is a
  poor predictor of how extreme an event looks in our metric.
- The benefit may shrink as events grow (rho = +0.45), but with seven events p = 0.310.
  Direction only, not a result.

Caveats in `data_notes.md`, "Results: the seven events".

### The pilot (notebook 01)

One storyline, catchment scale, degraded baseline. The event sits outside the whole
1980-2014 record: 123.3 mm/day catchment rainfall and 68.6 mm/day runoff, against
historical annual-maximum medians of 45.8 and 12.3, with zero of 35 years reaching
either. Restoration cuts peak 1-day runoff from 68.6 to 60.0 mm/day (fully restored) and
60.9 (multi-use), and the `data/dump_sensitivity/` runs attribute ~91% of that to land
cover acting during the event rather than a head start from spin-up. Over the 35-year
record the same covers lower typical annual flood peaks by ~20%, a bigger relative
effect than on the extreme event.

Those figures are over the catchment. The pilot originally summarised over the ADM2
district, giving 168.9 / 115.3 mm/day and a ~5% reduction: same model output, different
averaging area. Anything quoting the old numbers predates 2026-08-03.

### Where to look

`outputs/figures/seven_events/`, in reading order:

| figure | shows |
|---|---|
| `00_thematic_elevation` | elevation, sub-basins and boundaries. Where the SB codes are on the ground, and the line convention for every other map |
| `01_event_timeseries_event_*` | catchment rainfall, runoff, soil moisture, ET against days from t0, one per event |
| `02_subcatchment_max1day_grid` | the headline: peak runoff by event and sub-basin, bars per land cover |
| `02b_union_max1day_bars` | the same at catchment scale |
| `02c_change_vs_elevation` | percentage change against sub-basin mean elevation |
| `03_change_*_grid` | per-cell change in peak 1-day runoff, one panel per event, shared scale |
| `04*_historical_*` | the events against the 1980-2014 record, by sub-basin and whole catchment |
| `05_pft_*`, `05b_pft_change_*` | the model's own land-cover fractions, 13 surface types |
| `09_land_cover_by_scenario` | source land cover per scenario over the modelled domain |
| `12_reduction_vs_magnitude` | does the benefit hold as events grow |

`outputs/tables/seven_events/` carries the same results as CSV: `headline_findings.csv`
is the summary, `metrics_subcatchment.csv` and `comparison_subcatchment.csv` the
per-sub-basin detail, `mechanism_runoff_split.csv` the infiltration-excess evidence.

`outputs/figures/` and `outputs/tables/` (no subdirectory) hold notebook 01's artefacts,
including `dump_decomposition.csv`, the only place the land-cover effect is separated
from the antecedent state.
