# UNSEEN NBS: Morondava pilot

Stress-testing nature-based solutions against unprecedented extremes. The JULES land
surface model is forced with a SEAS5.1 extreme-event realisation under several land
covers, and the hydrology (runoff, ET, soil moisture, subsurface runoff) compared
against a 1980-2014 historical baseline.

State as of the 2026-07-30 delivery: 1 storyline, 3 land covers, plus a daily
1980-2014 historical run for each. The two afforestation scenarios are undelivered;
they sit in `config.yaml` with `available: false` and are skipped

Results are summarised over the Morondava catchment (the union of nine HydroBASINS
sub-basins) with the administrative region as an overlay.


## Setup

Everything runs through [uv](https://docs.astral.sh/uv/). No system Python needed: uv
downloads its own interpreter (3.12, pinned in `.python-version`).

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

Open a fresh terminal between those two commands. The installer puts `uv` on PATH and
the shell already running will not have picked that up. On Windows
`winget install --id=astral-sh.uv -e` is an alternative, and
`winget install --id=Git.Git -e` gets git if the repo still has to be cloned.

`uv sync` reads `uv.lock`, which carries wheels for macOS (arm64 and Intel), Linux and
64-bit Windows. Every dependency installs as a prebuilt wheel on those, so no compiler
and no system GDAL are involved. Windows on ARM is the exception: cartopy and rasterio
publish no `win_arm64` wheel at the pinned versions, so uv falls back to building them
from source and that fails. Use an x86-64 Windows machine.

Never `pip install` or `conda install` into the environment. `uv add <package>` to add a
dependency, `uv run <command>` to run anything inside it.

### Shells

Every command below is a single line with no backslash continuations, and `$PWD` expands
in bash, zsh and PowerShell alike, so the same text works in all three. Run them from the
repo root.

### Data

`data/` is not in the repository (it is in `.gitignore`), so a fresh clone has code but
no model output. Copy the delivered `data/` folder in next to `config.yaml` and nothing
else is needed: it arrives cropped to a 12 x 16 box containing the whole catchment
(22 MB per storyline run, 1.36 GB per historical run), ready to open. `config.yaml`
names every file expected and `load_config` reports all the missing ones at once, so a
partial copy fails clearly rather than halfway through the analysis.
`scripts/subset_to_hub.py` is kept for a future full-domain delivery.

What the folder holds, beyond the storyline and historical runs:

- `Morondava_subcatchments/`, `Morondava_2/`, `Morondava_Basin/`: the boundaries.
- `dump_sensitivity/`: the same land covers re-run from the degraded run's restart
  state. What lets the analysis separate "the vegetation acting during the event"
  from "the wetter or drier soil that vegetation produced during spin-up".
- `landcover_arcgis.gdb` and `colours_lc_classes.xlsx`: source land cover, for the
  optional figure below.

Results are summarised over the Morondava catchment, the union of the nine
`Morondava_subcatchments` sub-basins (21,658 km2, 29 grid cells by cell centre). The
`Morondava_2` ADM2 district and the individual sub-basins are drawn on every map for
orientation but never select a cell. Which one is which is `boundaries.layers` in
`config.yaml`; exactly one carries `role: analysis`, and `load_config` refuses a
config where that is ambiguous. `Morondava_Basin` covers the same ground as the
dissolved sub-basins and is unused.

Maps also draw a coastline, which is the one piece of map data not in `data/`:
cartopy downloads Natural Earth on first use (~1 MB) and caches it under
`~/.local/share/cartopy`. If the machine has no network the figures still render,
minus the coastline, with one note printed.

### Jupyter kernel

Register once:

```bash
uv run python -m ipykernel install --user --name unseen-nbs --display-name "UNSEEN NBS (uv)"
```

Then open `notebooks/01_morondava_pilot.ipynb` and pick the UNSEEN NBS (uv) kernel
(top-right in VS Code, or Kernel > Change Kernel). VS Code needs its Python and Jupyter
extensions for that menu to appear. Re-run the command if the project directory moves:
the kernelspec stores an absolute path to the venv, and a stale one fails with a
confusing `FileNotFoundError`.

## Running it

The notebook is paired via jupytext with `notebooks/01_morondava_pilot.py`. Both paths
must work. From the repo root:

```bash
uv run python -m pytest tests/ -q                     # 55 tests
uv run python notebooks/01_morondava_pilot.py         # headless
```

Rebuild the notebook from the `.py` and run it with outputs:

```bash
uv run python -m jupytext --sync $PWD/notebooks/01_morondava_pilot.py
uv run python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=unseen-nbs notebooks/01_morondava_pilot.ipynb
```

jupytext needs an absolute path there; a relative one fails.

Both write the same figures to `outputs/figures/` and tables to `outputs/tables/`.
The CSVs come out byte-identical either way. pandas writes them with the platform line
terminator, so `.gitattributes` normalises the repository to LF and a Windows run does
not come back as a diff in every table.

Before calling a change done, check all four: tests pass, the headless `.py` exits 0,
the executed notebook has no error cells and one image per figure (37 currently), and
the CSVs match between the two paths.


## Optional: land-cover figure

Skip unless you want `09_land_cover_by_scenario.png`. It is not wired into the
environment; the notebook prints a note and carries on without it.

Why separate: the land cover ships as rasters inside an ArcGIS geodatabase
(`data/landcover_arcgis.gdb`). Reading those needs GDAL 3.7+ built with raster support
in its `OpenFileGDB` driver, which this project's `rasterio` wheel lacks
(`OpenFileGDB` appears in the vector driver list only). Adding the `gdal` package would
drag in system headers and a compiler, and break differently on every machine. Not
worth it for one context map.

So extraction is a one-time step outside the environment:

```bash
uv run python scripts/export_land_cover.py
```

It writes GeoTIFFs and a class/colour table to `data/derived/`, one raster per
scenario, remapped onto one shared code scheme so a single colour lookup is correct
for all of them. After that the figure works with plain `rasterio`. Re-run if the
geodatabase or `data/colours_lc_classes.xlsx` changes.

The script finds a usable GDAL itself, testing candidates by opening the geodatabase
rather than trusting version numbers. It looks at whatever is on PATH, then at conda and
mamba environments under your home directory, then at Homebrew on macOS and OSGeo4W or
QGIS on Windows. If it finds none it says so and stops. Get one with:

```bash
conda create -n gdal -c conda-forge gdal
```

That works on all three platforms. `brew install gdal` on macOS and the OSGeo4W installer
on Windows are alternatives. No need to activate anything: the script only borrows
`gdalinfo` and `gdal_translate` (`.exe` on Windows).

## Layout

- `config.yaml`: single source of truth. Paths, scenarios, storylines, windows,
  variables, unit conventions, boundary layers and the clip rule, map line styling.
- `src/`: `io.py` (load, units, boundaries, clipping), `events.py` (event-relative
  time), `metrics.py` (metrics), `plotting.py` (figures).
- `tests/test_pipeline.py`: fast unit tests on synthetic data, no large files. Locks
  in the things that are easy to get wrong silently, notably the flux-vs-state unit
  rule and the end-of-period time fix.
- `scripts/subset_to_hub.py`: crops a full-domain run to the catchment. One-time, not part of
  the analysis.
- `scripts/export_land_cover.py`: geodatabase rasters to GeoTIFF. One-time, needs an
  external GDAL (above).
- `notebooks/01_morondava_pilot.ipynb`: the analysis, paired with a percent-format
  `.py` for headless runs.
- `outputs/figures`, `outputs/tables`: generated artefacts. 37 figures and 7 tables,
  all rewritten on every run.
- `data_notes.md`: running log of data quirks and provenance.


## What it shows

Catchment scale, degraded baseline:

- The storyline event sits outside the whole 1980-2014 record. 123.3 mm/day catchment
  rainfall, 68.6 mm/day runoff, against historical annual-maximum medians of 45.8 and
  12.3. Zero of 35 years reach either.
- Restoration cuts the flood response by about 12%. Peak 1-day runoff drops 68.6 to
  60.0 mm/day (fully restored) and 60.9 (multi-use), with per-cell reductions up to
  42.9 mm/day inland. The `data/dump_sensitivity/` runs attribute ~91% of that to land
  cover acting during the event, not a head start from spin-up.
- Over the 35-year record the same covers lower typical annual flood peaks by ~20%, a
  bigger relative effect than on the extreme event, so the benefit may attenuate at the
  extreme end. Caveats on all three in `data_notes.md`.

Those figures are over the catchment. The pilot originally summarised over the ADM2
district, which gave 168.9 / 115.3 mm/day and a ~5% reduction. Same model output,
different averaging area. Anything quoting the old numbers predates 2026-08-03.

### Where to look

`outputs/figures/`, in reading order:

| figure | shows |
|---|---|
| `00_boundary_over_grid` | rainfall on t0 with all boundaries. Sets the line convention for every other map |
| `01_event_timeseries` | catchment rainfall, runoff, soil moisture, ET against days from t0 |
| `02_metric_bars`, `02b_dump_decomposition` | peak runoff by scenario, then split into land cover vs spin-up |
| `03_change_*` | per-cell change in peak 1-day runoff, one map per scenario |
| `04*_historical_*` | the storyline event against the 1980-2014 record |
| `05_pft_*`, `05b_pft_change_*` | the model's own land-cover fractions, 13 surface types |
| `09_land_cover_by_scenario` | source land cover per scenario over the modelled domain |

`outputs/tables/` carries the same results as CSV. `headline_findings.csv` is the
summary; `dump_decomposition.csv` is the one to read before quoting any restoration
effect, since it separates the land cover from the antecedent state.
