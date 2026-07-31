# UNSEEN NBS: Morondava pilot

Stress-testing nature-based solutions against unprecedented extremes. The JULES land
surface model is forced with a SEAS5.1 extreme-event realisation under several land
covers, and the hydrology (runoff, ET, soil moisture, subsurface runoff) compared
against a 1980-2014 historical baseline.

State as of the 2026-07-30 delivery: 1 storyline, 3 land covers, plus a daily
1980-2014 historical run for each. The two afforestation scenarios are undelivered;
they sit in `config.yaml` with `available: false` and are skipped. Adding one is a
YAML edit.


## Setup

Environment is [uv](https://docs.astral.sh/uv/). Nothing else is needed:

```bash
uv sync
```

### Data

Nothing to prepare. The delivery arrives cropped to a 12 x 16 box around the hub
(22 MB per storyline run, 1.36 GB per historical run), so `data/` is ready to open.
`scripts/subset_to_hub.py` is kept for a future full-domain delivery.

`data/old/` held the superseded delivery, the one with the unset soil ancillary, and
has been deleted; `data_notes.md` records what it held and why. Nothing depends on it.
It also held the raw SEAS5.1 forcing `Rainf.nc`, used only to cross-check that t0 is
the rainfall peak, so that check is now skipped (`driving_available: false`). The same
rainfall is in every model output as `precip`, and t0 is confirmed from that.

### Jupyter kernel

Register once:

```bash
uv run python -m ipykernel install --user --name unseen-nbs \
    --display-name "UNSEEN NBS (uv)"
```

Then open `notebooks/01_morondava_pilot.ipynb` and pick the UNSEEN NBS (uv) kernel
(top-right in VS Code, or Kernel > Change Kernel). Re-run it if the project directory
moves: the kernelspec stores an absolute path to the venv, and a stale one fails with
a confusing `FileNotFoundError`.

## Running it

The notebook is paired via jupytext with `notebooks/01_morondava_pilot.py`. Both paths
must work. From the repo root:

```bash
uv run python -m pytest tests/ -q                     # 38 tests
uv run python notebooks/01_morondava_pilot.py         # headless
```

Rebuild the notebook from the `.py` and run it with outputs:

```bash
uv run python -m jupytext --sync $PWD/notebooks/01_morondava_pilot.py
uv run python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=unseen-nbs \
    notebooks/01_morondava_pilot.ipynb
```

Both write the same figures to `outputs/figures/` and tables to `outputs/tables/`.
The CSVs come out byte-identical either way.

## Optional: regional land-cover figure

Skip unless you want `09_regional_land_cover_and_change.png`. It is not wired into the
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

It writes GeoTIFFs and a class/colour table to `data/derived/`. After that the figure
works with plain `rasterio`. Re-run only if the geodatabase or
`data/colours_lc_classes.xlsx` changes.

The script finds a usable GDAL itself (any conda env with `gdal >= 3.7`, or Homebrew),
testing candidates by opening the file rather than trusting version numbers. If it
finds none it says so and stops. Get one with:

```bash
conda create -n gdal -c conda-forge gdal      # or: brew install gdal
```

No need to activate it. The script only borrows `gdalinfo` and `gdal_translate`.

## Layout

- `config.yaml`: single source of truth. Paths, scenarios, storylines, windows,
  variables, unit conventions.
- `src/`: `io.py` (load, units, clipping), `events.py` (event-relative time),
  `metrics.py` (metrics), `plotting.py` (figures).
- `scripts/subset_to_hub.py`: crops a full-domain run to the hub. One-time, not part of
  the analysis.
- `scripts/export_land_cover.py`: geodatabase rasters to GeoTIFF. One-time, needs an
  external GDAL (above).
- `notebooks/01_morondava_pilot.ipynb`: the analysis, paired with a percent-format
  `.py` for headless runs. Notebooks `02_` and `03_` diagnosed the superseded
  delivery's soil defect and are kept as a record only; they do not apply now.
- `outputs/figures`, `outputs/tables`: generated artefacts.
- `data_notes.md`: running log of data quirks and provenance.

## Data health

The soil-ancillary defect that made every earlier run uninterpretable is fixed.
Porosity is physical and spatially varying (0.416 to 0.599), no unset sentinels,
runoff and soil moisture respond, ET is positive, and the three land covers now
differ, so this delivery is interpretable. `data_notes.md` keeps the original
diagnosis, plus a one-command check for vetting a future delivery.

## What it shows

Catchment scale, degraded baseline:

- The storyline event sits outside the whole 1980-2014 record. 168.9 mm/day catchment
  rainfall, 115.3 mm/day runoff, against historical annual-maximum medians of 52.6 and
  20.7. Zero of 35 years reach either.
- Restoration cuts the flood response by about 5%. Peak 1-day runoff drops 115.3 to
  108.9 mm/day (fully restored) and 109.9 (multi-use), with per-cell reductions up to
  20.6 mm/day inland. The `data/dump_sensitivity/` runs attribute ~93% of that to land
  cover acting during the event, not a head start from spin-up.
- Over the 35-year record the same covers lower typical annual flood peaks by ~9%, a
  bigger relative effect than on the extreme event, so the benefit may attenuate at the
  extreme end. Caveats on all three in `data_notes.md`.
