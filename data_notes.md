# Data notes: UNSEEN NBS Morondava pilot

Lab notebook. Gotchas, tooling quirks, provenance. Kept separate from
`notebooks/01_morondava_pilot.ipynb`, which tells the science story. This file
records why the data behaves as it does and what bit us, so the next person does not
relearn it the hard way.

The pipeline is built (`src/`, the notebook, `config.yaml`). Several gotchas below
are encoded in code and locked by `tests/test_pipeline.py` so they cannot silently
regress: notably the end-of-period time fix in `io.py` and the flux-vs-state unit
rule driven by the `kind` field in `config.yaml`. Append freely. The Results section
at the end is the running read of what the pilot shows.

Last verified 2026-08-03 against files on disk, after the analysis unit moved from
the ADM2 district to the hydrological catchment and the runoff mechanism was
re-derived (see "Mechanism"). Every result number recomputed that day, not carried
forward. `uv run pytest tests/` green (55 passed). Where a figure changed the old one
is gone, except where a district-era number is kept and labelled as such, in the
soil-defect diagnosis and in "Mechanism". If you re-verify, update this line.

---

## Data health: read first

The soil-ancillary defect is fixed. A corrected delivery (2026-07-30) replaced every
model output. The hydrology is real and the results are interpretable, for the first
time in this project.

The superseded files were archived under `data/old/` and that directory has since
been deleted (2026-07-30, ~73 GB). Nothing in the analysis depends on it. References
to `data/old/` below are historical, describing what was there. The one live
consequence: the raw forcing `Rainf.nc` went with it, so the t0 cross-check against
the driving file is skipped (`driving_available: false` in `config.yaml`). t0 is
still confirmed from the model's own `precip`.

Verified against the new files:

| check | superseded | corrected |
|---|---|---|
| `sm_sat` (porosity) | 91.4% unset (`-1e+10`), 7.7% zero | no sentinels; 0.416-0.599, spatially varying |
| district runoff | identically 0 | mean 3.63, peak 115.3 mm/day |
| district soil moisture | 0 | 158-1798 mm (~721 mean) |
| district ET (from `latent_heat`) | -129 mm/day | +3.74 mm/day |
| baseflow (`sub_surf_roff`, `qbase`) | 0 everywhere | 0.46 mm/day |
| scenario minus degraded (runoff) | exactly 0 | -5.6% / -4.7% peak 1-day |
| historical run | monthly, degraded only, same defect | daily, all 3 land covers, 1980-2014 |
| domain | 128 x 168 full domain (153 GB daily) | 12 x 16 pre-cropped (1.4 GB daily) |

Two structural changes, both simplifications:

- Files arrive already cropped to a 12 x 16 box, so
  `scripts/subset_to_hub.py` is out of the workflow. Kept for a future full-domain
  delivery. The box contains the whole catchment, so nothing is lost by it.
- Historical is daily for all three land covers. Every storyline metric now has a
  like-for-like historical counterpart, and each cover has its own 35-year
  distribution. The monthly file is superseded (in `data/old/`). Nothing lost: every
  monthly statistic is computable from the daily series.

The next section is the record of the original defect. It is what went to the data
provider, and it explains why anything produced before 2026-07-30 should be
discarded, not reinterpreted.

---

## Soil ancillary: root cause (July 2026), resolved 2026-07-30

> Historical record. The defect is gone from the delivered data. Kept because it is
> the diagnosis sent to the provider, because it explains the earlier results, and
> because the `-1e+10` sentinel trap is a general JULES/UM hazard any future
> delivery could reintroduce. `src/io.py` still masks the sentinel as a guard.

Two points were worth making more sharply than "the results look wrong", being the
strongest evidence a provider could act on:

- ET was not merely negative, it was outside the physical range. Over the district
  `latent_heat` reached -3,658 W m-2 (mean -54), giving -129 mm/day in the degraded
  run and -230 mm/day in the historical daily run. Real condensation onto a surface
  is a few tens of W m-2 at most. Not a sign convention to flip; a broken surface
  energy balance. (Corrected data: +3.74 mm/day over the district, +3.27 over the
  catchment.)
- The land covers were bit-identical in every water-balance variable. Over Morondava
  `runoff`, `surf_roff`, `sub_surf_roff` and `smc_tot` differed by exactly 0. ET was
  the only analysis variable responding to land cover at all. (They now differ; see
  Results.)

### The original diagnosis

Soil hydraulic properties missing or degenerate across almost the whole domain. That
one fact explains every hydrological oddity in this file.

From `seas5.1_adj_current.Daily.nc`, identical in the other two scenarios, the two
`sensitivity_current/` runs, and the historical monthly file:

| `sm_sat` (porosity) | land cells | share |
|---|---|---|
| `-1e+10`, ancillary unset | 10,422 | 91.4% |
| `0`, zero porosity | 883 | 7.7% |
| `> 0`, usable soil | 99 | 0.9% |

`sm_crit`, `sm_wilt`, `satcon` and `sathh` follow the same mask. Over Morondava 100%
of cells are unset, as is all land north of 21.6S. The three scenarios give
byte-for-byte identical counts, so this is one bad input shared by all of them, not
three separate accidents.

Be precise about the third row, it is easy to overstate. An earlier draft of these
notes said "where the ancillary is set, porosity is zero". That is wrong, and the
distinction matters when writing to the provider. Three classes,
not two: 91.4% unset, 7.7% set to a degenerate zero, and 99 cells (0.9%) carrying a
physical porosity. Two details about those 99:

- All hold `sm_sat` = 0.4075 exactly. One uniform value, not a spatially varying
  soil map. Looks like a default constant surviving where the real ancillary was
  never applied, which is a different failure from "the file is missing".
- They produce no runoff, and that is the one correct result in this whole file. A
  real soil in a dry region absorbs the rain it gets. Do not report those cells as a
  symptom. They are the control.

The sentinel is not the declared fill value. Files declare
`_FillValue = missing_value = -1e+20`, which xarray masks automatically. Unset
ancillary points are written as `-1e+10`, which is not declared, so it survives as
apparently-valid data through any CF-compliant reader. `src/io.py` masks anything
below `constants.missing_data_sentinel` on load. Replicate this if you write your
own loader: averaging a `-1e+10` into a result gives a catastrophically wrong number
with no warning.

The ancillary mask explains the runoff pattern exactly:

- 3,189 runoff-finite cells where the ancillary is unset: 0 produce any runoff.
- 883 cells with zero porosity: all 883 produce runoff.

One-to-one, which is what makes this a diagnosis and not a correlation. Where
porosity is zero the soil holds nothing, so all rain leaves instantly as
infiltration-excess surface runoff: `runoff == surf_roff` exactly, while
`sub_surf_roff`, `qbase`, `fsat`, `smcl` and `fsmc_gb` are zero even in those cells.

Over Morondava the three scenarios are bit-identical in `runoff`, `surf_roff`,
`sub_surf_roff` and `smc_tot` (`max|diff| = 0`) despite land cover genuinely
differing (`frac` differs by up to 0.46, nearly half a gridbox switching surface
type). Only `latent_heat` responds, and its mean is negative (condensation), because
with no soil water there is nothing to evaporate.

Scenario minus degraded over the district (mm/day, all 211 days, 19 cells):

| variable | restored | restored_multi_use |
|---|---|---|
| `runoff`, `surf_roff`, `sub_surf_roff`, `smc_tot` | 0 | 0 |
| `precip` (same forcing, as expected) | 0 | 0 |
| `et` (from `latent_heat`) | 46.7 | 43.7 |

The last row is the useful one. The model does see the new land cover and changes
its surface fluxes a lot. The signal cannot reach the water balance because there is
no soil for it to act through. That rules out "wrong land-cover files" and puts the
fault on the soil ancillary.

What was asked for: the soil ancillary appeared not to have been ingested over most
of the domain (91.4% of land cells unset). Where it was applied, 883 cells got a
porosity of zero, which is not a physical soil, and only 99 got a plausible value,
the same number everywhere, suggesting a fallback constant rather than a real soil
map. All three outcomes pointed at the same ancillary step.

Outcome: the rerun fixed it. Over the delivered domain `sm_sat` is finite everywhere
on land, varying between 0.416 and 0.599, no sentinels, no zeros. `sm_crit`
(0.195-0.293), `satcon`, `sathh` and `b` follow the same healthy pattern. `sm_wilt`
is a uniform 0.041 domain-wide, worth a passing question to the provider but
plausible for sandy soils and not blocking anything.

### Re-checking a delivery in one command

Worth keeping. This is the check that separates a good delivery from a bad one, and
it takes seconds:

```bash
uv run python -c "
import xarray as xr, numpy as np
a = xr.open_dataset('data/seas5.1_adj_current_withoutTriff_withAdjCurrDump.Daily.nc')['sm_sat'].values
print('sentinels:', ((a <= -1e9) & np.isfinite(a)).sum(), '  zeros:', (a == 0).sum())
print('range:', np.nanmin(a), np.nanmax(a))"
```

A healthy delivery prints `sentinels: 0   zeros: 0` and a range around 0.4 to 0.6.

---

## Tooling and file formats

- At the start of the project only a partial conda (`mambaforge`) stack existed and
  there was no `uv` environment. We build a fresh one (see README).
- Two NetCDF flavours are mixed in `data/`:
  - `*.Daily.nc` LSM outputs are NetCDF-3 classic, readable by the xarray `scipy`
    engine with no extra backend.
  - `Rainf.nc` (was in `data/old/seas_driving/`) and `data/PFT_fracs/*.nc` are
    NetCDF-4 / HDF5. The `scipy` engine cannot read these; they need `h5netcdf` or
    `netCDF4`.
  - GDAL via `rasterio`, opening `NETCDF:"…/Rainf.nc":Rainf`, reads the HDF5
    `Rainf.nc` directly. Used to verify t0 before the env existed.
- File sizes dropped ~100x with the pre-cropped delivery: storyline runs 22 MB each
  (was 2.52 GB), historical daily 1.36 GB each (was 153 GB). Still contiguous, no
  internal chunking, so set dask `chunks=` explicitly. What matters for sizing now is
  the record count, not the grid. See `_HISTORICAL_CHUNKS` in `io.py`.

## Time: the biggest gotcha

- JULES stamps output at the END of the averaging day. The record labelled
  `2011-02-17T00:00` has `time_bounds = [2011-02-16, 2011-02-17]`, so it is the daily
  mean for calendar day 2011-02-16. A naive `.sel(time="2011-02-16")` picks the wrong
  day (returns calendar 2011-02-15).
- The file families use different time bases:
  - Storyline runs: `seconds since 2010-10-02`, calendar `standard`, 211 daily steps.
  - Historical runs: `seconds since 1980-01-01`, calendar `standard`, 12,784 daily
    steps (1980-01-01 to 2014-12-31).
  - `Rainf.nc`: `days since 1951-01-01`, calendar `gregorian`, 241 daily steps,
    stamped on the calendar day.
- The corrected delivery kept the end-of-period convention, so the fix is still
  load-bearing. Re-verified, not assumed: `time[0]` = 2010-10-03 with
  `time_bounds[0]` = [2010-10-02, 2010-10-03].
- So: normalise both to the calendar day on load, and align rainfall to runoff by
  date, never by index. The two series differ in length and stamping.

## t0 anchor (rainfall peak)

- Confirmed: 2011-02-16 is the Morondava rainfall peak in both `Rainf.nc` (raw
  driving) and the ingested `precip`. They agree to the digit once the stamp
  convention is honoured. t0 is the rainfall peak, never a runoff peak.
- Magnitude does not reproduce. On the delivered 0.25 degree grid the peak is
  197.4 mm/day (peak cell) or 168.9 (catchment mean), not the 218 mm/day in the
  project doc. Likely native-resolution or pre-regridding preprocessing. Config
  keeps 218 as the documented nominal; the pipeline computes and reports on-grid.
  - The corrected delivery reproduces 197.4 and 168.9 exactly, so the gap is a
    property of the rainfall forcing, unrelated to the soil defect. The rerun was
    never going to fix it. Still needs reconciling before anyone quotes a headline
    rainfall number.
- The global precip argmax is a DIFFERENT event: 2011-04-06, ~277 mm/day, offshore
  north of Morondava. Find t0 within the catchment, never with a global `argmax`. (Within
  Morondava the Feb event is the run maximum, which is why the region-restricted peak
  lands correctly on 2011-02-16.)

## Grid and geometry

- `latitude` and `longitude` are 2-D `(y, x)` coordinates, not 1-D dimension
  coordinates. Clip with a polygon mask over the 2-D lat/lon, not `.sel()`.
- The corrected delivery is pre-cropped to 12 x 16: lon 42.125-45.875, lat -21.875 to
  -19.125 (cell centres), same 0.25 degree grid. About 45% is ocean (NaN over sea).
  Morondava is coastal, so catchment aggregation must be nan-aware and land-only.
- Boundary CRS = model grid CRS = EPSG:4326, so no reprojection before clipping.

### Boundary: the catchment, since 2026-08-03

The analysis unit is the union of the nine HydroBASINS sub-basins. It replaced the
ADM2 district, which was administrative: a catchment total over it was not a
catchment total hydrologically.

| shapefile | features | area | cells (centre) | cells (intersect) |
|---|---|---|---|---|
| `data/Morondava_subcatchments` (in use, dissolved) | 9 sub-basins (165-6,605 km2) | 21,658 km2 | 29 | 51 |
| `data/Morondava_2` (map reference) | 1 ADM2 district | 5,691 km2 | 8 | 19 |
| `data/Morondava_Basin` (unused) | 1 HydroBASINS polygon | same area | 29 | 52 |

All land in every case. All three are EPSG:4326 and fully inside the cropped domain.

Cell selection is by CENTRE, not footprint intersection. At this catchment size the
choice matters: 29 centre-selected cells span ~20,300 km2, within 6% of the true
21,658, while 51 footprint-intersected cells span ~35,700 km2, a 65% overshoot.
Intersection was the right rule for the 5,691 km2 district, where the edge effect
was minor. It is `boundaries.clip_method` in the config, so testing the sensitivity
is a one-word edit. Neither rule weights a cell by the fraction of its area inside
the catchment, still a possible future refinement.

Dissolving needs a repair. Adjacent HydroBASINS polygons do not share edges
vertex-for-vertex, so `union_all` leaves 63 hairline interior rings, the largest
2.6e-5 deg2 (0.04% of a grid cell), together 0.007% of the catchment.
`io._fill_sliver_holes` closes anything under 0.005 deg2 and keeps anything larger,
which a genuine endorheic hole would be. None here is real: `ENDO` is 0 for all
nine. Verified the repair does not move the cell count (29 either way) and that
every sub-basin has exactly zero area outside the union.

Note when checking that yourself: `union.covers(part)` returns False on shared
boundaries because of floating-point vertex mismatch, even for a perfect union.
`part.difference(union).area == 0` is the test that means something.

Sub-basins are drawn on maps but never summarised separately: several are smaller
than one 0.25 degree cell, so a per-sub-basin number would rest on 1-3 cells.

`data/Morondava_Basin` covers the same ground as the dissolved sub-basins and is
left unused; one file for both the outline and the parts is simpler.

## Units

- Fluxes (`runoff`, `sub_surf_roff`, `surf_roff`, `fqw_gb`, `precip`) are
  `kg m-2 s-1`. Multiply by 86400 for mm/day, because `kg m-2` is 1 mm of water.
- States (`smc_tot`, `smcl`, `smc_avail_top`) are `kg m-2`, already mm. Do NOT
  multiply by 86400. Hence the per-variable flux/state policy in `io.py` rather than
  a blanket conversion.
- ET is derived, not read. JULES has no ET output. Per the provider (July 2026):
  `ET = latent_heat / 2454000`, taking surface latent heat flux (`W m-2` =
  `J s-1 m-2`) over the latent heat of vaporisation (`J kg-1`), leaving
  `kg m-2 s-1`, then x86400 for mm/day. Replaces the earlier `fqw_gb`.
  - Genuinely different fields, not a rename. `config.yaml` keeps `fqw_gb` as
    `et_fqw` so the definitions stay comparable; the notebook writes
    `outputs/tables/et_definition_check.csv`.
  - On corrected data the two agree closely over the district (catchment means 3.74 vs
    3.67 mm/day) and both are positive. That agreement is itself independent evidence
    the surface energy balance is healthy. On the superseded delivery both sat around
    -129 mm/day.
  - 2454000 J kg-1 is the provider's value; JULES internally uses ~2.501e6 at 0 C. Do
    not silently "correct" it.
- `precip` has a tiny negative minimum (~-9e-8 kg m-2 s-1), a regridding artifact.
  Decide whether to clip negatives to 0.
- PyYAML gotcha: its YAML 1.1 float pattern needs a signed exponent, so `-1.0e9`
  loads as the string `"-1.0e9"` while `-1.0e+9` loads as a float. Bit us on
  `missing_data_sentinel`. Always write the `+`.

## Field by field: before and after

Left column is the superseded delivery, every symptom traceable to the soil
ancillary. Right is the corrected files over the district. Side by side because this is
the fastest way to sanity-check a future delivery.

| field | superseded | corrected |
|---|---|---|
| `smc_tot`, `smcl` | 0 across all 11,404 land cells, every timestep | 158-1798 mm, seasonal cycle present |
| `sub_surf_roff`, `qbase` | 0 everywhere | 0.46 mm/day catchment mean, baseflow works |
| `fsat`, `fwetl`, `smc_avail_top`, `fsmc_gb` | 0 everywhere | `fsmc_gb` 0.05-1.0, moisture stress varies |
| `runoff` | 0 over Morondava; elsewhere == `surf_roff` exactly | peak 115.3 mm/day catchment, responds to land cover |
| `esoil_gb`, `et_stom_gb` | 0 over the district | non-zero, soil evaporation and transpiration present |
| ET (both definitions) | negative (net downward moisture flux) | +3.74 / +3.67 mm/day |
| `precip` | intact, the only variable with real signal | intact, reproduces the same peak exactly |
| finite-runoff district cells | 2 of 19 (though 14 are land by `frac`) | 19 of 19 |

That last row was the quickest smoke test of the old defect and is the quickest
confirmation of the fix. Every district cell now carries finite runoff.

One field to watch: `et_stom_gb` (transpiration) has a small negative minimum
(-0.104 kg m-2 s-1 domain-wide). It does not affect any analysis variable, since ET
comes from `latent_heat`, but worth a question to the provider if anyone starts using
the component fluxes.

## Scenario and land-cover provenance

- Scenario to file mapping is confirmed by name for four scenarios. The one
  inference: `restored_multi_use` to `seas5.1_approp_combos.Daily.nc`
  ("approp_combos" is probably "appropriate combinations"), corroborated by
  `PFT_fracs/…Approp_Combos` and the geodatabase layer `rst_lc_approp_com`. Verify
  before trusting.
- `data/old/sensitivity_current/` holds two runs on the current land cover, not NBS
  scenarios. Both come from the superseded delivery and carry the unset soil
  ancillary, so they are `available: false` in `config.yaml`: listed as a record of
  what was run, skipped by the loader. Do not re-enable without corrected reruns.
  What they were:
  - `seas5.1_current_raw.Daily.nc`, raw/unadjusted current LC. Over Morondava its
    land cover is identical to the degraded baseline (`adj_current`); it differs only
    elsewhere in the domain.
  - `seas5.1_tes_frac.Daily.nc`, "TES" PFT fractions. Over Morondava it differs a
    lot: less open water (0.19 to 0.006) and evergreen tropical forest (0.27 to
    0.17), more broadleaf-deciduous (0.13 to 0.22), bare soil and shrubs. "TES" comes
    from the `TES_JULES` / `TES_NbS` workflow named in the geodatabase provenance;
    its exact meaning is not defined in the files. ("tes_frac" is TES fractions, not
    "tessellation".)
- Orphan land covers in `PFT_fracs/` with no scenario slot: `Agroforest`,
  `Current_Raw`.

## Dump-sensitivity runs (`data/dump_sensitivity/`, delivered 2026-07-30)

Two extra storyline runs that make the scenario comparison attributable rather than
just descriptive. The filenames carry two independent axes, land cover and the dump
the run started from:

| file | land cover | dump |
|---|---|---|
| `data/…adj_current…withAdjCurrDump` | adj_current | AdjCurr |
| `data/…restored…withResDump` | restored | Res |
| `data/…approp_combos…withAppComDump` | approp_combos | AppCom |
| `dump_sensitivity/…restored…withAdjCurrDump` | restored | AdjCurr |
| `dump_sensitivity/…approp_combos…withAdjCurrDump` | approp_combos | AdjCurr |

The main delivery is the diagonal, each cover with its own spun-up state.
`dump_sensitivity/` fills the off-diagonal of the AdjCurr column. Two files, not
three, because `adj_current` + `AdjCurrDump` is already the main degraded run.

What a dump actually contains, verified rather than assumed. Comparing a scenario
against its dump-sensitivity twin at the first record:

| field | max abs difference | carried by the dump? |
|---|---|---|
| `smcl` / `smc_tot` | 141 / 168 mm | yes |
| `sthu` (unfrozen soil-moisture fraction) | 0.161 | yes |
| `tstar_gb`, `t1p5m_gb` (surface/screen temperature) | 0.45 / 0.14 K | yes |
| `frac`, `lai_gb`, `canht` (vegetation) | 0 | no, from the ancillary |
| `sm_sat` (soil properties) | 0 | no, from the ancillary |
| `cs_gb` (soil carbon), `snow_mass_gb` | 0 | no |

So the dump is the prognostic hydrological and thermal state, nothing else. That is
what makes the decomposition clean: swapping the dump changes the initial state and
only the initial state.

Why they matter. A scenario differs from the baseline for two reasons at once: its
vegetation acting during the event, and the different soil state that vegetation
produced during spin-up. Only the first is "restoration reduces flooding". Holding
the dump fixed separates them exactly (`metrics.decompose_land_cover_effect`):

| metric, fully restored vs degraded | total | land cover | initial state |
|---|---|---|---|
| max 1-day runoff | -5.55% | -5.19% | -0.37% |
| max 3-day runoff | -5.74% | -5.23% | -0.51% |
| event-total runoff | -3.86% | -2.99% | -0.87% |
| antecedent soil moisture | +0.27% | +1.09% | -0.81% |

Three things to take from it:

1. The headline runoff result is robust. About 91% of the peak-runoff reduction is
   the land cover acting during the run, not an initialisation artefact. That was a
   legitimate worry and it is now answered.
2. The dump matters more for accumulated quantities than for peaks: 22% of the
   event-total effect against 7% of the peak-day effect. Expected. The peak day is
   set by that day's infiltration capacity; a 31-day total integrates the antecedent
   state.
3. For antecedent soil moisture the two contributions have OPPOSITE signs. Restored
   vegetation transpires more during spin-up, so the restored run enters the
   storyline about 17 mm drier. That cancels most of the +1.09% the land cover
   contributes, leaving a net +0.27%. The headline table understates the land-cover
   effect on antecedent moisture roughly fourfold. Quote the `land_cover` column when
   discussing mechanism.

Initial-condition memory, restored cover, own dump minus common dump (catchment
soil moisture): -17.0 mm at run start, -7.3 mm at 30 days before t0, -4.0 mm at 60
days after. Roughly 60% of the initial offset is forgotten over the 4.5-month run,
but it never fully vanishes, which is why the dump term is small yet non-zero rather
than exactly zero.

Two legitimate framings, not a right one and a wrong one:

- Own dump (the main scenarios, what section 7 reports): what if this landscape had
  been restored for decades before the cyclone? Long-run equilibrium.
- Common dump (`dump_sensitivity/`): what if we restored today, on the soil we
  actually have? Recent intervention, soil not yet adjusted.

Do not conflate these with `data/old/sensitivity_current/`, which varied the
land-cover fractions (`current_raw`, `tes_frac`) rather than the initial state. Note
also that the original null-hydrology problem was first blamed on the dump files
before being traced to the soil ancillary. These runs incidentally settle how much
the dumps were ever going to matter: about 0.4 percentage points.

## Land cover: the source rasters, and two traps

Categorical land cover lives in `data/landcover_arcgis.gdb`, one raster per scenario
(`rst_lc_Adjusted_c`, `rst_lc_Restored`, `rst_lc_approp_com`, `rst_lc_Afforest_e`,
`rst_lc_Afforest_i`), each 14390 x 11100 at ~300 m, EPSG:4326, covering 11-51E /
35-4S. Class colours in `data/colours_lc_classes.xlsx` (UNLCCS palette, 27 classes).

Reading it needs an external GDAL. The geodatabase holds rasters, and raster support
in GDAL's `OpenFileGDB` driver arrived in GDAL 3.7. The GDAL bundled with this
project's `rasterio` wheel does not include it; `OpenFileGDB` shows up in the vector
driver list only. `pyogrio` fails the same way, and `uv add gdal` cannot build
without system GDAL headers. Any conda-forge `gdal >= 3.7` reads it fine. Hence
`scripts/export_land_cover.py`, which extracts once to GeoTIFFs in `data/derived/`
and locates a suitable GDAL itself.

Trap 1: every scenario raster has its OWN class codes. Classes are numbered
alphabetically within each raster, so the tables are different lengths and the same
code means different things:

| raster | classes | code 2 means |
|---|---|---|
| `rst_lc_Adjusted_c` | 23 | Bush encroached savanna and woodlands |
| `rst_lc_Restored` | 13 | Grassland |
| `rst_lc_approp_com` | 16 | Bare areas |

One shared lookup would mislabel every map and look entirely plausible. The export
script reads each raster's own attribute table and remaps all scenarios onto one
shared scheme (row order of the colour spreadsheet), so a single colour table is
correct for all of them.

Trap 2: resample categorical data with MODE, never bilinear. Averaging code 4
("Cropland, rainfed") with code 6 ("Deforested evergreen forests") gives code 5
("Deforested deciduous forests"), a class that is not there. The script uses
`-r mode` whenever it resamples at all.

### Export resolution, changed 2026-08-03

`TARGET_RESOLUTION` in the export script is now `None`, keeping the source's native
~300 m, where it used to downsample to 0.01 degree (~1 km).

The old value was right for what figure 09 used to be: a Madagascar-wide orientation
map a few hundred pixels wide, on which native resolution was detail no one could
see. Figure 09 now zooms to the modelled domain, roughly 4 x 3 degrees. At 1 km that
is 400 x 300 pixels and reads as blocks; at native it is ~1440 x 1080 and reads as a
landscape.

Not resampling at all is also the safer option, since it cannot invent a class that
is not in the source. `-r mode` is still applied if a target resolution is set.

`EXTENT` stays at Madagascar (41-51.5E, -26.5 to -11S), deliberately wider than the
modelled domain, so the exports remain usable if the domain moves. Figure 09 crops at
plot time via `io.model_domain_extent`, which derives the view from the delivered
grid so it cannot drift.

Anything in `data/derived/` from before 2026-08-03 is the 1 km vintage. The figure
renders from it, just softer. Re-run the script to sharpen it.

### Figure 09 carries no model output, since 2026-08-03

It was land cover with each scenario's change in peak 1-day runoff drawn over it.
Now it is one panel per scenario showing that scenario's own land cover, and nothing
else, with the catchment, sub-basins, district and coastline over the top.

Two reasons. The panels showed one land cover (the baseline's) for every scenario, so
the thing the scenarios actually differ in was the one thing not on the page. And a
0.25 degree runoff field over a ~1 km land-cover map invites a cell-by-cell reading
that neither resolution supports. The modelled response is in `03_change_*.png`,
where it has the map to itself.

Minor: the geodatabase and the spreadsheet disagree on capitalisation for at least
one class (`sparse vegetation …` vs `Sparse vegetation …`), so the name join is
case-insensitive. All 23 classes of the current-cover raster match a colour. The four
unused palette entries (afforestation exotics/indigenous, agroforestry mixed, urban
mixed restoration) appear in the other scenario rasters.

### `data/PFT_fracs/` is the superseded vintage: do not use it for the current runs

The PFT fraction files (`pft_fractions_*.nc` and `rst_pft_fractions_*.tif`, both
dated 9 July) are bit-identical to the land cover of the superseded delivery
(`max|diff| = 0.0` against `data/old/`), and differ from the corrected runs by up to
1.0. The dominant surface type agrees on only 36% of delivered-domain land cells. The
corrected delivery arrives pre-cropped to 12 x 16, so its regional land cover was
never delivered at all.

Consequences:
- The regional figure uses the geodatabase rasters, not `PFT_fracs/`.
- Anything scenario-specific and quantitative must come from the model's own `frac`
  variable, the land cover the model actually ran with.
- The GeoTIFFs do carry explicit band descriptions, which is how the surface-type
  order was confirmed. That order now lives in `config.yaml` under `surface_types`
  rather than being retyped in the notebook.

## Historical baseline

- Delivered 2026-07-30, daily, for all three land covers:
  `e2o_Ddata_{adj_current,restored,apprcombos}_withoutTriff_1980-2014.Daily.nc`,
  1.36 GB each, ready to use. No extraction, no cropping. Forced by E2O
  (eartH2Observe), the "observation data" the project brief refers to, not a SEAS5.1
  forecast. Same pre-cropped 12x16 grid and same 55-variable set as the storyline
  runs.
- Period confirmed: 12,784 daily records, 1980-01-01 to 2014-12-31, exactly 35 years.
  Project documents variously said 1989-2014, 1980-2014 and 1989-2024. The files are
  authoritative and say 1980-2014. `config.yaml` records this.
- This is what makes the whole comparison work. Two consequences:
  1. Every storyline metric has a like-for-like historical counterpart, so peak
     against peak is a fair test rather than apples to oranges.
  2. Each land cover has its own 35-year distribution, so we can ask whether
     restoration shifts the climatology, not only the response to one event. It does;
     see Results. Closes what used to be open caveat 4.
- Compare like with like. `metrics.annual_maximum` on a daily series is the
  historical analogue of `max_1day`, and `annual_maximum_rolling` of
  `max_rolling_3day`. Deliberately the same operation, so a storyline value and a
  historical distribution are commensurable. Do not hand-roll either in a notebook.
  That is how the two sides silently drift apart.
- The resolution guard is dormant, not removed. Max 1-day and rolling 3-day runoff
  and peak lag are defined on individual days and cannot be recovered from monthly
  means, since a monthly mean averages a flood peak across ~29 other days.
  `metrics.require_daily` refuses rather than returning a plausible wrong number. It
  has nothing to refuse today, but a future delivery could be coarse again, so it
  stays, and stays tested against synthetic monthly data.
- The monthly file is superseded, archived in `data/old/`. Nothing lost:
  `annual_maximum` and `seasonal_mean` work at any resolution, so every monthly
  statistic is computable from the daily series. The notebook resamples daily to
  monthly only to keep the 35-year context plot legible, and says so in a comment.
- Time stamps are end-of-period like the storyline files: `time[0]` = 1980-01-02 with
  `time_bounds[0]` = [1980-01-01, 1980-01-02]. `io.py` normalises via `time_bounds`. A
  fixed "minus one day" shift happens to be right for a daily file but would be
  silently wrong for a monthly one, so the loader requires `time_bounds` and raises
  rather than guessing.
- `scripts/subset_to_hub.py` is out of the workflow now that the delivery arrives
  pre-cropped. Kept unchanged for a future full-domain delivery.

## Source doc vs our conventions

- The doc says "dump files" (not "restart") and "if the data looks strange", softer
  than our own framing of "physically implausible / do not interpret".
- The doc labels both afforestation scenarios "misguided afforestation". Indigenous
  is not framed as benign.
- The doc writes the short name `restored_multi-use` with a hyphen; our config id
  uses `restored_multi_use` with an underscore, a valid Python identifier.

---

## Results and reflection (corrected delivery, 2026-07-30)

Written after rerunning the full pipeline on the corrected SEAS5.1 storyline runs and
the new daily historical runs. Unlike every previous version of this section, these
numbers are real and can be interpreted. See "Data health" at the top for what
changed.

### What the pipeline produced

The machinery ran end to end on the new delivery with no structural change. The edits
were to `config.yaml` (filenames, paths, the historical block) plus three small
consistency fixes in `io.py`. `metrics.py`, `events.py` and `plotting.py` needed
nothing, which is the strongest evidence that building the pipeline against bad data
was the right call.

Three scenarios load, clip to the 29 catchment cells, align on t0, and yield event
metrics (both windows, grid-cell and catchment scales), scenario-vs-baseline
comparisons, event time series, spatial change maps, PFT maps, and a 1980-2014
historical section with one distribution per land cover. `uv run pytest tests/` is
green (55 passed) and both run paths, headless `.py` and executed `.ipynb`, produce
byte-identical tables.

Every number below is over the CATCHMENT, from the 2026-08-03 re-run. The earlier
figures in this file's diagnosis sections are over the ADM2 district and are kept as
the record of that diagnosis, not as results.

### The storyline event is far outside the observed record

Both sides are the same statistic: maximum single-day catchment-mean value,
`max_1day` on the storyline against `annual_maximum` on 35 years of daily data. A
fair comparison, not a rhetorical one.

| max 1-day catchment value, degraded cover | rainfall (mm/day) | runoff (mm/day) |
|---|---|---|
| historical annual maximum, min across years | 27.6 | 5.0 |
| historical annual maximum, median across years | 45.8 | 12.3 |
| historical annual maximum, max across years | 74.8 | 31.8 |
| storyline event (2011-02-16) | 123.3 | 68.6 |
| years (of 35) reaching the storyline value | 0 | 0 |

The event is 1.6x the wettest single day and 2.2x the largest single-day runoff in
the whole observation-forced record, and roughly 2.7x / 5.6x the respective median
annual maxima. Zero of 35 years come close on either. That answers the question the
storyline framing exists to ask.

The ratios barely moved when the boundary changed, though every absolute value did.
Both sides of the comparison are catchment means, so both rescaled together. That is
the comparison behaving as it should.

### Restoration reduces the flood response, by about 12%

The central NBS question. Under the broken ancillary every one of these differences
was exactly 0.

Catchment scale, narrow window `[-10, +20]` days, scenario minus degraded:

| metric | degraded | restored | multi-use |
|---|---|---|---|
| max 1-day runoff (mm/day) | 68.58 | 60.03 (-12.5%) | 60.86 (-11.2%) |
| max 3-day runoff (mm/day) | 46.56 | 39.26 (-15.7%) | 39.76 (-14.6%) |
| event-total runoff (mm) | 236.63 | 207.09 (-12.5%) | 208.67 (-11.8%) |
| antecedent soil moisture (mm) | 636.8 | 629.8 (-1.1%) | 629.8 (-1.1%) |
| mean catchment ET (mm/day) | 3.275 | 3.278 | 3.279 |

Restored cover sheds less rainfall as surface runoff. Fully restored beats multi-use
on every runoff metric by a small but consistent margin, the ordering the project
would expect.

Antecedent soil moisture is the one row that does NOT read as it appears, and the one
place the district-era reading was wrong in sign. It now comes out lower under
restoration (-1.1%), not higher. Do not read that as the mechanism failing, and do not
read the old positive value as the mechanism working. See "Mechanism" below, which
tests the whole causal chain rather than this one number.

Spatially the effect is far from uniform. Per-cell change in peak 1-day runoff ranges
-42.9 to -0.1 mm/day (restored) and -41.9 to -0.0 (multi-use) within the catchment,
concentrated in the eastern inland cells. Every catchment cell moves the right way;
the small positive values in the earlier district-era figures were outside cells. So a
catchment mean of -12% understates what happens where the land cover actually changes.
Look at the change maps (`03_change_*.png`), not the bar chart.

### Restoration also shifts the climatology, not just this event

Only possible because the historical run was delivered for all three land covers.
Median annual maximum 1-day catchment runoff, 1980-2014:

| land cover | median (mm/day) | max (mm/day) |
|---|---|---|
| Current (degraded) | 12.28 | 31.82 |
| Fully restored | 9.65 (-21.4%) | 25.15 |
| Restored, multi-use | 9.85 (-19.8%) | 25.60 |

So the restored covers lower typical annual flood peaks by about 20% across 35 years,
against about 12% on the extreme storyline event. Worth stating plainly because it
cuts against an easy assumption: the benefit of restoration attenuates at the extreme
end. Under a large enough event the soil saturates regardless of cover and the
land-cover difference matters less. A hypothesis this data supports, not something it
proves, but exactly the kind of finding the UNSEEN framing exists to surface. Test it
across the other four storylines.

The gap between the two widened on the catchment (was 9% vs 5% over the district),
so the attenuation reading survived the boundary change and got stronger.

### Things to be careful about

- The runoff peak lag is 0 days for every scenario. Runoff peaks on the same calendar
  day as the rainfall. Physically plausible for a flashy tropical catchment at daily
  resolution, but it also means the daily time step is at the edge of resolving the
  lag at all. Do not read "0" as instantaneous response; read it as sub-daily, and
  this data cannot say more. Sub-daily output would be needed.
- Narrow and wide windows give identical peak values, since the peak sits well inside
  `[-10, +20]`, so only the event totals differ. Correct behaviour, not a bug, but it
  means the two windows are not independent evidence.
- About 12% is a real but single-storyline effect. Consistent and correctly signed,
  but weigh it against the unweighted-clip caveat below and confirm on a second
  storyline before quoting it anywhere.
- The reduction more than doubled when the analysis moved from the district to the
  catchment (~5% to ~12.5%). Same model output, different averaging area: the
  district sits over the lower catchment, and the land-cover change is concentrated
  in the eastern inland cells the district excluded. A reminder that "the catchment
  average" is a choice, and that the choice is worth stating whenever the number is.

### Open caveats

1. Rainfall magnitude gap: 218 nominal against 197.4 on-grid peak cell / 123.3
   catchment mean. Unresolved and unrelated to the soil defect, since the corrected
   delivery reproduces the on-grid figures exactly. The peak CELL is unchanged by the
   boundary switch (same cell); only the catchment mean moved, from 168.9, the larger
   and drier catchment averaging the storm down. Most likely the native SEAS5.1
   (~0.4 degree) grid before conservative regridding, or a pre-regridding
   bias-adjustment step. Reconcile before quoting a headline rainfall number.
2. `restored_multi_use` to `approp_combos` mapping is inferred, not stated by the
   provider. Everything in the multi-use column depends on it. Confirm.
3. Clipping is unweighted cell-centre selection (29 cells). Cells are cos-lat
   area-weighted but NOT weighted by fractional overlap with the catchment, so a cell
   straddling the divide counts in full or not at all. At 29 cells over 21,658 km2 the
   errors largely cancel (the selected cells span ~20,300 km2, 6% low) far better than
   footprint intersection would (~35,700 km2, 65% high), but fractional-area weighting
   remains the honest refinement. Revisit if catchment-average magnitudes, rather than
   relative differences, start to matter.
4. PFT-map surface-type order: the `rst_pft_fractions_*.tif` files carry explicit band
   descriptions, so the order is recorded in `config.yaml` (`surface_types`) rather
   than assumed. It has NOT been independently confirmed against the model's `frac`
   `type` dimension, because the only file pairing the two is the superseded vintage.
   Treat the section 9 map labels as probable, not proven.
5. DJF grouping puts December with the preceding Jan/Feb rather than the following.
   Harmless for a 35-year spread; see `metrics.seasonal_mean`.
6. `sm_wilt` is a uniform 0.041 across the domain while the other soil properties vary
   spatially. Plausible for sandy soils, but uniformity is the same signature that
   flagged the original defect. Worth one question.
7. One storyline, three land covers. The full experiment is 5 x 5. Do not generalise
   across event types from a single tropical-cyclone case.

### Superseded: what the withdrawn afforestation runs would add

`aff_exotics` and `aff_indigenous` remain `available: false`. They are the two
scenarios that would test whether badly chosen restoration makes flooding worse, the
null that gives the positive results above their meaning. Until they land, this
analysis can say restoration helps, but not that all planting helps.

---

## Mechanism

Why runoff falls under the restored covers. Investigated 2026-08-03, after the
antecedent-soil-moisture evidence changed sign when the analysis moved from the ADM2
district to the catchment.

The short version: restoration does not increase how much water the soil can hold. It
increases how fast water can enter the soil. Under an extreme storm the degraded
catchment sheds rain it cannot absorb quickly enough, and the restored catchment takes
more of the same storm into storage.

### The original claim, and what was wrong with it

The working explanation was that restoration raises infiltration and soil water
holding capacity, validated by higher antecedent soil water under both restored
covers. Two problems.

First, the validation flipped sign with the boundary change. Same model output, same
code, different averaging area:

| analysis unit | restored | multi-use |
|---|---|---|
| catchment, centre (current) | -6.9 mm (-1.09%) | -7.0 mm (-1.10%) |
| catchment, intersect | -5.2 mm (-0.76%) | -5.2 mm (-0.76%) |
| ADM2 district (superseded) | +2.2 mm (+0.27%) | +2.6 mm (+0.32%) |

The district-era evidence was thin either way: +2.2 mm on a base of 797 mm.

Second, and decisive: soil water holding capacity CANNOT differ between these runs.
All soil hydraulic ancillaries are bit-identical across the three scenarios, `max|diff|`
exactly 0 on every one of `sm_sat`, `sm_crit`, `sm_wilt`, `satcon`, `sathh`, `b`,
`hcap`, `hcon`. The runs share a single soil ancillary. Only `frac` differs, by up to
0.65. So no result here can be attributed to a change in soil properties, whatever the
antecedent numbers had shown.

Verify it on a future delivery before trusting any soil-property explanation:

```python
import numpy as np, xarray as xr
a = xr.open_dataset("data/seas5.1_adj_current_withoutTriff_withAdjCurrDump.Daily.nc")
b = xr.open_dataset("data/seas5.1_restored_withoutTriff_withResDump.Daily.nc")
for v in ["sm_sat", "sm_crit", "sm_wilt", "satcon", "sathh", "b"]:
    print(v, float(np.nanmax(np.abs(a[v].values - b[v].values))))
```

### The cover does hold more water: the headline number conflates two effects

Antecedent soil moisture mixes what the vegetation does with what its spin-up did. The
dump-sensitivity run separates them, by giving restored cover the degraded run's
initial state:

| run | antecedent SM (mm) | surface runoff (mm) | peak 1-day (mm/day) |
|---|---|---|---|
| degraded cover, degraded dump | 636.8 | 212.6 | 68.6 |
| restored cover, degraded dump | 645.1 (+8.3) | 189.3 | 60.8 |
| restored cover, own dump | 629.8 (-6.9) | 184.4 | 60.0 |

Hold the starting soil water fixed and restored cover carries 8.3 mm MORE. Its own run
starts about 15 mm drier because decades of spin-up under trees settled at a drier
equilibrium. Net -6.9. The original claim survives when tested against the common
dump; it was being measured with a comparison that folds in the spin-up.

### What actually reduces the runoff: infiltration-excess

Splitting surface runoff with `sat_excess_roff`. Event totals over the narrow window,
catchment mm:

| | surface runoff | saturation-excess | infiltration-excess |
|---|---|---|---|
| degraded | 212.6 | 77.5 | 135.1 |
| restored | 184.4 (-28.1) | 80.4 (+2.9) | 104.0 (-31.1) |
| multi-use | 186.0 (-26.6) | 80.0 (+2.5) | 106.0 (-29.1) |

The whole reduction is infiltration-excess (Hortonian) runoff. Saturation-excess goes
slightly UP, and the saturated fraction barely moves (`fsat` 0.1928 to 0.1906). That is
what enhanced infiltration predicts: more rain gets in, so less runs off during the
intense hours, and the wetter soil afterwards produces marginally more saturation
excess.

Of the -29.5 mm total runoff change, -28.1 is surface and -1.4 subsurface. ET rises
only +2.2 mm, so interception and evaporation are not the route either.

Where the water goes, catchment-mean soil water through the event:

| | day -10 | day +20 | gain |
|---|---|---|---|
| degraded | 618.0 | 781.3 | +163.3 |
| restored | 610.5 | 789.5 | +179.0 |

Restored starts 7.5 mm drier and ends 8.2 mm wetter, absorbing 15.7 mm more of the
same rainfall. That single line is the mechanism: the antecedent state is worse and the
outcome is better.

### The route is the surface type

Catchment-mean fraction, cos-lat weighted over the 29 cells:

| surface type | degraded | restored | change | multi-use change |
|---|---|---|---|---|
| all tree types | 0.267 | 0.576 | +0.309 | +0.280 |
| bare soil | 0.120 | 0.003 | -0.117 | -0.117 |
| evergreen shrub | 0.125 | 0.034 | -0.091 | -0.084 |
| C3 + C4 grass | 0.261 | 0.134 | -0.128 | -0.103 |

JULES sets the maximum surface infiltration rate as a per-surface-type enhancement
factor times `satcon`, ranking trees above grass and shrub and bare soil lowest.
Near-eliminating bare soil and converting a third of the catchment to trees raises the
effective infiltration rate without touching `satcon`, which is exactly the signature
in the runoff split above.

Flagged honestly: the enhancement factor is a JULES parameter, not a field in these
outputs, so it could not be read back and checked. It is an inference from the model
formulation that fits the evidence. Everything above it is measured.

### How to state it

> Restoration does not increase how much water the soil can hold, since the soil is
> identical in every scenario. It increases how fast water can enter the soil, by
> replacing bare ground and grass with trees. Under an extreme storm the degraded
> catchment sheds rain it cannot absorb fast enough; the restored catchment takes
> about 16 mm more of the same storm into storage and sheds 28 mm less as
> infiltration-excess runoff. It enters the event slightly drier, because decades of
> tree transpiration lower the equilibrium soil water, a separate effect that partly
> offsets the benefit.

Antecedent soil moisture was the wrong test throughout. Enhanced infiltration predicts
wetter soil AFTER rain, not before it. Use the surface / saturation-excess split, and
the soil water gained across the event, and read antecedent moisture only from the
`land_cover` column of `dump_decomposition.csv`.

### Two caveats on this investigation

`et_stom_gb` is unusable in this delivery. Minimum -0.1044 kg m-2 s-1, about
-9,000 mm/day, across 17,421 points, and with many distinct values so it is not a
sentinel that masking would catch. No result depends on it: it is not in the
`variables` block of `config.yaml`, and the ET used everywhere is derived from
`latent_heat`. Do not reach for it as a transpiration diagnostic without checking it
again.

The event water budget does not close exactly, around 50 mm unaccounted in both
scenarios and similar in each, most likely canopy storage or the depth of the column
`smc_tot` covers. None of the numbers above depend on closure, since they are direct
measurements rather than residuals, and the scenario differences are consistent to
about 12 mm. Worth resolving before quoting a full water balance.
