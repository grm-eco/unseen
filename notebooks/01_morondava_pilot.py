# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: UNSEEN NBS (uv)
#     language: python
#     name: unseen-nbs
# ---

# %% [markdown]
# # Morondava pilot: stress-testing NBS with an extreme-rainfall storyline
#
# JULES forced with one SEAS5.1 extreme-event storyline (ensemble member 0, init
# 2010-10-01; rainfall peak t0 = 2011-02-16, a Mozambique Channel tropical cyclone)
# under several land covers, against the 1980-2014 historical record.
#
# Pilot scope: three of five land covers (two afforestation runs withdrawn), one
# storyline. Scaffold code, so growing the experiment is a `config.yaml` edit, not a
# rewrite. Undelivered runs stay listed with `available: false` and are skipped.
#
# > 1. Documented peak rainfall (218 mm/day) does not reproduce on-grid (197.4 peak
# >    cell, 123.3 catchment mean). Probably native-resolution or pre-regridding
# >    preprocessing. Reconcile before quoting a headline number.
# > 2. `restored_multi_use` to `approp_combos` file mapping inferred from the filename,
# >    not stated by the provider.
# >
# > `data_notes.md` keeps the full diagnosis.

# %%
# --- imports + headless-safe plotting ---------------------------------------
# Force a non-interactive matplotlib backend ONLY when run as a plain script
# (`python 01_morondava_pilot.py`), so the paired .py runs headless on a cluster.
# Inside Jupyter the inline backend is kept, so figures still show.

import matplotlib

try:
    get_ipython()          # defined only inside IPython / Jupyter
    INTERACTIVE = True
except NameError:
    matplotlib.use("Agg")
    INTERACTIVE = False

# Section 9 draws two figures per surface type, so well over matplotlib's default
# 20-open-figure warning threshold. The figures are small and we want them all left
# open so Jupyter renders each one, so silence the warning rather than closing them.
matplotlib.rcParams["figure.max_open_warning"] = 0

import numpy as np
import pandas as pd
import xarray as xr

from src.io import (load_config, load_map_boundaries, analysis_boundary_name,
                    open_scenario, open_historical, pilot_storyline,
                    open_driving, clip_to_morondava, available_scenarios,
                    open_dump_sensitivity, available_dump_sensitivity_runs,
                    open_land_cover_map, load_land_cover_classes,
                    land_cover_available, model_domain_extent,
                    filename_slug)
from src.events import add_days_from_t0, find_rainfall_peak
from src import metrics, plotting

# %% [markdown]
# ## 1. Configuration
#
# `config.yaml` is the single source of truth. `load_config` resolves paths and
# validates: exactly one baseline, every delivered file present, windows sane.
# Scenarios marked `available: false` are experiment design, not on disk: listed and
# skipped, never deleted.

# %%
# Read and validate the config, then pull out the settings used repeatedly below:
# the storyline, its t0, and the two event windows.
cfg = load_config()
# By flag, not by position. Since the seven-event catalogue landed, `storylines` is a
# list of eight and this notebook analyses exactly one of them: the pilot realisation,
# superseded by the catalogue but written up here. `cfg["storylines"][0]` would silently
# repoint this notebook at a catalogue event if the list were ever reordered.
storyline = pilot_storyline(cfg)
t0 = storyline["t0"]
narrow, wide = cfg["windows"]["narrow"], cfg["windows"]["wide"]

# Output folders, created if this is a first run.
figdir = cfg["paths"]["outputs_figures_abs"]
tabdir = cfg["paths"]["outputs_tables_abs"]
figdir.mkdir(parents=True, exist_ok=True)
tabdir.mkdir(parents=True, exist_ok=True)

# Iterate over what has been DELIVERED, not over the full experiment design.
# `labels` maps scenario id -> display name, used in every table and figure;
# `pending` is the undelivered remainder, reported once so nothing looks missing.
scenarios = available_scenarios(cfg)
baseline_id = next(s["id"] for s in scenarios if s["is_baseline"])
labels = {s["id"]: s["label"] for s in scenarios}
pending = [s["label"] for s in cfg["scenarios"] if not s.get("available", True)]

print(f"storyline: {storyline['id']}   t0 = {t0}   baseline = {baseline_id}")
print(f"scenarios in hand ({len(scenarios)}):", ", ".join(labels.values()))
if pending:
    print(f"awaiting delivery ({len(pending)}):", ", ".join(pending))

# %% [markdown]
# ### A small dask cluster
# Domain is tiny, so this mostly exposes the dashboard. `processes=False` keeps
# everything in-process, the simplest headless-safe choice. Swap for a `LocalCluster`
# when domain or ensemble grows.

# %%
from dask.distributed import Client

# Start the cluster, but treat it as optional: if a port is taken or the scheduler
# refuses to start, fall back to dask's default scheduler rather than stopping.
try:
    client = Client(processes=False, dashboard_address=":0")
    print("dask dashboard:", client.dashboard_link)
except Exception as exc:  # never let the cluster block the analysis
    client = None
    print("dask Client unavailable, using the default scheduler:", exc)

# %% [markdown]
# ## 2. Boundaries
#
# Three layers, all WGS84, same CRS as the model grid, so no reprojection.
#
# | layer | role | what it is |
# |---|---|---|
# | `catchment` | analysis | union of the 9 sub-basins, 21,658 km2. Selects the cells. |
# | `subcatchments` | reference | the 9 HydroBASINS sub-basins, drawn as outlines |
# | `municipal` | reference | Morondava ADM2 district, 5,691 km2 |
#
# The catchment replaced the district as analysis unit: the district is political, so a
# catchment total over it was not a catchment total of anything. It stays on the maps
# so results remain locatable against earlier runs.
#
# Sub-basins are drawn but never summarised separately here: several are smaller than
# one 0.25 degree cell, so a per-sub-basin number would rest on 1-3 cells.

# %%
# Load every layer named in the config. `boundaries` goes to every map function;
# `boundaries[analysis_layer]` is the only one that selects grid cells.
boundaries = load_map_boundaries(cfg)
analysis_layer = analysis_boundary_name(cfg)
clip_method = cfg["boundaries"]["clip_method"]

# Styling for the map reference lines, passed to every plotting call so colours and
# weights stay a config edit rather than a code edit.
map_layers = cfg["map_layers"]

# Report both areas as a sanity check on which features we actually got. The
# catchment area is summed from the sub-basins' own `SUB_AREA` field rather than
# computed from the geometry, which would need an equal-area reprojection.
subcatchment_areas_km2 = boundaries["subcatchments"]["SUB_AREA"]
print(f"catchment: {len(subcatchment_areas_km2)} sub-basins, "
      f"~{subcatchment_areas_km2.sum():.0f} km^2 total "
      f"(smallest {subcatchment_areas_km2.min():.0f}, "
      f"largest {subcatchment_areas_km2.max():.0f})")
print(f"district:  {boundaries['municipal'].iloc[0]['shapeName']}  "
      f"~{boundaries['municipal'].iloc[0]['area_sqk']:.0f} km^2 (map reference only)")
print(f"analysis unit: {analysis_layer}, cells selected by {clip_method}")

# Report the dissolve repair rather than letting it be silent. Adjacent HydroBASINS
# polygons do not share edges vertex-for-vertex, so unioning them leaves hairline
# gaps; `load_boundary` fills any below 0.005 deg2 and keeps anything larger, which
# a genuine endorheic hole would be. None here is real: `ENDO` is 0 for all nine.
filled = boundaries[analysis_layer].attrs.get("sliver_holes_filled", 0)
print(f"dissolve: {filled} sliver gaps between sub-basins filled "
      f"(too small to move a cell centre; they only cluttered the maps)")

# %% [markdown]
# ## 3. Load the delivered scenarios, convert units, clip to the catchment
#
# `open_scenario`: hydrology variable names, fluxes to mm/day (soil-moisture states
# stay mm), ET derived from latent heat, `-1e+10` ancillary sentinel masked,
# end-of-period time stamps fixed. `clip_to_morondava(method="center")` keeps cells
# whose centre falls inside the catchment: 29 cells, ~20,300 km2, within 6% of the true
# 21,658. All lazy and chunked.
#
# Footprint intersection (`method="intersect"`) would keep 51 cells spanning ~35,700
# km2, a 65% overshoot. That rule suited the much smaller district this pilot started
# on, where the edge effect was minor. Testing the sensitivity is a config edit
# (`boundaries.clip_method`).
#
# The sentinel mask is a guard now, not a repair: corrected files contain no `-1e+10`
# points. It stays because it costs nothing, no real hydrological quantity comes within
# nine orders of magnitude of that value, and it catches a regression immediately.
#
# Delivery arrives cropped to a 12 x 16 box containing the whole catchment (43.46-45.55
# E, -21.53 to -19.64), so the one-time `scripts/subset_to_hub.py` step is gone.

# %%
# Two dicts per scenario, and the difference between them matters:
#
#   `domains`    -> the full delivered 12 x 16 box, unclipped. MAPS ONLY.
#   `catchments` -> the same data clipped to the catchment. EVERY METRIC AND SCALAR.
#
# Keeping both means the maps show regional context while every reported number
# stays the 29-cell catchment quantity the project defines. Never compute a metric
# from `domains`: it spans ocean and cells far outside the catchment, so a catchment
# mean of it is not the catchment mean of anything.
domains = {}
catchments = {}
for scenario in scenarios:
    # Both ids: a run is a (land cover, event) pair, and the file lives under this
    # storyline's `runs` block in the config.
    ds = open_scenario(cfg, scenario["id"], storyline["id"])
    domains[scenario["id"]] = add_days_from_t0(ds, t0)
    clipped = clip_to_morondava(ds, boundaries[analysis_layer], method=clip_method)
    catchments[scenario["id"]] = add_days_from_t0(clipped, t0)

# Count retained cells via `precip`, finite over the whole domain. `runoff` would
# under-report wherever it happens to be NaN.
n_cells = int(catchments[baseline_id]["precip"].isel(time=0).notnull().sum())
n_domain_cells = int(domains[baseline_id]["precip"].isel(time=0).notnull().sum())
print(f"loaded {len(catchments)} scenarios; {n_cells} grid cells in the catchment "
      f"by {clip_method} rule "
      f"({n_domain_cells} land cells in the full delivered domain)")

# %% [markdown]
# ### Evapotranspiration: two definitions, cross-checked
#
# JULES does not output ET. Provider specifies `ET = latent_heat / 2454000` (W m-2 over
# J kg-1 gives kg m-2 s-1, then mm/day), held in `et`. The earlier pipeline used
# `fqw_gb`, gridbox moisture flux from the surface, kept here as `et_fqw`. Different
# fields, so the switch is a real change of definition. This cell records the
# difference.
#
# On corrected data both are positive and agree closely, catchment means around
# 3.7 mm/day: an independent check that the surface energy balance is healthy. Under
# the broken ancillary both came out near -129 mm/day, not a sign convention to flip
# but a physically impossible latent heat flux, there being no soil water to
# evaporate.

# %%
# One row per scenario comparing the two ET definitions: the catchment mean of each,
# plus the largest per-cell, per-day gap between them. The max difference is the
# honest number, since two series can share a mean and still disagree daily.
et_check = pd.DataFrame({
    labels[sid]: {
        "et (from latent_heat), mean mm/day":
            float(metrics.catchment_mean(catchments[sid]["et"]).mean()),
        "et_fqw (from fqw_gb), mean mm/day":
            float(metrics.catchment_mean(catchments[sid]["et_fqw"]).mean()),
        "max |difference|, mm/day":
            float(abs(catchments[sid]["et"] - catchments[sid]["et_fqw"]).max()),
    } for sid in catchments
}).T
et_check.to_csv(tabdir / "et_definition_check.csv")
et_check

# %% [markdown]
# ## 4. Sanity-check the grid, and confirm t0 is the rainfall peak
#
# Map the full delivered domain with every boundary layer, then confirm t0 from the
# rainfall peak within the catchment. Never a global argmax: the domain-wide maximum is
# an unrelated offshore event on 2011-04-06.
#
# The map shows the whole 12 x 16 box, not the clip, so the catchment reads in context.
# The clip is checked numerically instead, by section 3's cell count.
#
# This figure carries the boundary legend, setting the line convention for every map
# below: coastline grey, district dashed purple, sub-basins thin blue, catchment thick
# blue.

# %%
# Rainfall over the full domain on t0 itself, all boundaries drawn, so they can be
# eyeballed against the grid they are cut from.
fig_boundary_map = plotting.plot_boundary_over_grid(
    domains[baseline_id]["precip"].sel(time=str(t0)), boundaries,
    map_layers=map_layers,
    save_path=figdir / "00_boundary_over_grid.png",
    title=f"Rainfall on t0 ({t0}), full domain with the Morondava boundaries",
)

# Find the wettest day in the ingested `precip` over the catchment and check it lands
# on the configured t0. `reduce="max"` gives the peak CELL, not the catchment mean.
peak_date, peak_val = find_rainfall_peak(catchments[baseline_id]["precip"], reduce="max")
nominal = storyline["peak_precip_mm_nominal"]
print(f"on-grid catchment rainfall peak: {peak_date} = {peak_val:.1f} mm/day")
print(f"  matches config t0 ({t0}): {peak_date == t0}")
print(f"  nominal documented value: {nominal} mm/day  "
      f"(on-grid is lower; see data_notes.md)")

# Cross-check against the RAW SEAS5.1 driving file: independent confirmation of t0
# that does not pass through the model at all. Optional, because the file lived under
# data/old/ and goes away when that archive is cleaned up. The check above, on the
# model's own `precip`, is the one that matters.
if storyline.get("driving_available", True):
    rain = open_driving(storyline["driving_path"])

    # Rainf.nc has 1-D lat/lon, so a bounding-box mask is enough here (the model
    # grid's 2-D coordinates are what force the polygon mask used elsewhere). The
    # bbox is coarser than the catchment polygon, fine for confirming a date.
    catchment_bounds = boundaries[analysis_layer].total_bounds
    rlat = (rain["lat"] >= catchment_bounds[1]) & (rain["lat"] <= catchment_bounds[3])
    rlon = (rain["lon"] >= catchment_bounds[0]) & (rain["lon"] <= catchment_bounds[2])
    rain_catchment = rain.where(rlat & rlon, drop=True)

    # Rename to the y/x names find_rainfall_peak expects, then take the same peak.
    rdate, rval = find_rainfall_peak(rain_catchment.rename({"lat": "y", "lon": "x"}),
                                     reduce="max")
    print(f"raw driving (Rainf.nc) catchment peak: {rdate} = {rval:.1f} mm/day")
else:
    print("raw-driving cross-check skipped: "
          f"{storyline['driving_path'].name} is not on disk")

# %% [markdown]
# ## 5. Catchment-average event time series
#
# `catchment_mean`: area-weighted (cos-latitude), land-only spatial mean. Every
# variable plotted against `days_from_t0` so scenarios align on t0.

# %%
# Only the gridbox variables. `soil_moisture_layers` carries a `soil` dimension, so
# a catchment mean of it is a (time, soil) array, not the time series every consumer
# of this dict expects. Analyse layers separately if you need them.
CATCHMENT_VARS = ["precip", "runoff", "surf_runoff", "subsurf_runoff",
                  "et", "et_fqw", "soil_moisture"]

# Collapse every scenario's gridded fields to catchment time series:
# catchment[scenario][variable] -> a 1-D series against days_from_t0. Computed once
# here, reused by every metric and figure below.
catchment = {
    sid: {var: metrics.catchment_mean(clipped[var]) for var in CATCHMENT_VARS}
    for sid, clipped in catchments.items()
}

# Assemble the figure panels: one panel per variable, one line per scenario within
# it. Only four of the seven variables are plotted; the rest feed the metrics.
panels = []
for var, var_label in [("precip", "Rainfall"), ("runoff", "Runoff"),
                       ("soil_moisture", "Soil moisture"), ("et", "ET")]:
    panels.append((var_label, {labels[sid]: catchment[sid][var] for sid in catchments}))

fig_event_series = plotting.plot_event_timeseries(
    panels, save_path=figdir / "01_event_timeseries.png",
    title=f"Catchment response around t0 ({t0})",
)

# %% [markdown]
# ## 6. Event metrics (both windows, catchment scale)
#
# Per scenario and window: peak 1-day and centred 3-day runoff, event-total runoff,
# runoff-peak lag behind rainfall, antecedent soil moisture.
#
# Lag is a result, never an assumption. t0 is fixed by rainfall, so wherever the runoff
# peak lands is what the model produced. Expect it short at daily resolution in a
# catchment this small and flashy.

# %%
def scenario_metrics(sid, window):
    """Catchment-scale event metrics for one scenario and one window."""
    runoff = catchment[sid]["runoff"]
    soil_moisture = catchment[sid]["soil_moisture"]
    lag = metrics.peak_timing_and_lag(runoff, window)
    return {
        "max_1day_runoff": float(metrics.max_1day(runoff, window)),
        "max_3day_runoff": float(metrics.max_rolling_3day(runoff, window)),
        "event_total_runoff_mm": float(metrics.event_total(runoff, window)),
        "runoff_peak_lag_days": lag["lag_days"],
        "antecedent_soil_moisture_mm": float(
            metrics.antecedent_soil_moisture(soil_moisture, days_before=abs(narrow[0]))
        ),
    }


# One row per (scenario, window) pair: both windows for every scenario, because the
# convention is that every event metric is reported for both.
rows = []
for sid in catchments:
    for window_name, window in [("narrow", narrow), ("wide", wide)]:
        record = scenario_metrics(sid, window)
        record.update(scenario=labels[sid], window=window_name)
        rows.append(record)

metrics_table = pd.DataFrame(rows).set_index(["scenario", "window"]).sort_index()
metrics_table.to_csv(tabdir / "metrics_catchment.csv")
metrics_table

# %% [markdown]
# ## 7. Change vs the degraded baseline
#
# Every scenario against `degraded` for the same storyline, absolute and percentage
# change. The comparison the project exists to make, and the first delivery where it
# means anything: under the broken ancillary every difference was exactly zero.
#
# Watch the sign. Negative change in peak runoff means restoration damps the flood
# response, the hypothesised NBS benefit.

# %%
# Three nested loops: window, then scenario, then metric. For each combination take
# the baseline's value and the scenario's value, recording both absolute and
# percentage change. The baseline is skipped, since it would compare with itself.
compare_rows = []
for window_name, window in [("narrow", narrow), ("wide", wide)]:
    base = scenario_metrics(baseline_id, window)
    for sid in catchments:
        if sid == baseline_id:
            continue
        current = scenario_metrics(sid, window)
        for metric_name, base_value in base.items():
            absolute, percent = metrics.compare_to_baseline(
                current[metric_name], base_value)
            compare_rows.append(dict(
                scenario=labels[sid], window=window_name, metric=metric_name,
                absolute=absolute, percent=percent))

comparison = pd.DataFrame(compare_rows)
comparison.to_csv(tabdir / "comparison_vs_baseline.csv", index=False)

# Bar chart: peak 1-day and 3-day catchment runoff across scenarios (narrow window)
bar_table = pd.DataFrame({
    labels[sid]: {
        "max 1-day": scenario_metrics(sid, narrow)["max_1day_runoff"],
        "max 3-day": scenario_metrics(sid, narrow)["max_3day_runoff"],
    } for sid in catchments
}).T
fig_metric_bars = plotting.plot_metric_bars(
    bar_table, save_path=figdir / "02_metric_bars.png",
    title="Catchment runoff metrics (narrow window)", ylabel="mm/day",
    baseline_id=labels[baseline_id],
)

# %% [markdown]
# ## 7b. Is that change the land cover, or the head start? Dump sensitivity
#
# Every number in section 7 conflates two claims. A restored scenario differs from
# degraded because (a) its vegetation acts during the event via interception,
# roughness, rooting depth and infiltration, and because (b) it was spun up under that
# vegetation, so entered the run with different soil moisture. Only (a) is "restoration
# reduces flooding"; (b) is a head start.
#
# The `dump_sensitivity` runs make the split exact rather than arguable: each
# scenario's land cover started from the degraded run's dump (the JULES restart state,
# soil moisture and soil/surface temperature, verified to carry neither vegetation nor
# soil properties). Fixing the initial state leaves land cover as the only difference:
#
# | comparison | isolates |
# |---|---|
# | scenario's own run minus baseline | total effect (what section 7 reports) |
# | scenario's cover on baseline's dump minus baseline | land cover during the run |
# | scenario's own run minus same cover on baseline's dump | antecedent state |
#
# The two parts sum to the total by construction; see
# `metrics.decompose_land_cover_effect`. `degraded` needs no twin: its main run is
# already its own cover on its own dump, so it is the reference.

# %%
# Load the dump-sensitivity twins exactly as the main scenarios were loaded, so the
# two sets are directly comparable. Keyed by the scenario whose LAND COVER they use.
dump_sensitivity_catchments = {}
for run in available_dump_sensitivity_runs(cfg):
    ds = open_dump_sensitivity(cfg, run["scenario_id"], storyline["id"])
    clipped = clip_to_morondava(ds, boundaries[analysis_layer],
                                method=clip_method)
    dump_sensitivity_catchments[run["scenario_id"]] = add_days_from_t0(clipped, t0)

# Report what loaded; an empty dict is a valid state and skips the section.
if dump_sensitivity_catchments:
    print(f"dump-sensitivity runs loaded ({len(dump_sensitivity_catchments)}): "
          + ", ".join(labels[sid] for sid in dump_sensitivity_catchments))
    print("each uses its own land cover but the "
          f"{labels[baseline_id]} dump (initial state)")
else:
    print("no dump-sensitivity runs delivered — this section is skipped")


# %%
def common_dump_metrics(sid, window):
    """The same catchment metrics as `scenario_metrics`, on the common-dump twin.

    Deliberately mirrors `scenario_metrics` so the two are commensurable: identical
    reductions, window and catchment mean. The only difference is the initial state
    the run started from.
    """
    clipped = dump_sensitivity_catchments[sid]
    runoff = metrics.catchment_mean(clipped["runoff"])
    soil_moisture = metrics.catchment_mean(clipped["soil_moisture"])
    return {
        "max_1day_runoff": float(metrics.max_1day(runoff, window)),
        "max_3day_runoff": float(metrics.max_rolling_3day(runoff, window)),
        "event_total_runoff_mm": float(metrics.event_total(runoff, window)),
        "antecedent_soil_moisture_mm": float(
            metrics.antecedent_soil_moisture(soil_moisture, days_before=abs(narrow[0]))
        ),
    }


DECOMPOSED_METRICS = ["max_1day_runoff", "max_3day_runoff",
                      "event_total_runoff_mm", "antecedent_soil_moisture_mm"]

# For each scenario, gather the three values the split needs (its own run, its
# common-dump twin, and the baseline), then decompose each metric in turn.
decomposition_rows = []
for sid in dump_sensitivity_catchments:
    own = scenario_metrics(sid, narrow)
    common = common_dump_metrics(sid, narrow)
    base = scenario_metrics(baseline_id, narrow)
    for metric_name in DECOMPOSED_METRICS:
        split = metrics.decompose_land_cover_effect(
            baseline_value=base[metric_name],
            common_dump_value=common[metric_name],
            own_dump_value=own[metric_name],
        )
        decomposition_rows.append(dict(scenario=labels[sid], metric=metric_name,
                                       **split))

decomposition = pd.DataFrame(decomposition_rows)
decomposition.to_csv(tabdir / "dump_decomposition.csv", index=False)
decomposition.round(3)

# %% [markdown]
# Reading the table: for runoff metrics nearly all the total sits in `land_cover`, so
# the reduction is real land-surface physics, not an initialisation artefact. The
# robustness check on section 7.
#
# Antecedent soil moisture behaves differently, its two contributions having opposite
# signs. Restored vegetation transpires more during spin-up, so the restored run enters
# the storyline drier than degraded, and that negative `initial_state` term cancels
# most of the positive `land_cover` term. Section 7's antecedent-moisture figure
# therefore understates what the land cover does; the common-dump comparison is several
# times larger.
#
# Both framings are legitimate, answering different questions. Main scenarios ask what
# if this landscape had been restored for decades. Dump-sensitivity runs ask what if we
# restored today, on the soil we have.

# %%
# Reuse the existing grouped-bar figure: one group per scenario, one bar per
# contribution, so the split is visible at a glance. Percentages (not absolutes) so
# metrics in mm/day and mm can share an axis.
if dump_sensitivity_catchments:
    peak = decomposition[decomposition["metric"] == "max_1day_runoff"]
    split_table = peak.set_index("scenario")[["land_cover_pct", "initial_state_pct"]]
    split_table.columns = ["land cover during run", "initial state (dump)"]
    fig_decomposition = plotting.plot_metric_bars(
        split_table, save_path=figdir / "02b_dump_decomposition.png",
        title="Peak 1-day runoff change vs degraded, split by cause (narrow window)",
        ylabel="% change vs degraded",
    )

# %% [markdown]
# ## 8. Spatial change maps (scenario minus degraded)
#
# Grid-cell peak 1-day runoff, each scenario minus degraded, diverging scale centred on
# zero. Full domain, all boundaries drawn: the response does not stop at the catchment
# divide, and section 7's catchment scalars summarise this field rather than exhaust
# it.

# %%
# The baseline's peak-runoff FIELD (per grid cell, not catchment-averaged), the
# reference every scenario map is differenced against. Built from `domains`, so this
# is a map quantity; the catchment numbers come from `catchments` in section 7.
baseline_field = metrics.max_1day(domains[baseline_id]["runoff"], narrow)

# One map per non-baseline scenario: same metric, minus the baseline field.
for sid in domains:
    if sid == baseline_id:
        continue
    field = metrics.max_1day(domains[sid]["runoff"], narrow)
    change, _ = metrics.compare_to_baseline(field, baseline_field)
    fig_change_map = plotting.plot_spatial_change_map(
        change, boundaries, map_layers=map_layers,
        save_path=figdir / f"03_change_{sid}.png",
        title=f"Max 1-day runoff: {labels[sid]} − degraded", units="mm/day",
    )

# %% [markdown]
# ## 8b. The landscape each scenario represents
#
# Orientation figure. One panel per scenario showing THAT scenario's own land cover,
# UNLCCS classes from `data/landcover_arcgis.gdb`, framed on the modelled domain with
# catchment, sub-basins, district and coastline over it.
#
# No model output here, deliberately; the response is in `03_change_*.png`. A 0.25
# degree runoff field over a ~1 km land-cover map invited the eye to read a
# cell-by-cell correspondence neither resolution supports.
#
# What to look for: how much of the catchment changes class between panels, and where.
# Morondava sits on the dry western side, grassland and mosaic herbaceous cover, where
# the eastern rainforest belt gives way. The landscape the restoration scenarios act
# on.
#
# Panels share one code-to-colour lookup, valid only because the export script remaps
# every scenario onto one scheme: inside the geodatabase each raster numbers its
# classes alphabetically, so code 2 means different things in different scenarios. The
# legend covers the union across panels, so a class restoration removes still has an
# entry.
#
# Optional. GeoTIFFs come from `scripts/export_land_cover.py`, needing an external GDAL
# outside `uv sync` (see the README). Without them this section prints a note and
# skips.

# %%
# Frame on the modelled domain, derived from the delivered grid rather than written
# down, so it cannot drift if the delivery changes. Outer cell EDGES, so whole grid
# boxes show. `domains` is the unclipped 12 x 16 box, which is the right input here:
# the clipped one would give the extent of the catchment, a different question.
if land_cover_available(cfg, baseline_id):
    model_extent = model_domain_extent(domains[baseline_id])

    # One raster per delivered scenario, each its own land cover, plus the shared
    # code -> name -> colour table. Keyed by display label so the panels are titled.
    land_cover_by_scenario = {
        labels[sid]: open_land_cover_map(cfg["land_cover"]["map_paths"][sid])
        for sid in domains if land_cover_available(cfg, sid)
    }
    land_cover_classes = load_land_cover_classes(
        cfg["land_cover"]["class_table_path"])

    fig_land_cover = plotting.plot_land_cover_by_scenario(
        land_cover_by_scenario, land_cover_classes, boundaries,
        map_layers=map_layers,
        extent=model_extent,
        ocean_color="#" + cfg["land_cover"]["ocean_colour"],
        save_path=figdir / "09_land_cover_by_scenario.png",
        title="Morondava: land cover by scenario, over the modelled domain",
    )
else:
    print("Land-cover figure skipped — the exported GeoTIFFs are not in\n"
          "data/derived/. To produce them (one-time, needs an external GDAL):\n"
          "    uv run python scripts/export_land_cover.py\n"
          "See the README, 'Optional: land-cover figure'.")

# %% [markdown]
# ## 9. Land cover / PFT fractions
#
# Each run's land cover is baked into its output as `frac`, 13 surface types. Map every
# type's fraction per scenario, so the differences driving the storyline comparison are
# visible. Full domain, boundaries drawn, like the other maps.
#
# One figure per surface type: `05_pft_fractions_<type>.png`, plus the difference
# against degraded, `05b_pft_change_<type>.png` (section 9b).
#
# All 13 types are drawn, including absent ones. Two (needleleaf deciduous tree,
# snow / ice) are zero across the whole domain in every scenario and come out blank. A
# real property of this delivery, so shown rather than hidden, and a future storyline
# where they are non-zero needs no code change.

# %%
# The surface-type ORDER is the contract shared by the model's `frac` `type`
# dimension and this list, so it lives in config.yaml rather than being retyped here.
# See the `surface_types` block.
SURFACE_TYPES = [s["label"] for s in cfg["surface_types"]]

# Read `frac` straight from each raw file rather than via `open_scenario`, because
# it is a land-cover fraction, not one of the unit-converted analysis variables.
# Land cover is fixed through the run, so any timestep will do. Left unclipped: these
# are maps, and no metric is computed from them. All surface types are kept here; the
# loops below select one at a time.
frac_all_types = {}
for scenario in scenarios:
    raw = xr.open_dataset(storyline["run_paths"][scenario["id"]])
    frac_all_types[scenario["label"]] = raw["frac"].isel(time=0)

# %% [markdown]
# ### 9b. The same fractions, differenced against degraded
#
# Absolute maps share a 0-1 scale, so a few percent of extra tree cover is hard to see.
# Differencing puts the change on a symmetric scale: brown loses that surface type,
# green gains it. Each figure carries its own scale, set by the largest change in that
# type, so a type that barely moves is not flattened by one that moves a lot.
#
# This is the land-cover forcing behind every runoff difference in sections 7 and 8.
# Read them together: where the fraction changes most is where the peak runoff change
# should appear.

# %%
# One pass per surface type, writing both figures for it. Two nested selections: pick
# the type out of each scenario's `frac`, then difference every non-baseline scenario
# against the baseline. The baseline is skipped in the difference: against itself it
# is identically zero and would waste a panel. `frac_change` is empty when only the
# baseline has been delivered, so that figure is guarded.
for type_index, surface_type in enumerate(SURFACE_TYPES):
    slug = filename_slug(surface_type)
    frac_fields = {label: frac.isel(type=type_index)
                   for label, frac in frac_all_types.items()}

    fig_pft = plotting.plot_pft_fraction_maps(
        frac_fields, boundaries, map_layers=map_layers,
        save_path=figdir / f"05_pft_fractions_{slug}.png",
        title=f"{surface_type} fraction by scenario",
    )

    baseline_frac = frac_fields[labels[baseline_id]]
    frac_change = {label: field - baseline_frac
                   for label, field in frac_fields.items()
                   if label != labels[baseline_id]}

    if frac_change:
        fig_pft_change = plotting.plot_pft_fraction_change_maps(
            frac_change, boundaries, map_layers=map_layers,
            save_path=figdir / f"05b_pft_change_{slug}.png",
            title=f"{surface_type} fraction: scenario minus "
                  f"{labels[baseline_id]}",
        )

if not any(s["id"] != baseline_id for s in scenarios):
    print("PFT difference maps skipped: only the baseline land cover is delivered")
print(f"wrote PFT maps for {len(SURFACE_TYPES)} surface types to {figdir}")

# %% [markdown]
# ## 10. Historical context: 1980-2014, observation-forced
#
# Historical runs forced by E2O (eartH2Observe) rather than a SEAS5.1 forecast, the
# "observation data" of the project brief. They are what makes the word unprecedented
# mean anything: without a climatology, a big number is just a big number.
#
# Corrected delivery gives daily runs (12,784 records, 1980-01-01 to 2014-12-31) for
# all three land covers. Two consequences:
#
# 1. Like-for-like comparison: the historical side supports the same metrics as the
#    storyline side, so peak against peak is a fair test.
# 2. Each land cover brings its own 35-year distribution, so restoration can be asked
#    whether it shifts the climatology, not just the response to one event.
#
# (Earlier versions had one monthly, degraded-only run. Monthly means cannot resolve a
# flood peak, and `metrics.require_daily` refuses daily-only metrics on coarse data
# rather than returning a plausible wrong number. The guard stays for a future coarse
# delivery, with nothing to refuse today.)

# %%
# Load all three land covers at daily resolution and collapse each to catchment series
# once. 12,784 values per variable is small, so we pull them into memory and work in
# plain numpy from here on: dask cannot take a median across a full axis, and there is
# nothing to gain by staying lazy at this size.
HISTORICAL_VARS = ["precip", "runoff", "soil_moisture", "et"]

# Same open-clip-reduce pattern as the storyline runs, but reducing all the way to
# in-memory series: historical_daily[scenario][variable] -> 12,784 values.
# `.compute()` is where the lazy dask graph is actually evaluated.
historical_daily = {}
for scenario in scenarios:
    ds = open_historical(cfg, scenario_id=scenario["id"], resolution="daily")
    ds = clip_to_morondava(ds, boundaries[analysis_layer], method=clip_method)
    historical_daily[scenario["id"]] = {
        var: metrics.catchment_mean(ds[var]).compute() for var in HISTORICAL_VARS
    }

# Report the record's span and confirm the cadence, since the daily-only metrics
# below silently depend on it.
reference = historical_daily[baseline_id]["precip"]
print(f"historical (daily): {reference.sizes['time']} records, "
      f"{str(reference.time.values[0])[:10]} to {str(reference.time.values[-1])[:10]}")
print(f"forcing: {cfg['historical']['forcing']}")
print(f"land covers: {', '.join(labels[sid] for sid in historical_daily)}")
print(f"time step confirmed as: {metrics.infer_time_step(reference)}")

# %% [markdown]
# ### 10a. The long climatology view
#
# Per variable: largest daily value in each calendar year (35 values), plus the DJF
# mean per year. DJF because the Morondava flood season and the tropical-cyclone window
# the storyline catalogue targets are both austral summer.
#
# Both statistics come from the daily series. The plot resamples to monthly means only
# so 35 years reads as a trend rather than 12,784 spikes. Table numbers are not
# resampled.

# %%
# For each variable, reduce the baseline's 35-year daily series two ways (one annual
# maximum per year, one DJF mean per year), keeping the full series alongside them
# for plotting. Baseline only; the per-scenario view is in 10b.
historical_annual = {}
for var, var_label, units in [("precip", "Rainfall", "mm/day"),
                              ("runoff", "Runoff", "mm/day"),
                              ("soil_moisture", "Soil moisture", "mm"),
                              ("et", "ET", "mm/day")]:
    series = historical_daily[baseline_id][var]
    historical_annual[var] = {
        "label": var_label,
        "units": units,
        "annual_max": metrics.annual_maximum(series),
        "djf_mean": metrics.seasonal_mean(series, season="DJF"),
        "series": series,
    }

# Collapse those 35-value distributions to a summary row per variable.
historical_summary = pd.DataFrame({
    entry["label"]: {
        "annual max: min": float(entry["annual_max"].min()),
        "annual max: median": float(entry["annual_max"].median()),
        "annual max: max": float(entry["annual_max"].max()),
        "DJF mean: median": float(entry["djf_mean"].median()),
        "units": entry["units"],
    } for entry in historical_annual.values()
}).T
historical_summary.to_csv(tabdir / "historical_summary.csv")
historical_summary

# %%
# Monthly means for DISPLAY ONLY, since a 35-year daily line is unreadable. "MS" is
# the month-start frequency, so each point is the mean of one calendar month.
rainfall_monthly = historical_annual["precip"]["series"].resample(time="MS").mean()

fig_rainfall_history = plotting.plot_historical_context(
    rainfall_monthly,
    save_path=figdir / "04a_historical_rainfall_series.png",
    title="Morondava catchment rainfall, 1980–2014 (monthly means of the daily "
          "E2O-forced run)",
    ylabel="rainfall (mm/day)",
)

# %% [markdown]
# ### 10b. The like-for-like comparison
#
# What the project brief asks for: the storyline's event metrics against the
# distribution of the same metrics over 35 years.
#
# Definitions are shared deliberately. `metrics.annual_maximum` on a daily series is
# the historical analogue of `max_1day`, `metrics.annual_maximum_rolling` of
# `max_rolling_3day`: same centred rolling mean, same reduction, grouped by year
# instead of windowed on t0. Two numbers are comparable only if the same operation
# produced them.

# %% [markdown]
# #### Rainfall: how unprecedented is the storyline event?
#
# Both sides are the same quantity, maximum single-day catchment-mean rainfall, so the
# comparison means something. Rainfall is identical across the three land covers since
# they share one forcing, so one distribution suffices. Runoff, below, is where the
# covers diverge.

# %%
# The storyline side: one number, the wettest catchment-mean day in the event
# window. The wide window is used so the peak cannot fall outside it.
storyline_peak_rain = float(
    metrics.max_1day(metrics.catchment_mean(catchments[baseline_id]["precip"]), wide)
)

# The historical side: the same quantity, once per year, then count how many of
# those 35 years reach the storyline value.
historical_peak_rain = metrics.annual_maximum(historical_daily[baseline_id]["precip"])
exceeded = int((historical_peak_rain.values >= storyline_peak_rain).sum())

print(f"storyline max 1-day catchment rainfall : {storyline_peak_rain:.1f} mm/day")
print(f"historical annual maxima (35 years)    : "
      f"min={float(historical_peak_rain.min()):.1f}  "
      f"median={float(historical_peak_rain.median()):.1f}  "
      f"max={float(historical_peak_rain.max()):.1f} mm/day")
print(f"historical years matching or exceeding it: {exceeded} of "
      f"{historical_peak_rain.sizes['year']}")

# The RAW daily series here, deliberately: this figure shows the storyline day against
# every individual day on record, not against a smoothed one.
fig_daily_rainfall = plotting.plot_historical_context(
    historical_daily[baseline_id]["precip"], storyline_value=storyline_peak_rain,
    save_path=figdir / "04c_historical_daily_rainfall.png",
    title="Morondava catchment rainfall, 1980–2014 (daily, E2O-forced)",
    ylabel="rainfall (mm/day)",
    storyline_label="storyline peak day",
)

fig_rainfall_boxplot = plotting.plot_historical_boxplot(
    historical_peak_rain.values, {"storyline peak day": storyline_peak_rain},
    save_path=figdir / "04_historical_boxplot.png",
    title="Storyline rainfall vs the 1980–2014 record (like-for-like)",
    ylabel="max 1-day catchment rainfall (mm/day)",
)

# %% [markdown]
# #### Runoff: the comparison the project is actually for
#
# Same construction, on runoff. Each land cover brings its own 35-year distribution,
# the historical run having been delivered for all three. The figure carries two
# readings at once:
#
# - Within a box: does restoration shift the climatology of annual flood peaks,
#   independently of any one storyline?
# - Point against its own box: how far outside its own 35-year record does the
#   storyline event sit, under that cover?
#
# Each scenario's storyline point sits on its own box, so the comparison is never
# across land covers by accident.

# %%
# Historical annual maxima per land cover, using the SAME reductions as the
# storyline metrics: annual_maximum <-> max_1day, annual_maximum_rolling <->
# max_rolling_3day. Compare like with like, or do not compare.
historical_runoff_max1day = {
    labels[sid]: metrics.annual_maximum(historical_daily[sid]["runoff"])
    for sid in historical_daily
}
historical_runoff_max3day = {
    labels[sid]: metrics.annual_maximum_rolling(historical_daily[sid]["runoff"],
                                                window_days=3)
    for sid in historical_daily
}

# Two metrics x every scenario. Each entry below pairs a historical distribution
# with the function that fetches the MATCHING storyline number, so the two sides
# cannot drift apart as the table is extended.
runoff_rows = []
for metric_label, historical_by_scenario, storyline_getter in [
    ("max 1-day runoff", historical_runoff_max1day,
     lambda sid: scenario_metrics(sid, narrow)["max_1day_runoff"]),
    ("max 3-day runoff", historical_runoff_max3day,
     lambda sid: scenario_metrics(sid, narrow)["max_3day_runoff"]),
]:
    for sid in catchments:
        historical_values = historical_by_scenario[labels[sid]]
        storyline_value = storyline_getter(sid)
        runoff_rows.append({
            "metric": metric_label,
            "scenario": labels[sid],
            "storyline": storyline_value,
            "historical_median": float(historical_values.median()),
            "historical_max": float(historical_values.max()),
            # How many of the 35 observed years reach the storyline value. Zero
            # means the event is outside the entire observation-forced record.
            "historical_years_exceeding": int(
                (historical_values.values >= storyline_value).sum()),
            "historical_n_years": int(historical_values.sizes["year"]),
        })

runoff_vs_historical = pd.DataFrame(runoff_rows)
runoff_vs_historical.to_csv(tabdir / "storyline_vs_historical_daily.csv", index=False)

fig_runoff_boxplot = plotting.plot_historical_boxplot(
    {label: values.values for label, values in historical_runoff_max1day.items()},
    {labels[sid]: scenario_metrics(sid, narrow)["max_1day_runoff"] for sid in catchments},
    save_path=figdir / "04b_historical_runoff_boxplot.png",
    title="Storyline runoff vs each land cover's 1980–2014 record (like-for-like)",
    ylabel="max 1-day catchment runoff (mm/day)",
)
runoff_vs_historical

# %% [markdown]
# ## 11. What this run shows
#
# Numbers below are recomputed from the results above on every run, so this section
# cannot drift out of date with the figures. Three questions, in the order the project
# asks them.
#
# 1. Is the storyline event actually unprecedented? That justifies the framing.
# Compared against 35 years of the same statistic, for rainfall (forcing) and runoff
# (response).
#
# 2. Does restoration reduce the flood response? The central NBS question. Negative
# changes in peak runoff mean the restored cover damps the event. Section 7b
# established this as land cover acting during the run rather than a spin-up head
# start, so the reduction reads at face value.
#
# 3. Through what mechanism? Improved infiltration and storage would predict antecedent
# soil moisture up, surface runoff down. But note section 7b: the antecedent-moisture
# number below nets land cover raising it against the drier restored spin-up lowering
# it, so it understates the land-cover effect. Use the `land_cover` column of
# `outputs/tables/dump_decomposition.csv` instead.

# %%
def summarise_scenario(sid):
    """One row of headline results for a scenario, at the narrow window."""
    # The three sources every headline number is drawn from: this scenario's event
    # metrics, its own historical distribution, and the baseline to compare against.
    event = scenario_metrics(sid, narrow)
    historical_peaks = historical_runoff_max1day[labels[sid]]
    baseline = scenario_metrics(baseline_id, narrow)

    absolute_change, percent_change = metrics.compare_to_baseline(
        event["max_1day_runoff"], baseline["max_1day_runoff"])

    return {
        "storyline max 1-day runoff (mm/day)": event["max_1day_runoff"],
        "storyline max 3-day runoff (mm/day)": event["max_3day_runoff"],
        "event-total runoff (mm)": event["event_total_runoff_mm"],
        "runoff peak lag (days)": event["runoff_peak_lag_days"],
        "antecedent soil moisture (mm)": event["antecedent_soil_moisture_mm"],
        "mean catchment ET (mm/day)": float(catchment[sid]["et"].mean()),
        "vs degraded: change in peak runoff (mm/day)": absolute_change,
        "vs degraded: change in peak runoff (%)": percent_change,
        "historical median annual peak runoff (mm/day)":
            float(historical_peaks.median()),
        "storyline / historical median": (
            event["max_1day_runoff"] / float(historical_peaks.median())),
        "historical years reaching the storyline peak":
            int((historical_peaks.values >= event["max_1day_runoff"]).sum()),
    }


# One column per scenario, one row per headline number.
findings = pd.DataFrame({labels[sid]: summarise_scenario(sid) for sid in catchments}).T
findings.to_csv(tabdir / "headline_findings.csv")

# Question 1: how the event's rainfall compares with the 35-year record.
print(f"Rainfall — storyline peak day {storyline_peak_rain:.1f} mm/day vs a "
      f"historical annual-maximum median of "
      f"{float(historical_peak_rain.median()):.1f} mm/day.")
print(f"           {exceeded} of {historical_peak_rain.sizes['year']} observed "
      f"years reach it.\n")

# Question 2: whether each restored cover lowers the peak runoff response.
for sid in catchments:
    if sid == baseline_id:
        continue
    change = metrics.compare_to_baseline(
        scenario_metrics(sid, narrow)["max_1day_runoff"],
        scenario_metrics(baseline_id, narrow)["max_1day_runoff"])
    print(f"Runoff   — {labels[sid]}: peak 1-day runoff changes by "
          f"{float(change[0]):+.2f} mm/day ({float(change[1]):+.1f}%) "
          f"relative to the degraded baseline.")

findings.T

# %% [markdown]
# ## 12. (bonus) interactive exploration
# hvplot is a convenience for poking at things in the notebook. Guarded, so the
# headless script never depends on it.

# %%
# Doubly guarded: only inside Jupyter (INTERACTIVE), and only if hvplot imports
# cleanly. Matplotlib is the deliverable, so nothing here may affect the outputs.
if INTERACTIVE:
    try:
        import hvplot.xarray  # noqa: F401
        display(catchment[baseline_id]["precip"].hvplot(
            x="days_from_t0", title="Catchment rainfall (degraded)"))
    except Exception as exc:  # bonus only — never let it break execution
        print("hvplot preview skipped:", exc)

# %%
# Release the dask workers, then report where the artefacts landed. Figures and
# tables are always written to disk, so the headless run produces the same output
# as the interactive one.
if client is not None:
    client.close()
print("done — figures in", figdir)
print("       tables  in", tabdir)
