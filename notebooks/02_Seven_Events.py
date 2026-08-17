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
# # Seven events: land cover and flood response in the Morondava catchment
#
# JULES forced with seven extreme-rainfall storylines, three land covers, against a
# 1980-2014 observation-forced record.
#
# Storyline source: flood catalogue from GloFAS discharge (LISFLOOD driven by SEAS5),
# 1993-2016 seasonal forecasts pooled under the UNSEEN method. February discharge at a
# river cell near Morondava in subbasin SB6, peak-over-threshold sampled, GPD-fitted return periods.
# Seven picked from the 100-year-and-rarer sub-catalogue for intensity AND
# phenomenological variety: one intense cyclone, two upstream-driven, two
# downstream-driven, two double-peaked. Return periods 143 to 2679 years.
#
# Questions:
#
# 1. Are these events outside the observed record?
# 2. Does restoring land cover reduce the flood response, by how much, and everywhere?
# 3. What is the physical route, and does the benefit survive the largest events?
#
# Two scales: per sub-basin (nine HydroBASINS) and over their union, so an effect can
# be located, not only totalled. Sub-basin mean elevation 13 to 277 m, the explanatory
# axis in 7c.
#
# One metric: max 1-day catchment runoff, window -10 to +20 days from the rainfall
# peak. 
#
# > Caveats:
# >
# > 1. Three land covers, not the five designed for. Both misguided-afforestation runs
# >    are undelivered, so nothing here tests whether badly chosen restoration makes
# >    flooding worse. 
# > 2. Catalogue return periods are GloFAS discharge return periods at one river cell,
# >    not of the runoff measured here. Te events may be less unprecedented in terms of rainfall or runoff than the discharge they were selected based upon. 


# %%
# --- imports + headless-safe plotting ---------------------------------------
# Force a non-interactive matplotlib backend ONLY when run as a plain script
# (`python 02_Seven_Events.py`), so the paired .py runs headless on a cluster.
# Inside Jupyter the inline backend is kept, so figures still show.

import matplotlib

try:
    get_ipython()          # defined only inside IPython / Jupyter
    INTERACTIVE = True
except NameError:
    matplotlib.use("Agg")
    INTERACTIVE = False

# Section 9 draws two figures per surface type, and section 5 one per storyline, so
# well over matplotlib's default 20-open-figure warning threshold. The figures are
# small and we want them all left open so Jupyter renders each one, so silence the
# warning rather than closing them.
matplotlib.rcParams["figure.max_open_warning"] = 0

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from src.io import (load_config, load_map_boundaries, analysis_boundary_name,
                    available_scenarios, available_storylines,
                    load_subcatchments, select_subcatchments,
                    open_elevation, elevation_available,
                    open_scenario, open_historical, clip_to_morondava,
                    open_land_cover_map, load_land_cover_classes,
                    land_cover_available, model_domain_extent, raster_extent,
                    filename_slug, available_dump_sensitivity_runs,
                    open_dump_sensitivity)
from src.events import add_days_from_t0, find_rainfall_peak, select_window
from src import metrics, plotting

# %% [markdown]
# ## 1. Configuration
#
# `config.yaml` is the single source of truth. `load_config` resolves paths and
# validates: exactly one baseline, every delivered file present, windows sane.
#
# A run is a (land cover, event) pair, so filenames sit under each storyline's `runs`
# block, not on the scenario. Anything marked `available: false` is experiment design,
# not on disk: listed and skipped, never deleted.

# %%
# Read and validate the config, then pull out the settings used repeatedly below.
# `available_storylines` returns the catalogue events that are on disk, so every grid
# and table below sizes itself from the delivery rather than from a hardcoded seven.
cfg = load_config()
storylines = available_storylines(cfg)
narrow = cfg["windows"]["narrow"]

# Output folders, created if this is a first run.
figdir = cfg["paths"]["outputs_figures_abs"] / cfg["paths"]["seven_events_subdir"]
tabdir = cfg["paths"]["outputs_tables_abs"] / cfg["paths"]["seven_events_subdir"]
figdir.mkdir(parents=True, exist_ok=True)
tabdir.mkdir(parents=True, exist_ok=True)

# Iterate over what has been DELIVERED, not over the full experiment design.
# `labels` maps id -> display name for both axes of the experiment; `pending` is the
# undelivered remainder, reported once so nothing looks silently missing.
scenarios = available_scenarios(cfg)
baseline_id = next(s["id"] for s in scenarios if s["is_baseline"])
labels = {s["id"]: s["label"] for s in scenarios}

# Figure styling, from config so a colour or a resolution is a YAML edit. One colour
# and one marker per LAND COVER, fixed here and passed to every figure below, so a
# land cover reads the same on all of them. Assigning colours per figure instead lets
# the same cover pick up a different colour on a figure that draws only two of them.
plotting.set_figure_dpi(cfg["plotting"].get("figure_dpi"))
scenario_colour = plotting.series_colours(list(labels.values()),
                                          cfg["plotting"]["category_colours"])
scenario_marker = plotting.series_markers(list(labels.values()),
                                          cfg["plotting"]["series_markers"])

pending_scenarios = [s["label"] for s in cfg["scenarios"] if not s.get("available", True)]
pending_storylines = [s["label"] for s in cfg["storylines"]
                      if not s.get("available", True)]

print(f"storylines in hand ({len(storylines)}):",
      ", ".join(f"{s['id']} (t0 {s['t0']})" for s in storylines))
print(f"land covers in hand ({len(scenarios)}):", ", ".join(labels.values()),
      f"| baseline = {baseline_id}")
print(f"event window: narrow {narrow} days from t0; metric: max 1-day runoff")
if pending_storylines:
    print(f"awaiting delivery, storylines ({len(pending_storylines)}):",
          ", ".join(pending_storylines))
if pending_scenarios:
    print(f"awaiting delivery, land covers ({len(pending_scenarios)}):",
          ", ".join(pending_scenarios))

# %% [markdown]
# ### A small dask cluster
# 21 event files plus three 35-year historical runs at 1.4 GB each, so everything opens
# lazily and chunked. `processes=False` keeps it in-process, the simplest headless-safe
# choice. Swap for a `LocalCluster` when the ensemble grows.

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
# Catchment is the analysis unit because it is a drainage area, so a total over it
# means something hydrologically. ADM2 district is political and for orientation only.
#
# Sub-basins are map outline and analysis unit both, and need a different aggregation
# rule from the whole catchment (section 3).
#
# Sub-basins ordered by mean elevation throughout, coast to interior, so every 9-panel
# grid reads left to right as a topographic gradient. `SB7` lowest at 13 m, `SB4`
# highest at 277 m.
#
# `boundaries.subcatchment_selection` in `config.yaml` chooses which sub-basins the
# per-basin figures and tables report. `all` is every one of them; a list, e.g.
# `[SB4, SB6, SB9]`, narrows the view. It never moves a whole-catchment number: the
# union is aggregated from the dissolved catchment polygon, not from the selected
# rows, so the headline table reads the same either way.

# %%
# Load every boundary layer, then the sub-basins separately: `load_map_boundaries`
# dissolves the analysis layer, and dissolving drops the HydroBASINS attributes, so
# `load_subcatchments` is the only route to per-basin area and elevation.
boundaries = load_map_boundaries(cfg)
analysis_layer = analysis_boundary_name(cfg)
map_layers = cfg["map_layers"]
clip_method = cfg["boundaries"]["subcatchment_clip_method"]

# Elevation is optional: it is fetched once by scripts/fetch_elevation.py and written
# into git-ignored data/derived/. Without it the sub-basins still load (ordered by id
# instead) and only the thematic map and section 7c are skipped.
HAS_ELEVATION = elevation_available(cfg)
elevation = open_elevation(cfg["elevation"]["path"]) if HAS_ELEVATION else None

# Two frames, deliberately. `subcatchments_all` is every basin in the shapefile and
# describes the catchment: total area, the thematic map, and the parts-sum-to-whole
# check in section 3. `subcatchments` is what `boundaries.subcatchment_selection`
# asks the per-basin analysis to report, so the 9-panel grids and the per-basin
# tables shrink together when it is narrowed. Neither can move a whole-catchment
# number: those come from the dissolved catchment polygon, not from these rows.
subcatchments_all = load_subcatchments(cfg, elevation=elevation)
subcatchments = select_subcatchments(subcatchments_all, cfg)
subcatchment_names = list(subcatchments["subcatchment"])

print(f"analysis unit: {analysis_layer}, {len(subcatchments_all)} sub-basins, "
      f"{subcatchments_all['SUB_AREA'].sum():,.0f} km2 total")
if len(subcatchments) < len(subcatchments_all):
    print(f"per-basin analysis restricted to {len(subcatchments)} of "
          f"{len(subcatchments_all)} sub-basins: {', '.join(subcatchment_names)}")
    print("  whole-catchment numbers still cover all "
          f"{len(subcatchments_all)}")
if HAS_ELEVATION:
    print(f"elevation: {cfg['elevation']['source']}")
    print(subcatchments_all[["subcatchment", "PFAF_ID", "SUB_AREA",
                             "mean_elevation_m"]].round(1).to_string(index=False))
else:
    print("elevation raster not found, so the thematic map and section 7c are skipped.")
    print("  uv run python scripts/fetch_elevation.py")
    print("  (needs network once, ~40 MB; see the README)")

# %%
# The thematic map: elevation under every boundary layer, sub-basins labelled. This is
# where a reader learns the line convention used on every map below (coastline grey,
# district dashed magenta, sub-basins thin blue, catchment thick blue) and where the
# sub-basin codes used in every grid are located on the ground.
if HAS_ELEVATION:
    fig_thematic = plotting.plot_thematic_map(
        elevation, boundaries, subcatchments=subcatchments_all,
        ocean_colour="#" + cfg["land_cover"]["ocean_colour"],
        save_path=figdir / "00_thematic_elevation.png",
        title="Morondava catchment: elevation, sub-basins and boundaries",
    )
else:
    print("thematic elevation map skipped: no data/derived/elevation.tif")

# %% [markdown]
# ## 3. Load the delivered scenarios and storylines, convert units, clip
#
# `open_scenario(cfg, scenario_id, storyline_id)`: hydrology variable names, fluxes to
# mm/day (soil-moisture states stay mm), ET derived from latent heat, `-1e+10`
# ancillary sentinel masked, end-of-period time stamps fixed. Both ids required, one
# file per land cover per event.
#
# ### Assigning cells to basins, and why not by cell centre
#
# Cell centres cannot produce a nine-basin breakdown at all. Grid 0.25 degrees, ~765
# km2 per cell; sub-basins 165 to 6,605 km2. Two of nine hold no cell centre, a third
# holds one.
#
# Footprint intersection is no better: three whole cells (~2,300 km2) for the 165 km2
# basin, and neighbouring basins each counting the same cell at full weight.
#
# So: clip and weight. Clip keeps every cell touching the catchment
# (51 cells); each is weighted by the FRACTION of its footprint inside the basin, times
# cos(latitude), times the land mask. A cell straddling two basins contributes to both
# in proportion. Every basin draws on 3 to 20 cells, fully covered by land cells.
#
# The nine weight fields sum to the union

# %%
# Two nested dicts, keyed storyline -> scenario:
#   `domains`    -> the full delivered 12 x 16 box, unclipped. MAPS ONLY.
#   `catchments` -> the same data clipped to the catchment. EVERY METRIC AND SCALAR.
# `add_days_from_t0` is applied to both, because the clip is a spatial operation and
# carries no event-relative time of its own.
domains, catchments = {}, {}
for storyline in storylines:
    sid_storyline, t0 = storyline["id"], storyline["t0"]
    domains[sid_storyline], catchments[sid_storyline] = {}, {}
    for scenario in scenarios:
        sid = scenario["id"]
        dataset = add_days_from_t0(open_scenario(cfg, sid, sid_storyline), t0)
        domains[sid_storyline][sid] = dataset
        clipped = clip_to_morondava(dataset, boundaries[analysis_layer],
                                    method=clip_method)
        catchments[sid_storyline][sid] = add_days_from_t0(clipped, t0)

print(f"loaded {len(storylines)} storylines x {len(scenarios)} land covers = "
      f"{len(storylines) * len(scenarios)} runs")

# %%
# Build the weights ONCE and reuse them everywhere. They depend only on the grid and
# the polygons, not on the data, and computing the cell-polygon overlaps is the
# expensive part. The reference field is any 2-D slice: only its geometry and its NaN
# pattern (ocean, outside-clip) are read.
reference_field = catchments[storylines[0]["id"]][baseline_id]["runoff"].isel(time=0)
# All nine first, so the parts-sum-to-whole property below holds over the whole
# catchment whatever `subcatchment_selection` says, then the reported subset. Selected
# BY NAME, not by position: a selection can drop basins from anywhere in the elevation
# order, and positional indexing would then quietly line values up with the wrong basin.
basin_weights_all = metrics.subcatchment_weights(reference_field, subcatchments_all)
basin_weights = basin_weights_all.sel(subcatchment=subcatchment_names)

# The union under the SAME weighting, so a "whole catchment" number is the aggregate of
# the sub-basin numbers rather than a differently-defined quantity. One row, so the
# `subcatchment` dim is squeezed away by `union_mean` below.
union_gdf = boundaries[analysis_layer].assign(subcatchment=["Whole catchment"])
union_weights = metrics.subcatchment_weights(reference_field, union_gdf)


def union_mean(da):
    """Catchment-wide mean under the sub-basin weighting, as a plain time series."""
    return metrics.subcatchment_mean(da, union_weights).squeeze("subcatchment",
                                                                drop=True)


print("cells contributing per sub-basin:",
      dict(zip(subcatchment_names,
               (basin_weights > 0).sum(("y", "x")).values.tolist())))

# How much does the aggregation rule matter? Compute the whole-catchment peak both
# ways on one storyline, so the sensitivity is measured rather than asserted. The
# alternative rule (whole cells selected by centre) is a legitimate choice at catchment
# scale; it is only at sub-basin scale that it breaks down.
reference_runoff = catchments[storylines[0]["id"]][baseline_id]["runoff"]
fractional_peak = float(metrics.max_1day(union_mean(reference_runoff), narrow))
whole_cell_peak = float(metrics.max_1day(
    metrics.catchment_mean(clip_to_morondava(
        domains[storylines[0]["id"]][baseline_id]["runoff"],
        boundaries[analysis_layer], method=cfg["boundaries"]["clip_method"])), narrow))
print(f"\naggregation sensitivity, {storylines[0]['id']} {baseline_id}, max 1-day runoff:")
print(f"  fractional-area weights (used here): {fractional_peak:.2f} mm/day")
print(f"  whole cells selected by centre     : {whole_cell_peak:.2f} mm/day")
print(f"  difference: {100 * (fractional_peak / whole_cell_peak - 1):+.1f}%")

# %% [markdown]
# ## 4. Confirm the rainfall peak
#
# t0 is the rainfall-forcing peak not discharge or runoff peak. 
#
# The catalogue's "Event Date" is a different quantity, the GloFAS discharge peak at a
# river cell: routed, downstream, from a different model. They should not be identical.
#
# Five of seven lead by 0 or 1 day, as a small flashy catchment should. Double-peaked
# F and G lead by 11 and 7 days, because the largest rainfall drives what the catalogue
# calls the secondary discharge peak, while the main peak follows a later, smaller
# burst on ground the first already wet. Both catalogue dates still fall inside the
# window, so nothing is cut off; the table checks that.
#
# The peak is found WITHIN the catchment, never by a global argmax over the delivered
# domain, which could lock onto an unrelated offshore storm in the same season.
#
# And it is the CATCHMENT-MEAN peak day, not the day one cell was wettest. That matters
# on event G: wettest cell 2004-01-06, wettest catchment-wide day 2004-02-27, seven
# weeks later. Anchoring on the cell would centre the analysis on a January storm 59
# days from the flood the event was chosen for. The catchment mean is also what the
# headline metric is built from, so forcing and response share a footprint.


# %%
# Per storyline: recompute the rainfall peak from the delivered forcing and check it
# against the t0 written in the config, then against the catalogue's discharge date.
#
# t0 is the CATCHMENT-MEAN peak day, not the peak-cell day. The two agree on six of
# the seven events, but on G the wettest single cell falls on 2004-01-06 (90.1 mm/day
# in one cell, 42.4 catchment mean) while the wettest catchment-wide day is 2004-02-27
# (61.6 peak cell, 45.6 mean). Anchoring on the cell would centre the window on a
# January storm 59 days from the flood this event was selected for. The catchment mean
# is also the quantity the headline metric is built from, so the two agree by
# construction rather than by luck.
rows = []
for storyline in storylines:
    sid_storyline = storyline["id"]
    precip = catchments[sid_storyline][baseline_id]["precip"]
    peak_date, catchment_mean_value = find_rainfall_peak(precip, reduce="mean")
    # The wettest cell ON THAT DAY, as context for how concentrated the storm was.
    # Not a second definition of t0.
    peak_cell_value = float(precip.sel(time=str(peak_date)).max())
    catalogue_date = storyline.get("catalogue_peak_date")
    lead_days = (catalogue_date - peak_date).days if catalogue_date else np.nan
    rows.append({
        "storyline": sid_storyline,
        "return_period_yrs": storyline.get("return_period_years"),
        "config t0": storyline["t0"],
        "on-grid rainfall peak": peak_date,
        "t0 matches": peak_date == storyline["t0"],
        "catchment-mean peak (mm/day)": round(catchment_mean_value, 1),
        "peak cell that day (mm/day)": round(peak_cell_value, 1),
        "catalogue discharge peak": catalogue_date,
        "rainfall leads by (days)": lead_days,
        # The window is set from the RAINFALL peak, so on a double-peaked event the
        # catalogue's discharge peak could in principle fall outside it, silently
        # excluding the flood the event was selected for. Check, do not assume.
        "discharge peak in window": bool(narrow[0] <= lead_days <= narrow[1]),
    })

rainfall_check = pd.DataFrame(rows)
rainfall_check.to_csv(tabdir / "storyline_rainfall_check.csv", index=False)

if rainfall_check["t0 matches"].all():
    print(f"all {len(rainfall_check)} config t0 values are the on-grid rainfall peak")
else:
    print("MISMATCH: config t0 is not the on-grid rainfall peak for "
          f"{list(rainfall_check.loc[~rainfall_check['t0 matches'], 'storyline'])}")

if rainfall_check["discharge peak in window"].all():
    print(f"the catalogue discharge peak falls inside the {narrow} window for all of them")
else:
    print("OUTSIDE THE WINDOW: "
          f"{list(rainfall_check.loc[~rainfall_check['discharge peak in window'], 'storyline'])}")

lead = rainfall_check["rainfall leads by (days)"]
print(f"rainfall leads the discharge peak by {lead.min()} to {lead.max()} days "
      f"(median {lead.median():.0f}); the long leads are the double-peaked events")
rainfall_check

# %% [markdown]
# ## 5. Event time series
#
# We produce figures for the union of all subbasins and per subbasin
#
# 5a is one figure per storyline over the union of the nine sub-basins. Area-weighted
# (fractional cell-in-basin, cos-latitude), land-only spatial mean, plotted against
# `days_from_t0` so land covers align on the rainfall peak and events stay comparable
# despite falling in different years.
#
# 5b splits the same four variables by sub-basin: one figure per variable per
# storyline, nine panels, one line per land cover. 
#
# Rainfall is identical across land covers by construction, sharing
# one forcing. Any separation in the runoff panel is the land cover.

# %%
# Catchment-mean series per storyline and scenario, for the variables the event
# narrative uses. Kept as a dict rather than one big Dataset because sections 6, 7, 11
# and 12 all index it by (storyline, scenario, variable).
CATCHMENT_VARS = ["precip", "runoff", "surf_runoff", "subsurf_runoff",
                  "sat_excess_runoff", "et", "soil_moisture"]
catchment = {
    sid_storyline: {
        sid: {var: union_mean(clipped[var]) for var in CATCHMENT_VARS}
        for sid, clipped in per_storyline.items()
    }
    for sid_storyline, per_storyline in catchments.items()
}

# The four variables the event narrative is told with, defined once and used by both
# families below, so the union figure and the sub-basin figures cannot drift apart.
PANEL_VARS = [("Rainfall", "precip"), ("Runoff", "runoff"),
              ("Soil moisture", "soil_moisture"), ("ET", "et")]
BASIN_VARS = [var for _, var in PANEL_VARS]

# The same series per SUB-BASIN: `basin_series[storyline][scenario][var]` is a
# (time, subcatchment) array. Built once here and reused by sections 6, 10 and 13, so a
# per-basin number cannot come from two different aggregations. Computed eagerly
# because those sections each touch it several times and a lazy graph would be rebuilt
# every time; the arrays are one run's days by a handful of basins, so this is small.
basin_series = {
    sid_storyline: {
        sid: {var: metrics.subcatchment_mean(clipped[var], basin_weights).compute()
              for var in BASIN_VARS}
        for sid, clipped in per_storyline.items()
    }
    for sid_storyline, per_storyline in catchments.items()
}

# %% [markdown]
# ### 5a. Whole catchment, all four variables on one figure

# %%
# One stacked-panel figure per storyline: same panels every time, so the events can be
# read against each other rather than each on its own terms.
event_series_figures = {}
for storyline in storylines:
    sid_storyline = storyline["id"]
    panels = [
        (var_label,
         {labels[sid]: catchment[sid_storyline][sid][var] for sid in labels})
        for var_label, var in PANEL_VARS
    ]
    event_series_figures[sid_storyline] = plotting.plot_event_timeseries(
        panels, colors=scenario_colour,
        save_path=figdir / f"01_event_timeseries_{sid_storyline}.png",
        title=f"{storyline['label']}: catchment response around t0 ({storyline['t0']})",
    )

print(f"wrote {len(event_series_figures)} event time-series figures to {figdir}")

# %% [markdown]
# ### 5b. By sub-basin, one variable per figure
#

# %%
# Variable outer, storyline inner, so the filenames sort by variable rather than
# interleaving four variables per event.
basin_series_figures = {}
for var_label, var in PANEL_VARS:
    for storyline in storylines:
        sid_storyline = storyline["id"]
        panels_by_basin = {
            basin: {labels[sid]: select_window(
                        basin_series[sid_storyline][sid][var].sel(subcatchment=basin),
                        narrow)
                    for sid in labels}
            for basin in subcatchment_names
        }
        units = basin_series[sid_storyline][baseline_id][var].attrs.get("units", "")
        key = (var, sid_storyline)
        basin_series_figures[key] = plotting.plot_subcatchment_timeseries_grid(
            panels_by_basin, colors=scenario_colour,
            ylabel=f"{var_label} [{units}]",
            save_path=(figdir / f"01b_event_timeseries_{filename_slug(var_label)}"
                                f"_{sid_storyline}.png"),
            title=f"{storyline['label']}: {var_label.lower()} by sub-basin",
        )

print(f"wrote {len(basin_series_figures)} sub-basin time-series figures "
      f"({len(PANEL_VARS)} variables x {len(storylines)} storylines) to {figdir}")

# %% [markdown]
# ## 6. Event metrics
#
# Max 1-day runoff is the headline, window -10 to +20 days from t0
#
# Two tables: union of the nine sub-basins, one row per storyline and land cover; then
# the same metrics per sub-basin, which is what locates the effect.
#
# t0 is fixed by rainfall, so wherever the runoff
# peak lands is what the model produced.

# %%
# Union metrics: one row per (storyline, land cover). `peak_timing_and_lag` needs a
# 1-D series, which is why lag appears here and not in the per-sub-basin table.
rows = []
for storyline in storylines:
    sid_storyline = storyline["id"]
    for sid in labels:
        series = catchment[sid_storyline][sid]
        rows.append({
            "storyline": storyline["label"],
            "scenario": labels[sid],
            "max_1day_runoff_mm_per_day": float(
                metrics.max_1day(series["runoff"], narrow)),
            "event_total_runoff_mm": float(
                metrics.event_total(series["runoff"], narrow)),
            "runoff_peak_lag_days": metrics.peak_timing_and_lag(
                series["runoff"], narrow)["lag_days"],
            "antecedent_soil_moisture_mm": float(
                metrics.antecedent_soil_moisture(series["soil_moisture"],
                                                 days_before=abs(narrow[0]))),
            # Mean over the whole run, not the window: ET is a background flux here,
            # included so the event water balance can be sanity-checked, not as an
            # event metric in its own right.
            "mean_et_mm_per_day": float(series["et"].mean("time")),
        })

metrics_union = (pd.DataFrame(rows)
                 .set_index(["storyline", "scenario"])
                 .round(3))
metrics_union.to_csv(tabdir / "metrics_union.csv")
metrics_union

# %%
# Per-sub-basin metrics: one row per (storyline, sub-basin, land cover). The reductions
# are vectorised over the `subcatchment` dim, so this is every basin for the price of
# one and the numbers cannot drift from the union's by using different code. The series
# come from `basin_series`, built once in section 5.
rows = []
for storyline in storylines:
    sid_storyline = storyline["id"]
    for sid in labels:
        series_by_basin = basin_series[sid_storyline][sid]
        max_1day = metrics.max_1day(series_by_basin["runoff"], narrow)
        event_totals = metrics.event_total(series_by_basin["runoff"], narrow)
        antecedent = metrics.antecedent_soil_moisture(series_by_basin["soil_moisture"],
                                                      days_before=abs(narrow[0]))
        # Rainfall repeats across the three land covers, which share one forcing. Kept
        # as a column anyway: sections 10, 11 and 13 all want per-basin rainfall, and a
        # column they can join to beats three more re-aggregations.
        max_1day_rain = metrics.max_1day(series_by_basin["precip"], narrow)
        for basin in subcatchment_names:
            rows.append({
                "storyline": storyline["label"],
                "subcatchment": basin,
                "scenario": labels[sid],
                "max_1day_runoff_mm_per_day": float(max_1day.sel(subcatchment=basin)),
                "max_1day_rainfall_mm_per_day": float(
                    max_1day_rain.sel(subcatchment=basin)),
                "event_total_runoff_mm": float(event_totals.sel(subcatchment=basin)),
                "antecedent_soil_moisture_mm": float(
                    antecedent.sel(subcatchment=basin)),
            })

metrics_subcatchment = (pd.DataFrame(rows)
                        .set_index(["storyline", "subcatchment", "scenario"])
                        .round(3))
metrics_subcatchment.to_csv(tabdir / "metrics_subcatchment.csv")
print(f"{len(metrics_subcatchment)} rows = {len(storylines)} storylines x "
      f"{len(subcatchment_names)} sub-basins x {len(labels)} land covers")
metrics_subcatchment.head(12)

# %% [markdown]
# ## 7. Change vs the degraded baseline
#
# Every scenario against `degraded` for the SAME storyline, absolute and percentage
# change. negative change in peak runoff means restoration damps the
# flood response
#
# ### 7a. By sub-basin
#
# One panel per (storyline, sub-basin). Rows share a y-axis, columns do not
#
# Sub-basins run left to right, lowest mean elevation to highest.

# %%
# Reshape the section 6 table into the nested dict the grid figure wants, then write
# the per-sub-basin comparison alongside it.
peak_by_basin = metrics_subcatchment["max_1day_runoff_mm_per_day"]
grid_values = {
    storyline["label"]: {
        basin: {labels[sid]: float(peak_by_basin[(storyline["label"], basin,
                                                  labels[sid])])
                for sid in labels}
        for basin in subcatchment_names
    }
    for storyline in storylines
}

fig_subcatchment_bars = plotting.plot_subcatchment_bar_grid(
    grid_values, colors=scenario_colour,
    save_path=figdir / "02_subcatchment_max1day_grid.png",
    title="Max 1-day runoff by storyline and sub-basin (sub-basins ordered by elevation)",
    ylabel="mm/day",
    baseline_label=labels[baseline_id],
)

# The same numbers as change against the baseline, which is what the tables report.
rows = []
for storyline in storylines:
    for basin in subcatchment_names:
        base_value = peak_by_basin[(storyline["label"], basin, labels[baseline_id])]
        for sid in labels:
            if sid == baseline_id:
                continue
            absolute, percent = metrics.compare_to_baseline(
                peak_by_basin[(storyline["label"], basin, labels[sid])], base_value)
            rows.append({
                "storyline": storyline["label"], "subcatchment": basin,
                "scenario": labels[sid], "baseline_mm_per_day": float(base_value),
                "absolute_mm_per_day": float(absolute), "percent": float(percent),
            })

comparison_subcatchment = pd.DataFrame(rows).round(3)
comparison_subcatchment.to_csv(tabdir / "comparison_subcatchment.csv", index=False)
print("median percentage change in max 1-day runoff, by land cover:")
print(comparison_subcatchment.groupby("scenario")["percent"].describe()
      [["min", "50%", "max"]].round(1).to_string())

# %% [markdown]
# ### 7b. Over the union of sub-basins
#
# Same analysis at catchment scale

# %%
# Union-scale comparison, from the section 6 table so the two cannot disagree.
peak_union = metrics_union["max_1day_runoff_mm_per_day"]
rows = []
for storyline in storylines:
    base_value = peak_union[(storyline["label"], labels[baseline_id])]
    for sid in labels:
        if sid == baseline_id:
            continue
        absolute, percent = metrics.compare_to_baseline(
            peak_union[(storyline["label"], labels[sid])], base_value)
        rows.append({
            "storyline": storyline["label"], "scenario": labels[sid],
            "baseline_mm_per_day": float(base_value),
            "absolute_mm_per_day": float(absolute), "percent": float(percent),
        })

comparison_union = pd.DataFrame(rows).round(3)
comparison_union.to_csv(tabdir / "comparison_union.csv", index=False)

# One "sub-basin" per storyline: the grid figure collapses to a single row of panels,
# which is exactly the union view, and reusing it keeps the two figures' bar colours,
# ordering and baseline outline identical.
fig_union_bars = plotting.plot_subcatchment_bar_grid(
    {"Whole catchment": {storyline["label"]:
                         {labels[sid]: float(peak_union[(storyline["label"],
                                                         labels[sid])])
                          for sid in labels}
                         for storyline in storylines}},
    colors=scenario_colour,
    save_path=figdir / "02b_union_max1day_bars.png",
    title="Max 1-day runoff over the whole catchment, by storyline",
    ylabel="mm/day",
    baseline_label=labels[baseline_id],
)
comparison_union

# %% [markdown]
# ### 7c. Does the effect have a topographic signature?
#
# Percentage change in max 1-day runoff against sub-basin mean elevation
#
# Read against the thematic map in section 2: low sub-basins are the coastal plain,
# high ones the eastern edge where the escarpment begins.

# %%
# One point per sub-basin per storyline, for the fully restored cover.
if HAS_ELEVATION:
    elevation_series = {}
    for storyline in storylines:
        subset = comparison_subcatchment[
            (comparison_subcatchment["storyline"] == storyline["label"])
            & (comparison_subcatchment["scenario"] == labels["restored"])
        ].set_index("subcatchment").loc[subcatchment_names]
        elevation_series[storyline["label"]] = (
            subcatchments["mean_elevation_m"].values, subset["percent"].values)

    # Seven storylines need seven colours AND seven marker shapes: the points of
    # different events land close together on the same few basins, and hue alone does
    # not separate them there.
    fig_elevation = plotting.plot_change_scatter(
        elevation_series,
        colors=cfg["plotting"]["category_colours"],
        markers=cfg["plotting"]["series_markers"],
        save_path=figdir / "02c_change_vs_elevation.png",
        title=f"Change in max 1-day runoff vs sub-basin elevation ({labels['restored']})",
        xlabel="Elevation, sub-basin mean (m)",
        ylabel="change vs degraded (%)",
        annotate=subcatchment_names,
    )

    # Rank correlation, not linear: the question is whether the ordering is consistent,
    # and Spearman does not assume the relationship is a straight line. Skipped rather
    # than reported as NaN when the selection leaves too few basins to rank: three is
    # the fewest that can carry an ordering at all.
    from scipy.stats import spearmanr
    if len(subcatchment_names) < 3:
        elevation_correlation = None
        print(f"elevation correlation skipped: {len(subcatchment_names)} sub-basin(s) "
              "selected, too few to rank")
    else:
        rows = []
        for storyline_label, (elevations, percents) in elevation_series.items():
            correlation, p_value = spearmanr(elevations, percents)
            rows.append({"storyline": storyline_label,
                         "spearman_rho": round(float(correlation), 3),
                         "p_value": round(float(p_value), 3)})
        elevation_correlation = pd.DataFrame(rows)
        elevation_correlation.to_csv(tabdir / "change_vs_elevation.csv", index=False)
        print("Spearman rank correlation, sub-basin elevation vs percentage change:")
        print(elevation_correlation.to_string(index=False))
else:
    elevation_correlation = None
    print("elevation analysis skipped: no data/derived/elevation.tif")

# %% [markdown]
# ## 8. Spatial change maps
#
# ### 8a. One panel per storyline
#
# Grid-cell peak 1-day runoff, each scenario minus degraded, diverging scale centred on
# zero and SHARED across panels. 

# %%
# Per non-baseline scenario, a grid of (scenario minus degraded) over the storylines.
model_extent = model_domain_extent(domains[storylines[0]["id"]][baseline_id])
change_map_figures = {}
for sid in labels:
    if sid == baseline_id:
        continue
    fields = {}
    for storyline in storylines:
        sid_storyline = storyline["id"]
        baseline_field = metrics.max_1day(
            domains[sid_storyline][baseline_id]["runoff"], narrow)
        scenario_field = metrics.max_1day(
            domains[sid_storyline][sid]["runoff"], narrow)
        absolute, _ = metrics.compare_to_baseline(scenario_field, baseline_field)
        fields[storyline["label"]] = absolute
    change_map_figures[sid] = plotting.plot_storyline_map_grid(
        fields, boundaries, map_layers=map_layers, extent=model_extent,
        cmap=cfg["plotting"]["cmap_diverging"],
        save_path=figdir / f"03_change_{sid}_grid.png",
        title=f"Max 1-day runoff: {labels[sid]} minus {labels[baseline_id]}",
        units="mm/day",
    )

print(f"wrote {len(change_map_figures)} spatial change grids to {figdir}")

# %% [markdown]
# ### 8b. The landscape each scenario represents
#
# Orientation figure. One panel per scenario showing that scenario's own land cover,
# UNLCCS classes from `data/landcover_arcgis.gdb`, framed on the modelled domain with
# catchment, sub-basins, district and coastline over it.
#
# Land cover varies between scenarios but not between storylines, so one figure serves
# all seven events.
#
# Two views. The first frames on the modelled domain, which is what the runs saw. The
# second covers the whole mapped region, southern and eastern Africa plus Madagascar,
# because the restoration design is regional and the modelled domain is a small window
# onto it. 


# %%
# Both figures share one load of the rasters and one class table.
if land_cover_available(cfg, baseline_id):
    land_cover_by_scenario = {
        labels[sid]: open_land_cover_map(cfg["land_cover"]["map_paths"][sid])
        for sid in labels if sid in cfg["land_cover"]["map_paths"]
    }
    land_cover_classes = load_land_cover_classes(
        cfg["land_cover"]["class_table_path"])

    fig_land_cover = plotting.plot_land_cover_by_scenario(
        land_cover_by_scenario, land_cover_classes,
        boundaries, map_layers=map_layers, extent=model_extent,
        ocean_color="#" + cfg["land_cover"]["ocean_colour"],
        save_path=figdir / "09_land_cover_by_scenario.png",
        title="Morondava: land cover by scenario, over the modelled domain",
    )

    # The same three covers over the whole mapped region. The view comes from the
    # raster itself (`io.raster_extent`), not from a configured extent, so widening
    # the export widens the figure and the two cannot disagree. Skipped, with a note,
    # if only the Madagascar exports are present: the regional files come from the
    # same script but were added later.
    regional_paths = cfg["land_cover"].get("regional_map_paths", {})
    regional_by_scenario = {
        labels[sid]: open_land_cover_map(regional_paths[sid])
        for sid in labels
        if sid in regional_paths and Path(regional_paths[sid]).is_file()
    }
    if regional_by_scenario:
        # Taller panels and a third legend column: the region is 31 degrees of
        # latitude against the modelled domain's 4, and carries more classes.
        fig_land_cover_regional = plotting.plot_land_cover_by_scenario(
            regional_by_scenario, land_cover_classes,
            boundaries, map_layers=map_layers,
            extent=raster_extent(next(iter(regional_by_scenario.values()))),
            ocean_color="#" + cfg["land_cover"]["ocean_colour"],
            panel_height=7.0, legend_ncol=3,
            save_path=figdir / "09b_land_cover_regional.png",
            title="Land cover by scenario, southern and eastern Africa",
        )
    else:
        print("regional land-cover figure skipped: "
              "data/derived/land_cover_*_regional.tif not found")
        print("  re-run scripts/export_land_cover.py with a GDAL >= 3.7")
else:
    print("Land-cover figure skipped: data/derived/land_cover_*.tif not found.")
    print("  uv run python scripts/export_land_cover.py")
    print("  (needs an external GDAL >= 3.7; nothing else in this notebook depends "
          "on it)")
    print("See the README, 'Optional: land-cover figure'.")

# %% [markdown]
# ## 9. Land cover / PFT fractions
#
# Each run's land cover is baked into its output as `frac`, 13 surface types. Map every
# type's fraction per scenario, so the differences driving the storyline comparison are
# visible. 
#
# One figure per surface type: `05_pft_fractions_<type>.png`, plus the difference
# against degraded, `05b_pft_change_<type>.png`.
#
# Land cover is an ancillary input, so for a given scenario it should be identical in
# every storyline: only the weather differs. One storyline's `frac` therefore describes
# all of them. 
#
# All 13 types are drawn, including absent ones. Two (needleleaf deciduous tree,
# snow / ice) are zero across the whole domain in every scenario and come out blank. 

# %%
# Read `frac` directly rather than through open_scenario: it is an ancillary input, not
# in the `variables` block, and it carries a `type` dimension the hydrology names do
# not. Time index 0 because it is constant through the run.
SURFACE_TYPES = [s["label"] for s in cfg["surface_types"]]
frac_storyline = storylines[0]
frac_all_types = {}
for scenario in scenarios:
    raw = xr.open_dataset(frac_storyline["run_paths"][scenario["id"]])
    frac_all_types[scenario["label"]] = raw["frac"].isel(time=0)

# Confirm the land cover really is storyline-invariant, against every other event.
largest_frac_difference = 0.0
for storyline in storylines[1:]:
    for scenario in scenarios:
        other = xr.open_dataset(storyline["run_paths"][scenario["id"]])["frac"].isel(time=0)
        difference = float(np.nanmax(np.abs(
            other.values - frac_all_types[scenario["label"]].values)))
        largest_frac_difference = max(largest_frac_difference, difference)

if largest_frac_difference == 0.0:
    print(f"surface-type fractions are bit-identical across all {len(storylines)} "
          f"storylines; maps below are read from {frac_storyline['id']}")
else:
    print(f"WARNING: `frac` DIFFERS between storylines by up to "
          f"{largest_frac_difference:.4f}. The land cover was supposed to be the same "
          f"in every event, so the scenario comparison is not clean. Investigate "
          f"before using any result in this notebook.")

# %% [markdown]
# ### 9b. The same fractions, differenced against degraded
#
# Absolute maps share a 0-1 scale, so a few percent of extra tree cover is hard to see.
# Differencing puts the change on a symmetric scale: brown loses that surface type,
# green gains it. 
#
# This is the land-cover forcing behind every runoff difference in sections 7 and 8.


# %%
# One loop, both figure families. `filename_slug` gives each surface type a filename a
# hydrologist can find by the name they would use for it.
for type_index, surface_type in enumerate(SURFACE_TYPES):
    slug = filename_slug(surface_type)
    frac_fields = {label: frac[type_index]
                   for label, frac in frac_all_types.items()}
    fig_pft = plotting.plot_pft_fraction_maps(
        frac_fields, boundaries, map_layers=map_layers,
        save_path=figdir / f"05_pft_fractions_{slug}.png",
        title=f"{surface_type} fraction by scenario",
    )
    frac_change = {label: field - frac_fields[labels[baseline_id]]
                   for label, field in frac_fields.items()
                   if label != labels[baseline_id]}
    if frac_change:
        fig_pft_change = plotting.plot_pft_fraction_change_maps(
            frac_change, boundaries, map_layers=map_layers,
            save_path=figdir / f"05b_pft_change_{slug}.png",
            title=f"{surface_type} fraction: scenario minus {labels[baseline_id]}",
        )

print(f"wrote PFT maps for {len(SURFACE_TYPES)} surface types to {figdir}")

# %% [markdown]
# ## 10. Historical context: 1980-2014, observation-forced
#
# Historical runs forced by E2O (eartH2Observe) rather than a SEAS5.1 forecast.
#
# Daily runs for all three land covers, 12,784 records, 1980-01-01 to 2014-12-31, so
# the comparison is like-for-like: `metrics.annual_maximum` calculate the max values on a daily series observed over a year, and is
# compared to `max_1day` in the SEAS5.1 forecasts driven data.


# %%
# Historical series per land cover, at both scales. This is the heaviest cell in the
# notebook: three 1.4 GB files, reduced to nine basins plus the union.
HISTORICAL_VARS = ["precip", "runoff"]
historical_union, historical_basins = {}, {}
for scenario in scenarios:
    sid = scenario["id"]
    clipped = clip_to_morondava(
        open_historical(cfg, scenario_id=sid, resolution="daily"),
        boundaries[analysis_layer], method=clip_method)
    historical_union[sid] = {var: union_mean(clipped[var]).compute()
                             for var in HISTORICAL_VARS}
    historical_basins[sid] = {
        var: metrics.subcatchment_mean(clipped[var], basin_weights).compute()
        for var in HISTORICAL_VARS
    }

reference_series = historical_union[baseline_id]["runoff"]
print(f"historical: {reference_series.sizes['time']:,} records, "
      f"{str(reference_series['time'].values[0])[:10]} to "
      f"{str(reference_series['time'].values[-1])[:10]}, "
      f"{metrics.infer_time_step(reference_series)}")
print(f"forcing: {cfg['historical']['forcing']}")

# %% [markdown]
# ### 10a. Rainfall, by sub-basin
#
# Annual maximum 1-day catchment rainfall, one box per sub-basin, each storyline's own
# peak as a point. Rainfall is identical across land covers because they share one
# forcing. This asks only how far outside the observed record the rainfall forcing sits.

# %%
# One box per panel (the shared forcing), one point per storyline. The storyline values
# come from the section 6 table rather than being re-aggregated here, so figure and
# table cannot disagree.
basin_rainfall = metrics_subcatchment["max_1day_rainfall_mm_per_day"]
rainfall_boxes, rainfall_points = {}, {}
for basin in subcatchment_names:
    annual_max = metrics.annual_maximum(
        historical_basins[baseline_id]["precip"].sel(subcatchment=basin))
    rainfall_boxes[basin] = {"1980-2014": annual_max.values}
    rainfall_points[basin] = {
        storyline["label"]: {"1980-2014": float(basin_rainfall[
            (storyline["label"], basin, labels[baseline_id])])}
        for storyline in storylines
    }

fig_historical_rainfall = plotting.plot_subcatchment_historical_grid(
    rainfall_boxes, rainfall_points,
    colors=cfg["plotting"]["category_colours"],
    save_path=figdir / "04_historical_rainfall_subcatchments.png",
    title="Storyline rainfall vs the 1980-2014 record, by sub-basin",
    ylabel="max 1-day rainfall (mm/day)",
)

# %% [markdown]
# ### 10b. Runoff, by sub-basin
#
# Each land cover brings its own 35-year
# distribution, so the figure carries two readings at once:
#
# - Box against box within a panel: does restoration shift the climatology of annual
#   flood peaks, independently of any one storyline?
# - Point against its own box: how far outside its own 35-year record does each event
#   sit, under that cover?
#

# %%
# Three boxes per panel (one per land cover), one point per storyline per box.
runoff_boxes, runoff_points = {}, {}
for basin in subcatchment_names:
    runoff_boxes[basin] = {
        labels[sid]: metrics.annual_maximum(
            historical_basins[sid]["runoff"].sel(subcatchment=basin)).values
        for sid in labels
    }
    runoff_points[basin] = {
        storyline["label"]: {
            labels[sid]: float(peak_by_basin[(storyline["label"], basin, labels[sid])])
            for sid in labels
        }
        for storyline in storylines
    }

fig_historical_runoff = plotting.plot_subcatchment_historical_grid(
    runoff_boxes, runoff_points,
    colors=cfg["plotting"]["category_colours"],
    save_path=figdir / "04b_historical_runoff_subcatchments.png",
    title="Storyline runoff vs the 1980-2014 record, by sub-basin",
    ylabel="max 1-day runoff (mm/day)",
)

# %% [markdown]
# ### 10c. How unprecedented, per sub-basin
#
# The counts behind the boxes above: how many of the 35 years reach each storyline's
# value in each basin. Section 10d does the same at catchment scale, and section 11
# uses this table for the per-basin findings.

# %%
# Built from the annual-maximum sets the two figures above already drew, so a count
# cannot disagree with the box a reader compares it to.
rows = []
for basin in subcatchment_names:
    historical_rain_basin = rainfall_boxes[basin]["1980-2014"]
    for storyline in storylines:
        storyline_rain = float(basin_rainfall[
            (storyline["label"], basin, labels[baseline_id])])
        for sid in labels:
            historical_runoff_basin = runoff_boxes[basin][labels[sid]]
            storyline_runoff = float(peak_by_basin[
                (storyline["label"], basin, labels[sid])])
            rows.append({
                "storyline": storyline["label"],
                "subcatchment": basin,
                "scenario": labels[sid],
                "storyline_rainfall_mm_per_day": round(storyline_rain, 2),
                "rainfall_years_exceeding": int(
                    (historical_rain_basin >= storyline_rain).sum()),
                "storyline_runoff_mm_per_day": round(storyline_runoff, 2),
                "runoff_years_exceeding": int(
                    (historical_runoff_basin >= storyline_runoff).sum()),
                "historical_n_years": int(len(historical_runoff_basin)),
            })

historical_comparison_basins = pd.DataFrame(rows)
historical_comparison_basins.to_csv(
    tabdir / "storyline_vs_historical_subcatchment.csv", index=False)
print(f"{len(historical_comparison_basins)} rows = {len(storylines)} storylines x "
      f"{len(subcatchment_names)} sub-basins x {len(labels)} land covers")
historical_comparison_basins.head(12)

# %% [markdown]
# ### 10d. The same two comparisons over the whole catchment
#

# %%
# Union-scale versions of both panels, in one two-panel figure via the same grid
# function: "sub-basin" here is the variable rather than the place.
union_boxes = {
    "Rainfall": {"1980-2014": metrics.annual_maximum(
        historical_union[baseline_id]["precip"]).values},
    "Runoff": {labels[sid]: metrics.annual_maximum(
        historical_union[sid]["runoff"]).values for sid in labels},
}
union_points = {
    "Rainfall": {storyline["label"]: {"1980-2014": float(metrics.max_1day(
        catchment[storyline["id"]][baseline_id]["precip"], narrow))}
        for storyline in storylines},
    "Runoff": {storyline["label"]: {
        labels[sid]: float(peak_union[(storyline["label"], labels[sid])])
        for sid in labels} for storyline in storylines},
}

fig_historical_union = plotting.plot_subcatchment_historical_grid(
    union_boxes, union_points, ncol=2,
    colors=cfg["plotting"]["category_colours"],
    save_path=figdir / "04c_historical_union.png",
    title="Storylines vs the 1980-2014 record, whole catchment",
    ylabel="max 1-day value (mm/day)",
)

# How many of the 35 historical years reach each storyline's value. This is the
# "unprecedented" claim, stated as a count rather than an adjective.
rows = []
historical_rain = metrics.annual_maximum(historical_union[baseline_id]["precip"]).values
for storyline in storylines:
    storyline_rain = float(metrics.max_1day(
        catchment[storyline["id"]][baseline_id]["precip"], narrow))
    for sid in labels:
        historical_runoff = metrics.annual_maximum(
            historical_union[sid]["runoff"]).values
        storyline_runoff = float(peak_union[(storyline["label"], labels[sid])])
        rows.append({
            "storyline": storyline["label"], "scenario": labels[sid],
            "storyline_rainfall_mm_per_day": round(storyline_rain, 2),
            "rainfall_years_exceeding": int((historical_rain >= storyline_rain).sum()),
            "storyline_runoff_mm_per_day": round(storyline_runoff, 2),
            "historical_median_runoff": round(float(np.median(historical_runoff)), 2),
            "runoff_years_exceeding": int(
                (historical_runoff >= storyline_runoff).sum()),
            "historical_n_years": int(len(historical_runoff)),
        })

historical_comparison = pd.DataFrame(rows)
historical_comparison.to_csv(tabdir / "storyline_vs_historical.csv", index=False)
historical_comparison

# %% [markdown]
# ## 11. What these runs show
#
# 1. Are the storyline events unprecedented?
# 2. Does restoration reduce the flood response, by how much, and everywhere?
# 3. Does the benefit hold at the extreme end?

# %%
# One row per storyline, at the whole-catchment scale and the narrow window.
rows = []
for storyline in storylines:
    label = storyline["label"]
    baseline_peak = float(peak_union[(label, labels[baseline_id])])
    restored_change = comparison_union[
        (comparison_union["storyline"] == label)
        & (comparison_union["scenario"] == labels["restored"])
    ].iloc[0]
    per_basin = comparison_subcatchment[
        (comparison_subcatchment["storyline"] == label)
        & (comparison_subcatchment["scenario"] == labels["restored"])
    ]
    exceeding = historical_comparison[
        (historical_comparison["storyline"] == label)
        & (historical_comparison["scenario"] == labels[baseline_id])
    ].iloc[0]
    rows.append({
        "return period (yrs)": storyline.get("return_period_years"),
        "peak rainfall (mm/day)": round(float(metrics.max_1day(
            catchment[storyline["id"]][baseline_id]["precip"], narrow)), 1),
        "baseline peak runoff (mm/day)": round(baseline_peak, 1),
        "restored change (mm/day)": round(float(restored_change["absolute_mm_per_day"]), 1),
        "restored change (%)": round(float(restored_change["percent"]), 1),
        "sub-basins with a reduction": f"{int((per_basin['percent'] < 0).sum())}"
                                       f"/{len(per_basin)}",
        "sub-basin change range (%)": f"{per_basin['percent'].min():.0f} to "
                                      f"{per_basin['percent'].max():.0f}",
        "historical years reaching this rainfall":
            int(exceeding["rainfall_years_exceeding"]),
        "historical years reaching this runoff":
            int(exceeding["runoff_years_exceeding"]),
    })

findings = pd.DataFrame(rows, index=[s["label"] for s in storylines])
findings.to_csv(tabdir / "headline_findings.csv")

# Question 1: is the event outside the observed record?
never_reached = findings["historical years reaching this runoff"].eq(0).sum()
print(f"Q1  {never_reached} of {len(findings)} events exceed every one of the "
      f"{int(historical_comparison['historical_n_years'].iloc[0])} historical years "
      f"on baseline runoff.")

# Question 2: does restoration damp the response, and is it universal?
print(f"Q2  Restoration lowers peak 1-day runoff in every event, by "
      f"{findings['restored change (%)'].min():.1f}% to "
      f"{findings['restored change (%)'].max():.1f}% at catchment scale.")
n_basin_reductions = (comparison_subcatchment["percent"] < 0).sum()
print(f"    Across sub-basins and land covers, {n_basin_reductions} of "
      f"{len(comparison_subcatchment)} comparisons are reductions.")

# Question 3: does the benefit attenuate as the event grows?
from scipy.stats import spearmanr
magnitude_rho, magnitude_p = spearmanr(findings["baseline peak runoff (mm/day)"],
                                       findings["restored change (%)"])
print(f"Q3  Percentage reduction against event magnitude: Spearman rho = "
      f"{magnitude_rho:+.2f} (p = {magnitude_p:.3f}), n = {len(findings)}.")
print("    A positive rho means the benefit SHRINKS as the event grows, since "
      "reductions are negative numbers.")
findings.T

# %% [markdown]
# ### 11b. The same three questions per sub-basin
#
# The catchment table above is what a summary quotes. It also hides the spread: an
# event can be unprecedented in three basins and ordinary in the other six.
#
# One row per (storyline, sub-basin). Sources are the tables already built.

# %%
# Per-basin findings, for the fully restored cover, at the narrow window.
rows = []
for storyline in storylines:
    label = storyline["label"]
    for basin in subcatchment_names:
        restored_change = comparison_subcatchment[
            (comparison_subcatchment["storyline"] == label)
            & (comparison_subcatchment["subcatchment"] == basin)
            & (comparison_subcatchment["scenario"] == labels["restored"])
        ].iloc[0]
        exceeding = historical_comparison_basins[
            (historical_comparison_basins["storyline"] == label)
            & (historical_comparison_basins["subcatchment"] == basin)
            & (historical_comparison_basins["scenario"] == labels[baseline_id])
        ].iloc[0]
        rows.append({
            "storyline": label,
            "subcatchment": basin,
            "return period (yrs)": storyline.get("return_period_years"),
            "peak rainfall (mm/day)": round(float(
                basin_rainfall[(label, basin, labels[baseline_id])]), 1),
            "baseline peak runoff (mm/day)": round(
                float(restored_change["baseline_mm_per_day"]), 1),
            "restored change (mm/day)": round(
                float(restored_change["absolute_mm_per_day"]), 1),
            "restored change (%)": round(float(restored_change["percent"]), 1),
            "historical years reaching this rainfall":
                int(exceeding["rainfall_years_exceeding"]),
            "historical years reaching this runoff":
                int(exceeding["runoff_years_exceeding"]),
        })

findings_subcatchment = pd.DataFrame(rows).set_index(["storyline", "subcatchment"])
findings_subcatchment.to_csv(tabdir / "headline_findings_subcatchment.csv")

# Question 1, per basin: where is the event outside the observed record?
outside_record = findings_subcatchment["historical years reaching this runoff"].eq(0)
basins_never_reached = (outside_record.groupby("subcatchment").sum()
                        .reindex(subcatchment_names))
print(f"Q1  {int(outside_record.sum())} of {len(findings_subcatchment)} "
      f"(event, sub-basin) pairs exceed every historical year on baseline runoff.")
print("    per sub-basin, out of "
      f"{len(storylines)} events: "
      + ", ".join(f"{basin} {int(count)}"
                  for basin, count in basins_never_reached.items()))

# Question 2, per basin: how universal is the reduction, and how big?
basin_reductions = (findings_subcatchment["restored change (%)"] < 0)
print(f"Q2  Restoration lowers peak 1-day runoff in {int(basin_reductions.sum())} of "
      f"{len(findings_subcatchment)} (event, sub-basin) pairs.")
by_basin_range = findings_subcatchment.groupby("subcatchment")["restored change (%)"]
print("    reduction range per sub-basin (%):")
print(by_basin_range.agg(["min", "median", "max"]).reindex(subcatchment_names)
      .round(1).to_string())

# Question 3, per basin: does the benefit attenuate as that basin's event grows?
rows = []
for basin in subcatchment_names:
    basin_rows = findings_subcatchment.xs(basin, level="subcatchment")
    correlation, p_value = spearmanr(basin_rows["baseline peak runoff (mm/day)"],
                                     basin_rows["restored change (%)"])
    rows.append({"subcatchment": basin,
                 "spearman_rho": round(float(correlation), 3),
                 "p_value": round(float(p_value), 3),
                 "n_events": len(basin_rows)})
basin_magnitude_correlation = pd.DataFrame(rows)
shrinking = (basin_magnitude_correlation["spearman_rho"] > 0).sum()
significant = (basin_magnitude_correlation["p_value"] < 0.05).sum()
print(f"Q3  Benefit against event magnitude, within each sub-basin: rho > 0 (benefit "
      f"shrinking) in {shrinking} of {len(basin_magnitude_correlation)} basins, "
      f"rho from {basin_magnitude_correlation['spearman_rho'].min():+.2f} to "
      f"{basin_magnitude_correlation['spearman_rho'].max():+.2f}, "
      f"{significant} reaching p < 0.05 on n = {len(storylines)} events.")
print("    Seven events per basin. Read the direction, not the significance.")
findings_subcatchment.head(12)

# %% [markdown]
# ## 12. Appendix: what is driving the runoff reduction
#
# Sections 7 and 8 establish that restoration lowers the flood peak. Here we try to determine the route through which restoration reduces runoff
#
# Rain that does not run off goes somewhere. Three candidate routes:
#
# | route | what it would mean | what it predicts here |
# |---|---|---|
# | more storage capacity | the restored soil holds more water | soil properties differ between land covers |
# | more evaporation | the canopy intercepts and returns water to the air | a large positive ET change, comparable to the runoff change |
# | faster infiltration | the same rain enters the soil more quickly | infiltration-excess runoff falls, soil water gained rises, ET barely moves |
#
# Storage capacity is set by the soil ancillaries, comparable directly. Evaporation is `et`. And JULES splits surface runoff
# by generation mechanism: `sat_excess_runoff` is the part generated because the soil is
# already full (Dunne), so the remainder of `surf_runoff` is the part generated because
# rain arrived faster than it could soak in (Hortonian, infiltration-excess). Only the
# third route moves that remainder.
#
#
# Everything below is over the union of sub-basins, over the event window.

# %%
# The soil is identical across land covers, so no result here can be a soil-property
# effect. Verified rather than assumed, on every delivered storyline.
SOIL_ANCILLARIES = ["sm_sat", "satcon", "sathh", "b"]
rows = []
for storyline in storylines:
    baseline_raw = xr.open_dataset(storyline["run_paths"][baseline_id])
    for sid in labels:
        if sid == baseline_id:
            continue
        scenario_raw = xr.open_dataset(storyline["run_paths"][sid])
        for name in SOIL_ANCILLARIES:
            rows.append({
                "storyline": storyline["label"], "scenario": labels[sid],
                "field": name,
                "max_abs_difference": float(np.nanmax(np.abs(
                    baseline_raw[name].values - scenario_raw[name].values))),
            })

soil_check = pd.DataFrame(rows)
if soil_check["max_abs_difference"].max() == 0:
    print(f"soil hydraulic ancillaries are bit-identical across land covers in all "
          f"{len(storylines)} storylines ({', '.join(SOIL_ANCILLARIES)}).")
    print("No result below can be attributed to a change in soil properties.")
else:
    print("WARNING: soil ancillaries DIFFER between land covers. The mechanism "
          "argument below assumes they do not; re-check before using it.")
    print(soil_check[soil_check["max_abs_difference"] > 0].to_string(index=False))

# %%
# Split surface runoff into its two generation mechanisms and track soil water across
# the event. `sat_excess_roff` is Dunne (saturation-excess) runoff, so the remainder of
# surface runoff is Hortonian (infiltration-excess), which is what an infiltration
# change should move.
rows = []
for storyline in storylines:
    sid_storyline = storyline["id"]
    for sid in labels:
        series = catchment[sid_storyline][sid]
        surface_total = float(metrics.event_total(series["surf_runoff"], narrow))
        saturation_total = float(metrics.event_total(
            series["sat_excess_runoff"], narrow))

        # Soil water gained across the window: the storage side of the same story.
        # A one-day span picks exactly the window's first and last day.
        soil_water = series["soil_moisture"]
        start = float(select_window(soil_water, [narrow[0], narrow[0]]).isel(time=0))
        end = float(select_window(soil_water, [narrow[1], narrow[1]]).isel(time=0))

        rows.append({
            "storyline": storyline["label"], "scenario": labels[sid],
            "surface_runoff_mm": surface_total,
            "saturation_excess_mm": saturation_total,
            "infiltration_excess_mm": surface_total - saturation_total,
            "subsurface_runoff_mm": float(
                metrics.event_total(series["subsurf_runoff"], narrow)),
            "soil_water_day_start_mm": start,
            "soil_water_day_end_mm": end,
            "soil_water_gained_mm": end - start,
            "et_mm": float(metrics.event_total(series["et"], narrow)),
        })

mechanism = pd.DataFrame(rows).round(2)
mechanism.to_csv(tabdir / "mechanism_runoff_split.csv", index=False)

# Change against the baseline, which is where the mechanism reads.
mechanism_change = (
    mechanism.set_index(["storyline", "scenario"])
    .subtract(mechanism[mechanism["scenario"] == labels[baseline_id]]
              .set_index("storyline").drop(columns="scenario"), level=0)
    .round(2).reset_index()
)
mechanism_change = mechanism_change[
    mechanism_change["scenario"] != labels[baseline_id]]
print("Change vs degraded, event totals over the narrow window (mm):")
print(mechanism_change[["storyline", "scenario", "surface_runoff_mm",
                        "saturation_excess_mm", "infiltration_excess_mm",
                        "soil_water_gained_mm", "et_mm"]].to_string(index=False))

# %%
# The two mechanism claims, stated as counts across every (storyline, land cover) pair
# rather than as an impression from the table. `mechanism_change` already excludes the
# baseline, whose change against itself is zero by construction.
n_pairs = len(mechanism_change)
print(f"Across {n_pairs} (storyline, land cover) comparisons:")
print(f"  infiltration-excess runoff falls in "
      f"{int((mechanism_change['infiltration_excess_mm'] < 0).sum())}/{n_pairs}")
print(f"  saturation-excess runoff rises in "
      f"{int((mechanism_change['saturation_excess_mm'] > 0).sum())}/{n_pairs}")
print(f"  soil water gained across the event increases in "
      f"{int((mechanism_change['soil_water_gained_mm'] > 0).sum())}/{n_pairs}")
print(f"  ET change is small: median {mechanism_change['et_mm'].median():+.1f} mm "
      f"against a surface-runoff change of "
      f"{mechanism_change['surface_runoff_mm'].median():+.1f} mm")

# Where the reduction sits: surface or subsurface.
surface_share = 100 * (mechanism_change["surface_runoff_mm"]
                       / (mechanism_change["surface_runoff_mm"]
                          + mechanism_change["subsurface_runoff_mm"]))
print(f"  surface runoff accounts for a median {surface_share.median():.0f}% of the "
      f"total runoff change")

# %% [markdown]
# ## 13. Does the benefit hold at the extreme end?
#
# The NBS stress test. Return periods span 143 to 2679 years and peak runoff a wide
# range, so the percentage reduction can be plotted against event magnitude.
#
# A fixed fraction would mean restoration is as useful in the worst event as in a
# moderate one. A reduction shrinking as events grow would mean the soil saturates and
# the infiltration advantage runs out where it is needed most.
#
# One point per (storyline, sub-basin, restoration cover) against five measures of
# magnitude, because "how big was the event" has no single answer: a storm can be
# extreme over the catchment and ordinary over one basin, and the catalogue ranks
# events on a quantity we do not model.
#
# | x-axis | scale | what it asks |
# |---|---|---|
# | catchment peak runoff | event | does the benefit fade in the biggest floods? |
# | catchment peak rainfall | event | does it fade under the heaviest forcing? |
# | sub-basin peak runoff | basin | does it fade where the flood is worst? |
# | sub-basin peak rainfall | basin | does it fade where the rain is heaviest? |
# | catalogue return period | event | does it fade in the rarest events? |
#
# Colour is the sub-basin, shape is the land cover. Read the vertical stripes
# literally: on the three event-scale x-axes every sub-basin of one event shares an x,
# so the spread within a stripe is spatial, not a magnitude effect, and the colours say
# which basins sit at the top and bottom of it.
#
# Seven events is a small sample, and the sub-basins of one event are not independent
# of each other. Correlations below are reported at both levels for that reason.

# %%
# The point set, assembled by joining tables already built above, so no number here is
# computed a second way. Rainfall is taken from the baseline rows: the three land
# covers share one forcing, so a rainfall column per cover would be the same number
# three times.
basin_rainfall_column = (basin_rainfall.xs(labels[baseline_id], level="scenario")
                         .rename("basin_peak_rainfall_mm_per_day")
                         .reset_index())
union_context = (findings[["return period (yrs)", "peak rainfall (mm/day)",
                           "baseline peak runoff (mm/day)"]]
                 .rename(columns={
                     "return period (yrs)": "return_period_years",
                     "peak rainfall (mm/day)": "union_peak_rainfall_mm_per_day",
                     "baseline peak runoff (mm/day)": "union_peak_runoff_mm_per_day"})
                 .rename_axis("storyline").reset_index())

benefit_points = (comparison_subcatchment
                  .rename(columns={
                      "baseline_mm_per_day": "basin_peak_runoff_mm_per_day"})
                  .merge(basin_rainfall_column, on=["storyline", "subcatchment"])
                  .merge(union_context, on="storyline"))
benefit_points.to_csv(tabdir / "benefit_vs_magnitude_points.csv", index=False)
print(f"{len(benefit_points)} points = {len(storylines)} storylines x "
      f"{len(subcatchment_names)} sub-basins x {len(labels) - 1} restoration covers")

# %%
# One figure per measure of magnitude, each carrying two categories at once: colour
# says WHICH SUB-BASIN a point is, shape says WHICH LAND COVER. The event is readable
# off the x-axis on the event-scale measures and from the CSV otherwise, so it is
# deliberately not encoded a third time. Alpha because 126 points sit on nine x
# positions on those measures and overlap heavily.
X_MEASURES = [
    ("union_peak_runoff", "union_peak_runoff_mm_per_day",
     "Whole-catchment baseline peak 1-day runoff (mm/day)"),
    ("union_peak_rainfall", "union_peak_rainfall_mm_per_day",
     "Whole-catchment peak 1-day rainfall (mm/day)"),
    ("basin_peak_runoff", "basin_peak_runoff_mm_per_day",
     "Sub-basin baseline peak 1-day runoff (mm/day)"),
    ("basin_peak_rainfall", "basin_peak_rainfall_mm_per_day",
     "Sub-basin peak 1-day rainfall (mm/day)"),
    ("return_period", "return_period_years",
     "Catalogue return period (years)"),
]
# Stamped on the return-period figure, which is the one a reader is most likely to
# over-read. It is the standing caveat on the catalogue, not a property of these runs.
RETURN_PERIOD_CAVEAT = ("Return period is a GloFAS DISCHARGE return period at one "
                        "river cell, not a return period of the runoff plotted here")

# Category order fixed here rather than taken from the data: sub-basins keep the
# elevation order used by every grid, land covers the config order, so a colour and a
# shape mean the same thing on all five figures.
restoration_labels = [labels[sid] for sid in labels if sid != baseline_id]

benefit_figures = {}
for slug, column, xlabel in X_MEASURES:
    benefit_figures[slug] = plotting.plot_two_factor_scatter(
        benefit_points, x_column=column, y_column="percent",
        colour_column="subcatchment", marker_column="scenario",
        colour_order=subcatchment_names, marker_order=restoration_labels,
        colour_title="Sub-basin", marker_title="Land cover",
        colors=cfg["plotting"]["subcatchment_colours"],
        markers=cfg["plotting"]["series_markers"],
        alpha=0.85,
        caveat=RETURN_PERIOD_CAVEAT if slug == "return_period" else None,
        save_path=figdir / f"13_benefit_vs_{slug}.png",
        title="Restoration benefit against event magnitude, by sub-basin",
        xlabel=xlabel,
        ylabel="change in max 1-day runoff vs degraded (%)",
    )

# The same question at catchment scale, where both axes are the whole catchment. Kept
# because the headline numbers in section 11 are catchment-scale, and this is the
# figure they belong to. Seven points per cover, labelled by event.
union_magnitude_series = {}
for sid in labels:
    if sid == baseline_id:
        continue
    subset = comparison_union[comparison_union["scenario"] == labels[sid]]
    union_magnitude_series[labels[sid]] = (subset["baseline_mm_per_day"].values,
                                           subset["percent"].values)

benefit_figures["union_catchment"] = plotting.plot_change_scatter(
    union_magnitude_series, colors=scenario_colour, markers=scenario_marker,
    save_path=figdir / "13_benefit_vs_union_catchment.png",
    title="Restoration benefit against event magnitude, whole catchment",
    xlabel="Whole-catchment baseline peak 1-day runoff (mm/day)",
    ylabel="change in max 1-day runoff vs degraded (%)",
    annotate=[s["label"].split(":")[0] for s in storylines],
)
print(f"wrote {len(benefit_figures)} benefit-vs-magnitude figures to {figdir}")

# %%
# Rank correlations at TWO levels, because the 126 points are not independent: the nine
# sub-basins of one event share its weather. The point level uses every sub-basin; the
# event level uses the seven catchment-scale points, which is the honest sample size.
# Spearman, not Pearson: the question is whether the ordering holds, not whether the
# relationship is a straight line.
# The catchment-scale point set: one row per (storyline, cover), the same numbers the
# last figure above plots.
benefit_union = comparison_union.merge(union_context, on="storyline")

rows = []
for slug, column, xlabel in X_MEASURES:
    for sid in labels:
        if sid == baseline_id:
            continue
        subset = benefit_points[benefit_points["scenario"] == labels[sid]]
        correlation, p_value = spearmanr(subset[column], subset["percent"])
        rows.append({"x_measure": slug, "scenario": labels[sid], "level": "sub-basin",
                     "spearman_rho": round(float(correlation), 3),
                     "p_value": round(float(p_value), 3), "n": len(subset)})
        # An event-level counterpart exists only where x is itself an event-scale
        # quantity. A sub-basin x has nine values per event, so there is nothing to
        # correlate seven catchment-scale changes against.
        if not column.startswith("basin"):
            per_event = benefit_union[benefit_union["scenario"] == labels[sid]]
            correlation, p_value = spearmanr(per_event[column], per_event["percent"])
            rows.append({"x_measure": slug, "scenario": labels[sid], "level": "event",
                         "spearman_rho": round(float(correlation), 3),
                         "p_value": round(float(p_value), 3), "n": len(per_event)})

benefit_correlations = pd.DataFrame(rows)
benefit_correlations.to_csv(tabdir / "benefit_vs_magnitude_correlations.csv",
                            index=False)
print("Benefit against magnitude, Spearman rho (positive = benefit shrinks as the "
      "event grows):")
print(benefit_correlations.to_string(index=False))

# %%
# Shape of the response, qualitatively. Mean percentage change in the bottom and top
# third of each magnitude measure: a near-equal pair reads as flat, a steady drift as
# linear, a step as threshold-like. Printed rather than asserted, because seven events
# cannot support fitting a functional form.
rows = []
for slug, column, xlabel in X_MEASURES:
    for sid in labels:
        if sid == baseline_id:
            continue
        subset = benefit_points[benefit_points["scenario"] == labels[sid]]
        low_cut, high_cut = subset[column].quantile([1 / 3, 2 / 3])
        rows.append({
            "x_measure": slug,
            "scenario": labels[sid],
            "bottom third (%)": round(
                float(subset[subset[column] <= low_cut]["percent"].mean()), 1),
            "top third (%)": round(
                float(subset[subset[column] >= high_cut]["percent"].mean()), 1),
        })

benefit_terciles = pd.DataFrame(rows)
print("Mean change in the bottom and top third of each magnitude measure:")
print(benefit_terciles.to_string(index=False))

# Does the benefit survive the events that have no historical precedent at all? Split
# on the catchment-scale exceedance count from section 10d, under the baseline cover.
unprecedented = set(historical_comparison[
    (historical_comparison["scenario"] == labels[baseline_id])
    & (historical_comparison["runoff_years_exceeding"] == 0)
]["storyline"])
is_unprecedented = benefit_points["storyline"].isin(unprecedented)
print(f"\nEvents with no historical year reaching their catchment runoff: "
      f"{len(unprecedented)} of {len(storylines)}.")
if unprecedented and len(unprecedented) < len(storylines):
    print("mean change vs degraded (%), unprecedented events against the rest:")
    print(benefit_points.assign(unprecedented=is_unprecedented)
          .groupby(["scenario", "unprecedented"])["percent"].mean()
          .round(1).to_string())
else:
    print("all or none of the events are unprecedented, so there is nothing to split "
          "on at catchment scale.")

# %% [markdown]
# ## 14. Dump sensitivity: is the effect the land cover during the event or the head start from initial conditions?
#
# Section 7 conflates two claims. A restored scenario differs from degraded because
# (a) its vegetation acts during the event and because (b) it was spun up under that vegetation, so entered
# the run with different soil moisture.
#
# The `dump_sensitivity` runs separate these two effects: each scenario's land cover started
# from the degraded run's dump (the JULES restart state), so land cover is the only
# difference left. 
#
# | comparison | isolates |
# |---|---|
# | scenario's own run minus baseline | total effect (section 7) |
# | scenario's cover on baseline's dump minus baseline | land cover during the run |
# | scenario's own run minus same cover on baseline's dump | antecedent state |
#
# The two parts sum to the total (`metrics.decompose_land_cover_effect`).


# %% [markdown]
# ### 14a. Load the dump-sensitivity runs

# %%
# Load every delivered twin, clip to the catchment, add days_from_t0 — same recipe
# section 3 used for the main scenarios. Keyed storyline -> scenario, so a storyline
# missing a twin (partial delivery, or a withdrawn cover) is an empty inner dict
# rather than a crash.
dump_catchments = {}
for storyline in storylines:
    sid_storyline, t0 = storyline["id"], storyline["t0"]
    dump_catchments[sid_storyline] = {}
    for run in available_dump_sensitivity_runs(cfg):
        if run["storyline_id"] != sid_storyline:
            continue
        ds = open_dump_sensitivity(cfg, run["scenario_id"], storyline_id=sid_storyline)
        clipped = clip_to_morondava(ds, boundaries[analysis_layer], method=clip_method)
        dump_catchments[sid_storyline][run["scenario_id"]] = add_days_from_t0(clipped, t0)

dump_scenario_ids = sorted({sid for per_storyline in dump_catchments.values()
                            for sid in per_storyline})
n_twins = sum(len(per_storyline) for per_storyline in dump_catchments.values())
if n_twins:
    print(f"dump-sensitivity twins loaded: {n_twins} "
          f"({len(storylines)} storylines x {len(dump_scenario_ids)} land covers) — "
          + ", ".join(labels[sid] for sid in dump_scenario_ids))
else:
    print("no dump-sensitivity runs delivered for these storylines — section 14 is "
          "skipped")

# %%
# Union and per-sub-basin series for the twins, same weighting sections 5/6 use
# (`union_mean`, `basin_weights`), so a dump-sensitivity number is directly
# comparable to the main scenario's. Only the two variables the decomposition needs;
# the main-scenario series already exist as `catchment` and `basin_series` (section 5)
# and are reused as-is below, not recomputed.
DUMP_VARS = ["runoff", "soil_moisture"]

dump_union_series = {
    sid_storyline: {
        sid: {var: union_mean(clipped[var]) for var in DUMP_VARS}
        for sid, clipped in per_storyline.items()
    }
    for sid_storyline, per_storyline in dump_catchments.items()
}

dump_basin_series = {
    sid_storyline: {
        sid: {var: metrics.subcatchment_mean(clipped[var], basin_weights).compute()
              for var in DUMP_VARS}
        for sid, clipped in per_storyline.items()
    }
    for sid_storyline, per_storyline in dump_catchments.items()
}

# %%
# Data health: a dump twin must share its own scenario's land cover and soil
# EXACTLY, differing only in the initial state, or the decomposition is not clean.
# Verified rather than assumed, the same way sections 9 and 12 check `frac` and the
# soil ancillaries — here against each twin's own scenario, same event.
DUMP_ANCILLARIES = ["frac", "sm_sat", "satcon", "sathh", "b"]
rows = []
for storyline in storylines:
    sid_storyline = storyline["id"]
    for run in available_dump_sensitivity_runs(cfg):
        if run["storyline_id"] != sid_storyline:
            continue
        twin_raw = xr.open_dataset(run["path"])
        main_raw = xr.open_dataset(storyline["run_paths"][run["scenario_id"]])
        for name in DUMP_ANCILLARIES:
            rows.append({
                "storyline": storyline["label"], "scenario": labels[run["scenario_id"]],
                "field": name,
                "max_abs_difference": float(np.nanmax(np.abs(
                    twin_raw[name].values - main_raw[name].values))),
            })

dump_ancillary_check = pd.DataFrame(rows)
if dump_ancillary_check.empty:
    print("no twins to check.")
elif dump_ancillary_check["max_abs_difference"].max() == 0:
    print(f"land cover and soil ancillaries are bit-identical between every dump twin "
          f"and its own scenario's main run ({', '.join(DUMP_ANCILLARIES)}, "
          f"{n_twins} twin(s) checked). Every difference below is the initial "
          f"state, nothing else.")
else:
    print("WARNING: a dump twin's land cover or soil differs from its own scenario's "
          "main run. The decomposition below is not clean. Investigate before using "
          "it.")
    print(dump_ancillary_check[dump_ancillary_check["max_abs_difference"] > 0]
          .to_string(index=False))

# %% [markdown]
# ### 14b. By sub-basin
#
# One decomposition per (storyline, sub-basin, scenario, metric).


# %%
DECOMPOSED_METRICS = ["max_1day_runoff", "max_3day_runoff",
                      "event_total_runoff_mm", "antecedent_soil_moisture_mm"]

rows = []
for storyline in storylines:
    sid_storyline = storyline["id"]
    baseline_metrics = metrics.dump_sensitivity_metrics(
        basin_series[sid_storyline][baseline_id]["runoff"],
        basin_series[sid_storyline][baseline_id]["soil_moisture"], narrow)
    for sid in dump_catchments[sid_storyline]:
        own_metrics = metrics.dump_sensitivity_metrics(
            basin_series[sid_storyline][sid]["runoff"],
            basin_series[sid_storyline][sid]["soil_moisture"], narrow)
        twin_metrics = metrics.dump_sensitivity_metrics(
            dump_basin_series[sid_storyline][sid]["runoff"],
            dump_basin_series[sid_storyline][sid]["soil_moisture"], narrow)
        for metric_name in DECOMPOSED_METRICS:
            for basin in subcatchment_names:
                split = metrics.decompose_land_cover_effect(
                    baseline_value=float(
                        baseline_metrics[metric_name].sel(subcatchment=basin)),
                    common_dump_value=float(
                        twin_metrics[metric_name].sel(subcatchment=basin)),
                    own_dump_value=float(
                        own_metrics[metric_name].sel(subcatchment=basin)),
                )
                rows.append({"storyline": storyline["label"], "subcatchment": basin,
                             "scenario": labels[sid], "metric": metric_name, **split})

dump_decomposition_subcatchment = pd.DataFrame(rows).round(3)
dump_decomposition_subcatchment.to_csv(
    tabdir / "dump_decomposition_subcatchment.csv", index=False)
print(f"{len(dump_decomposition_subcatchment)} rows = {len(storylines)} storylines x "
      f"{len(subcatchment_names)} sub-basins x {len(dump_scenario_ids)} land covers x "
      f"{len(DECOMPOSED_METRICS)} metrics")
dump_decomposition_subcatchment.head(12)

# %%
# Headline figure: peak 1-day runoff, split by cause. One grid per land cover with a
# twin, same recipe section 7a used (rows storylines, columns sub-basins) but bars
# are the two contributions rather than the three land covers.
COMPONENT_LABELS = {"land_cover_pct": "land cover during run",
                    "initial_state_pct": "initial state (dump)"}
component_colour = plotting.series_colours(list(COMPONENT_LABELS.values()),
                                           cfg["plotting"]["category_colours"])
peak_split = dump_decomposition_subcatchment[
    dump_decomposition_subcatchment["metric"] == "max_1day_runoff"
].set_index(["scenario", "storyline", "subcatchment"])

dump_subcatchment_figures = {}
for sid in dump_scenario_ids:
    grid_values = {
        storyline["label"]: {
            basin: {label: float(peak_split.loc[(labels[sid], storyline["label"], basin),
                                                col])
                   for col, label in COMPONENT_LABELS.items()}
            for basin in subcatchment_names
        }
        for storyline in storylines if sid in dump_catchments[storyline["id"]]
    }
    dump_subcatchment_figures[sid] = plotting.plot_subcatchment_bar_grid(
        grid_values, colors=component_colour,
        save_path=figdir / f"14_dump_decomposition_subcatchment_{sid}.png",
        title=(f"Peak 1-day runoff change vs degraded, split by cause "
              f"({labels[sid]}, narrow window)"),
        ylabel="% change vs degraded",
    )
print(f"wrote {len(dump_subcatchment_figures)} sub-basin decomposition figures to "
      f"{figdir}")

# %% [markdown]
# ### 14c. Over the union of sub-basins

# %%
rows = []
for storyline in storylines:
    sid_storyline = storyline["id"]
    baseline_metrics = metrics.dump_sensitivity_metrics(
        catchment[sid_storyline][baseline_id]["runoff"],
        catchment[sid_storyline][baseline_id]["soil_moisture"], narrow)
    for sid in dump_catchments[sid_storyline]:
        own_metrics = metrics.dump_sensitivity_metrics(
            catchment[sid_storyline][sid]["runoff"],
            catchment[sid_storyline][sid]["soil_moisture"], narrow)
        twin_metrics = metrics.dump_sensitivity_metrics(
            dump_union_series[sid_storyline][sid]["runoff"],
            dump_union_series[sid_storyline][sid]["soil_moisture"], narrow)
        for metric_name in DECOMPOSED_METRICS:
            split = metrics.decompose_land_cover_effect(
                baseline_value=float(baseline_metrics[metric_name]),
                common_dump_value=float(twin_metrics[metric_name]),
                own_dump_value=float(own_metrics[metric_name]),
            )
            rows.append({"storyline": storyline["label"], "scenario": labels[sid],
                         "metric": metric_name, **split})

dump_decomposition_union = pd.DataFrame(rows).round(3)
dump_decomposition_union.to_csv(tabdir / "dump_decomposition_union.csv", index=False)
print(f"{len(dump_decomposition_union)} rows = {len(storylines)} storylines x "
      f"{len(dump_scenario_ids)} land covers x {len(DECOMPOSED_METRICS)} metrics")
dump_decomposition_union.round(1)

# %%
# Same reuse trick section 7b used: one "sub-basin" (the whole catchment), storylines
# as columns, so the bar colours and figure code match 14b's exactly.
union_split = dump_decomposition_union[
    dump_decomposition_union["metric"] == "max_1day_runoff"
].set_index(["scenario", "storyline"])

dump_union_figures = {}
for sid in dump_scenario_ids:
    grid_values = {
        "Whole catchment": {
            storyline["label"]: {label: float(union_split.loc[(labels[sid],
                                                               storyline["label"]), col])
                                 for col, label in COMPONENT_LABELS.items()}
            for storyline in storylines if sid in dump_catchments[storyline["id"]]
        }
    }
    dump_union_figures[sid] = plotting.plot_subcatchment_bar_grid(
        grid_values, colors=component_colour,
        save_path=figdir / f"14b_dump_decomposition_union_{sid}.png",
        title=(f"Peak 1-day runoff change vs degraded over the whole catchment, "
              f"split by cause ({labels[sid]})"),
        ylabel="% change vs degraded",
    )
print(f"wrote {len(dump_union_figures)} union decomposition figures to {figdir}")

# %%
# Reading: land cover's share of the total effect, peak 1-day runoff — the
# single-event answer notebook 01 gave, now checked against the seven-event,
# sub-basin-resolved evidence. Restricted to this one metric: the other three can
# have opposing-sign contributions (see notebook 01 section 7b), where "share of
# the total" is not a meaningful number.
peak_rows = dump_decomposition_subcatchment[
    dump_decomposition_subcatchment["metric"] == "max_1day_runoff"].copy()
union_peak_rows = dump_decomposition_union[
    dump_decomposition_union["metric"] == "max_1day_runoff"].copy()

if peak_rows.empty:
    print("no sub-basin decomposition to summarise.")
else:
    peak_rows["land_cover_share"] = (peak_rows["land_cover_pct"].abs()
                                     / peak_rows["total_pct"].abs())
    print(f"by sub-basin: land cover is a median "
          f"{100 * peak_rows['land_cover_share'].median():.0f}% of the total effect "
          f"across {len(peak_rows)} (event, sub-basin, land cover) rows (range "
          f"{100 * peak_rows['land_cover_share'].min():.0f}-"
          f"{100 * peak_rows['land_cover_share'].max():.0f}%).")

if union_peak_rows.empty:
    print("no union decomposition to summarise.")
else:
    union_peak_rows["land_cover_share"] = (union_peak_rows["land_cover_pct"].abs()
                                           / union_peak_rows["total_pct"].abs())
    print(f"over the union: land cover is a median "
          f"{100 * union_peak_rows['land_cover_share'].median():.0f}% of the total "
          f"effect across {len(union_peak_rows)} (event, land cover) rows (range "
          f"{100 * union_peak_rows['land_cover_share'].min():.0f}-"
          f"{100 * union_peak_rows['land_cover_share'].max():.0f}%).")

# %%
# Release the dask workers, then report where the artefacts landed. Figures and tables
# are always written to disk, so the headless run produces the same output as the
# interactive one.
if client is not None:
    client.close()
print("done — figures in", figdir)
print("       tables  in", tabdir)
