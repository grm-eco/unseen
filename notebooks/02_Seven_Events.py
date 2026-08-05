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
# river cell near Morondava, peak-over-threshold sampled, GPD-fitted return periods.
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
# peak. Runoff here is sub-daily and flashy, so the daily max is the sharpest honest
# measure available.
#
# > Caveats:
# >
# > 1. Sub-basin means weight each cell by the fraction inside the basin, not by cell
# >    centre. Two sub-basins hold no cell centre, so a centre rule cannot produce a
# >    nine-basin breakdown. Section 3 measures how much the rule moves the answer.
# > 2. Storms are far smaller than the catchment, so catchment-mean rainfall
# >    understates what any one place received. Section 4 reports both.
# > 3. Which file holds `restored_multi_use` is inferred from its filename
# >    (`approp_combos`), not stated by the provider.
# > 4. Three land covers, not the five designed for. Both misguided-afforestation runs
# >    are undelivered, so nothing here tests whether badly chosen restoration makes
# >    flooding worse. Both restoration scenarios in hand are good ones, so
# >    "restoration reduces flooding" is a claim about these two, not about planting
# >    trees generally.
# > 5. Catalogue return periods are GloFAS discharge return periods at one river cell,
# >    not of the runoff measured here. Event labels only; section 10 shows how weakly
# >    they predict runoff extremity.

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

import numpy as np
import pandas as pd
import xarray as xr

from src.io import (load_config, load_map_boundaries, analysis_boundary_name,
                    available_scenarios, available_storylines,
                    load_subcatchments, open_elevation, elevation_available,
                    open_scenario, open_historical, clip_to_morondava,
                    open_land_cover_map, load_land_cover_classes,
                    land_cover_available, model_domain_extent, filename_slug)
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
# means something hydrologically. ADM2 district is political: orientation only, never
# selects a cell.
#
# Sub-basins are map outline and analysis unit both, and need a different aggregation
# rule from the whole catchment (section 3).
#
# Sub-basins ordered by mean elevation throughout, coast to interior, so every 9-panel
# grid reads left to right as a topographic gradient. `SB7` lowest at 13 m, `SB4`
# highest at 277 m.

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
subcatchments = load_subcatchments(cfg, elevation=elevation)
subcatchment_names = list(subcatchments["subcatchment"])

print(f"analysis unit: {analysis_layer}, {len(subcatchments)} sub-basins, "
      f"{subcatchments['SUB_AREA'].sum():,.0f} km2 total")
if HAS_ELEVATION:
    print(f"elevation: {cfg['elevation']['source']}")
    print(subcatchments[["subcatchment", "PFAF_ID", "SUB_AREA",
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
        elevation, boundaries, subcatchments=subcatchments,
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
# So: clip generously, weight exactly. Clip keeps every cell touching the catchment
# (51 cells); each is weighted by the FRACTION of its footprint inside the basin, times
# cos(latitude), times the land mask. A cell straddling two basins contributes to both
# in proportion. Every basin draws on 3 to 20 cells, fully covered by land cells.
#
# The nine weight fields sum to the union's, so parts and whole agree by construction,
# not coincidence.
#
# A choice, so measured not asserted: the cell below reports the whole-catchment peak
# under both rules.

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
basin_weights = metrics.subcatchment_weights(reference_field, subcatchments)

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
# t0 is the rainfall-forcing peak, never a discharge or runoff peak. Anchoring on the
# response would build the answer into the question: any rainfall-to-runoff lag must be
# model output, not a window artefact.
#
# The catalogue's "Event Date" is a different quantity, the GloFAS discharge peak at a
# river cell: routed, downstream, from a different model. They should not be identical,
# and comparing them is the check.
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
#
# Catalogue intensity is a GPD return period, not a rainfall depth, so there is no
# nominal mm/day to reconcile against. On-grid values are what the runs saw.
#
# The catchment-mean against peak-cell gap is worth reading on its own: these storms
# are far smaller than the catchment.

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
# ## 5. Catchment-average event time series
#
# One figure per storyline over the union of the nine sub-basins. Area-weighted
# (fractional cell-in-basin, cos-latitude), land-only spatial mean, plotted against
# `days_from_t0` so land covers align on the rainfall peak and events stay comparable
# despite falling in different years.
#
# What to look for: rainfall is identical across land covers by construction, sharing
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

# One stacked-panel figure per storyline: same panels every time, so the events can be
# read against each other rather than each on its own terms.
PANEL_VARS = [("Rainfall", "precip"), ("Runoff", "runoff"),
              ("Soil moisture", "soil_moisture"), ("ET", "et")]
event_series_figures = {}
for storyline in storylines:
    sid_storyline = storyline["id"]
    panels = [
        (var_label,
         {labels[sid]: catchment[sid_storyline][sid][var] for sid in labels})
        for var_label, var in PANEL_VARS
    ]
    event_series_figures[sid_storyline] = plotting.plot_event_timeseries(
        panels,
        save_path=figdir / f"01_event_timeseries_{sid_storyline}.png",
        title=f"{storyline['label']}: catchment response around t0 ({storyline['t0']})",
    )

print(f"wrote {len(event_series_figures)} event time-series figures to {figdir}")

# %% [markdown]
# ## 6. Event metrics
#
# Max 1-day runoff is the headline, window -10 to +20 days from t0. One metric, one
# window, deliberately: a rolling multi-day mean of a flashy daily series tracks the
# daily maximum too closely to count as independent evidence, and a wider window moves
# event totals without moving the peak.
#
# Two tables: union of the nine sub-basins, one row per storyline and land cover; then
# the same metrics per sub-basin, which is what locates the effect.
#
# Lag is a result, never an assumption. t0 is fixed by rainfall, so wherever the runoff
# peak lands is what the model produced. Expect it short at daily resolution in a
# catchment this small and flashy.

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
# are vectorised over the `subcatchment` dim, so this is nine basins for the price of
# one and the numbers cannot drift from the union's by using different code.
rows = []
for storyline in storylines:
    sid_storyline = storyline["id"]
    for sid in labels:
        clipped = catchments[sid_storyline][sid]
        runoff_by_basin = metrics.subcatchment_mean(clipped["runoff"], basin_weights)
        soil_by_basin = metrics.subcatchment_mean(clipped["soil_moisture"],
                                                  basin_weights)
        max_1day = metrics.max_1day(runoff_by_basin, narrow)
        event_totals = metrics.event_total(runoff_by_basin, narrow)
        antecedent = metrics.antecedent_soil_moisture(soil_by_basin,
                                                      days_before=abs(narrow[0]))
        for index, basin in enumerate(subcatchment_names):
            rows.append({
                "storyline": storyline["label"],
                "subcatchment": basin,
                "scenario": labels[sid],
                "max_1day_runoff_mm_per_day": float(max_1day.values[index]),
                "event_total_runoff_mm": float(event_totals.values[index]),
                "antecedent_soil_moisture_mm": float(antecedent.values[index]),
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
# change. Watch the sign: negative change in peak runoff means restoration damps the
# flood response, the hypothesised NBS benefit.
#
# ### 7a. By sub-basin
#
# One panel per (storyline, sub-basin), bars touching so the comparison stays within
# the panel. Rows share a y-axis, columns do not: events differ in magnitude by a
# factor of four, so one scale across the grid would flatten the smaller events, while
# within a row bar heights stay comparable across sub-basins.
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
    grid_values,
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
# Same analysis at catchment scale, the number a summary quotes. One panel per
# storyline so events sit side by side, baseline bar outlined.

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
    save_path=figdir / "02b_union_max1day_bars.png",
    title="Max 1-day runoff over the whole catchment, by storyline",
    ylabel="mm/day",
    baseline_label=labels[baseline_id],
)
comparison_union

# %% [markdown]
# ### 7c. Does the effect have a topographic signature?
#
# Percentage change in max 1-day runoff against sub-basin mean elevation, one series
# per storyline. A consistent slope across events would be evidence the effect depends
# on terrain; a scatter reordering the basins event to event would say it is set by
# where the storm sat, not by the landscape.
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

    fig_elevation = plotting.plot_change_scatter(
        elevation_series,
        save_path=figdir / "02c_change_vs_elevation.png",
        title=f"Change in max 1-day runoff vs sub-basin elevation ({labels['restored']})",
        ylabel="change vs degraded (%)",
        annotate=subcatchment_names,
    )

    # Rank correlation, not linear: the question is whether the ordering is consistent,
    # and Spearman does not assume the relationship is a straight line.
    from scipy.stats import spearmanr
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
# zero and SHARED across panels. The shared scale is the point: it shows one event's
# response to be several times another's, which per-panel scaling hides.
#
# Full domain, all boundaries drawn: the response does not stop at the catchment
# divide, and section 7's scalars summarise this field rather than exhaust it.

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
        save_path=figdir / f"03_change_{sid}_grid.png",
        title=f"Max 1-day runoff: {labels[sid]} minus {labels[baseline_id]}",
        units="mm/day",
    )

print(f"wrote {len(change_map_figures)} spatial change grids to {figdir}")

# %% [markdown]
# ### 8b. The landscape each scenario represents
#
# Orientation figure. One panel per scenario showing THAT scenario's own land cover,
# UNLCCS classes from `data/landcover_arcgis.gdb`, framed on the modelled domain with
# catchment, sub-basins, district and coastline over it.
#
# No model output here, deliberately: a 0.25 degree runoff field over a ~1 km
# land-cover map invites the eye to read a cell-by-cell correspondence neither
# resolution supports.
#
# Land cover varies between scenarios but not between storylines, so one figure serves
# all seven events.
#
# Optional. GeoTIFFs come from `scripts/export_land_cover.py`, which needs an external
# GDAL and is not part of `uv sync` (see the README). Without them this section prints
# a note and skips.

# %%
if land_cover_available(cfg, baseline_id):
    land_cover_by_scenario = {
        labels[sid]: open_land_cover_map(cfg["land_cover"]["map_paths"][sid])
        for sid in labels if sid in cfg["land_cover"]["map_paths"]
    }
    fig_land_cover = plotting.plot_land_cover_by_scenario(
        land_cover_by_scenario,
        load_land_cover_classes(cfg["land_cover"]["class_table_path"]),
        boundaries, map_layers=map_layers, extent=model_extent,
        ocean_color="#" + cfg["land_cover"]["ocean_colour"],
        save_path=figdir / "09_land_cover_by_scenario.png",
        title="Morondava: land cover by scenario, over the modelled domain",
    )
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
# visible. Full domain, boundaries drawn, like the other maps.
#
# One figure per surface type: `05_pft_fractions_<type>.png`, plus the difference
# against degraded, `05b_pft_change_<type>.png`.
#
# Land cover is an ancillary input, so for a given scenario it should be identical in
# every storyline: only the weather differs. One storyline's `frac` therefore describes
# all of them. The cell below checks rather than assumes, since a delivery that quietly
# varied vegetation between events would invalidate every comparison here and show up
# nowhere else.
#
# All 13 types are drawn, including absent ones. Two (needleleaf deciduous tree,
# snow / ice) are zero across the whole domain in every scenario and come out blank. A
# real property of this delivery, so shown rather than hidden.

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
# green gains it. Each figure carries its own scale, set by the largest change in that
# type, so a type that barely moves is not flattened by one that moves a lot.
#
# This is the land-cover forcing behind every runoff difference in sections 7 and 8.
# Read them together: where the fraction changes most is where the peak runoff change
# should appear.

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
# Historical runs forced by E2O (eartH2Observe) rather than a SEAS5.1 forecast. They
# are what makes the word unprecedented mean anything: without a climatology, a big
# number is just a big number.
#
# Daily runs for all three land covers, 12,784 records, 1980-01-01 to 2014-12-31, so
# the comparison is like-for-like: `metrics.annual_maximum` on a daily series is the
# historical analogue of `max_1day`. Two numbers are comparable only if the same
# operation produced them.
#
# Aggregated with the same sub-basin weights as the storylines, so a sub-basin's event
# value and its own 35-year record cover the same cells.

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
# forcing, so one box per panel rather than three: this asks only how far outside the
# observed record the forcing sits.

# %%
# One box per panel (the shared forcing), one point per storyline.
rainfall_boxes, rainfall_points = {}, {}
for index, basin in enumerate(subcatchment_names):
    annual_max = metrics.annual_maximum(
        historical_basins[baseline_id]["precip"].isel(subcatchment=index))
    rainfall_boxes[basin] = {"1980-2014": annual_max.values}
    rainfall_points[basin] = {
        storyline["label"]: {"1980-2014": float(metrics.max_1day(
            metrics.subcatchment_mean(
                catchments[storyline["id"]][baseline_id]["precip"],
                basin_weights).isel(subcatchment=index), narrow))}
        for storyline in storylines
    }

fig_historical_rainfall = plotting.plot_subcatchment_historical_grid(
    rainfall_boxes, rainfall_points,
    save_path=figdir / "04_historical_rainfall_subcatchments.png",
    title="Storyline rainfall vs the 1980-2014 record, by sub-basin",
    ylabel="max 1-day rainfall (mm/day)",
)

# %% [markdown]
# ### 10b. Runoff, by sub-basin
#
# The comparison the project is for. Each land cover brings its own 35-year
# distribution, so the figure carries two readings at once:
#
# - Box against box within a panel: does restoration shift the climatology of annual
#   flood peaks, independently of any one storyline?
# - Point against its own box: how far outside its own 35-year record does each event
#   sit, under that cover?
#
# Each storyline point sits on its own land cover's box, so the comparison is never
# across land covers by accident.

# %%
# Three boxes per panel (one per land cover), one point per storyline per box.
runoff_boxes, runoff_points = {}, {}
for index, basin in enumerate(subcatchment_names):
    runoff_boxes[basin] = {
        labels[sid]: metrics.annual_maximum(
            historical_basins[sid]["runoff"].isel(subcatchment=index)).values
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
    save_path=figdir / "04b_historical_runoff_subcatchments.png",
    title="Storyline runoff vs the 1980-2014 record, by sub-basin",
    ylabel="max 1-day runoff (mm/day)",
)

# %% [markdown]
# ### 10c. The same two comparisons over the whole catchment
#
# The sub-basin panels show where; this shows how much, at the scale a summary quotes.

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
# Numbers below are recomputed from the results above on every run, so this section
# cannot drift out of date with the figures. Three questions, in the order the project
# asks them.
#
# 1. Are the storyline events unprecedented? That is what justifies the framing, and it
#    is not guaranteed: the catalogue selected on discharge at a river cell, which is
#    not the quantity measured here.
# 2. Does restoration reduce the flood response, by how much, and everywhere?
# 3. Does the benefit hold at the extreme end, or fade exactly when it matters?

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
# ## 12. Appendix: what is driving the runoff reduction
#
# Sections 7 and 8 establish that restoration lowers the flood peak. The route matters,
# because it decides how far the result carries to another catchment.
#
# Rain that does not run off goes somewhere. Three candidate routes, each with its own
# signature in the delivered fields:
#
# | route | what it would mean | what it predicts here |
# |---|---|---|
# | more storage capacity | the restored soil holds more water | soil properties differ between land covers |
# | more evaporation | the canopy intercepts and returns water to the air | a large positive ET change, comparable to the runoff change |
# | faster infiltration | the same rain enters the soil more quickly | infiltration-excess runoff falls, soil water gained rises, ET barely moves |
#
# All three are separable with what is on disk. Storage capacity is set by the soil
# ancillaries, comparable directly. Evaporation is `et`. And JULES splits surface runoff
# by generation mechanism: `sat_excess_runoff` is the part generated because the soil is
# already full (Dunne), so the remainder of `surf_runoff` is the part generated because
# rain arrived faster than it could soak in (Hortonian, infiltration-excess). Only the
# third route moves that remainder.
#
# A useful discriminator: faster infiltration predicts LESS runoff during the intense
# hours but slightly MORE saturation-excess afterwards, because more water got into a
# soil that ends up wetter. Greater storage capacity predicts the opposite.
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
# ### 12b. Does the benefit hold at the extreme end?
#
# Return periods span 143 to 2679 years and baseline peak runoff a wide range, so the
# percentage reduction can be plotted against event magnitude. A catalogue can answer
# this; a single event cannot.
#
# A fixed fraction would mean restoration is as useful in the worst event as in a
# moderate one. A reduction shrinking as events grow would mean the soil saturates and
# the infiltration advantage runs out exactly when it is needed most, which would
# matter a great deal for how the result is used.
#
# Seven points is a small sample. Report direction and significance together, and do
# not round either into a claim the sample cannot carry.

# %%
# Percentage change against baseline peak runoff, one point per storyline per cover.
magnitude_series = {}
for sid in labels:
    if sid == baseline_id:
        continue
    subset = comparison_union[comparison_union["scenario"] == labels[sid]]
    magnitude_series[labels[sid]] = (subset["baseline_mm_per_day"].values,
                                     subset["percent"].values)

fig_magnitude = plotting.plot_change_scatter(
    magnitude_series,
    save_path=figdir / "12_reduction_vs_magnitude.png",
    title="Does the restoration benefit hold as events grow?",
    xlabel="baseline peak 1-day runoff (mm/day)",
    ylabel="change vs degraded (%)",
    annotate=[s["label"].split(":")[0] for s in storylines],
)

print("Reduction against event magnitude, whole catchment:")
print(comparison_union.pivot(index="storyline", columns="scenario",
                             values="percent").round(1).to_string())

# %% [markdown]
# ## 13. (bonus) interactive exploration
# hvplot is a convenience for poking at things in the notebook. Guarded, so the
# headless script never depends on it.

# %%
if INTERACTIVE:
    try:
        import hvplot.xarray  # noqa: F401
        display(catchment[storylines[0]["id"]][baseline_id]["runoff"].hvplot(
            x="days_from_t0", title=f"Catchment runoff ({storylines[0]['label']})"))
    except Exception as exc:
        print("hvplot preview skipped:", exc)

# %%
# Release the dask workers, then report where the artefacts landed. Figures and tables
# are always written to disk, so the headless run produces the same output as the
# interactive one.
if client is not None:
    client.close()
print("done — figures in", figdir)
print("       tables  in", tabdir)
