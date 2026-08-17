"""Fast unit tests for the analysis helpers — synthetic data, no large files.

These lock in the behaviours that are easy to get wrong (the flux/state unit
rule, event-relative windowing, the metric definitions, zero-baseline handling)
so a future edit that breaks them fails loudly.
"""
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from src.io import (load_config, _validate_config, _mask_missing_data_sentinel,
                    _normalise_time_to_period_start, available_scenarios,
                    available_historical_runs, available_storylines,
                    pilot_storyline, open_lsm, open_scenario, load_boundary,
                    load_map_boundaries, analysis_boundary_name)
from src.events import add_days_from_t0, select_window, find_rainfall_peak
from src import metrics


def _series(values, days):
    """A 1-D catchment time series carrying a days_from_t0 coordinate."""
    time = pd.date_range("2011-02-01", periods=len(values))
    da = xr.DataArray(np.asarray(values, float), dims="time",
                      coords={"time": time})
    da = da.assign_coords(days_from_t0=("time", np.asarray(days)))
    da.attrs["units"] = "mm/day"
    return da


@pytest.fixture
def morondava_boundaries():
    """Stand-in boundary layers, so map tests do not depend on the shapefiles.

    Mirrors the real structure: two sub-basins, their union as the catchment, and
    a district that overlaps but does not coincide with either.
    """
    import geopandas as gpd
    import shapely

    west = shapely.box(43.5, -21.5, 44.5, -19.7)
    east = shapely.box(44.5, -21.5, 45.5, -19.7)
    return {
        "catchment": gpd.GeoDataFrame(
            geometry=[shapely.union_all([west, east])], crs="EPSG:4326"),
        "subcatchments": gpd.GeoDataFrame(
            {"HYBAS_ID": [1, 2]}, geometry=[west, east], crs="EPSG:4326"),
        "municipal": gpd.GeoDataFrame(
            {"shapeName": ["Morondava"]},
            geometry=[shapely.box(43.9, -21.1, 44.8, -19.9)], crs="EPSG:4326"),
    }


def _monthly_series(values, start="1980-01-01"):
    """A 1-D monthly series — what the historical run looks like."""
    time = pd.date_range(start, periods=len(values), freq="MS")
    da = xr.DataArray(np.asarray(values, float), dims="time",
                      coords={"time": time})
    da.attrs["units"] = "mm/day"
    return da


# --- config ---------------------------------------------------------------
def test_config_loads_and_validates():
    cfg = load_config()
    assert sum(s.get("is_baseline", False) for s in cfg["scenarios"]) == 1
    assert cfg["variables"]["runoff"]["kind"] == "flux"
    assert cfg["variables"]["soil_moisture"]["kind"] == "state"  # not *86400


def test_validation_rejects_two_baselines():
    cfg = load_config()
    cfg["scenarios"][1]["is_baseline"] = True
    with pytest.raises(ValueError, match="is_baseline"):
        _validate_config(cfg)


def test_unavailable_scenarios_are_skipped_not_required():
    """A scenario that has not been delivered must not block the whole pipeline.

    The July 2026 delivery withdrew the two afforestation runs; the config still
    lists them so the 5-land-cover experiment stays described in one place. No
    storyline names a file for them, and that must not be an error.
    """
    cfg = load_config()
    available = {s["id"] for s in available_scenarios(cfg)}
    listed = {s["id"] for s in cfg["scenarios"]}
    assert available < listed, "expected some scenarios to be undelivered"
    # Undelivered land covers appear in no storyline's `runs`, yet validation passed
    # in load_config above — that IS the behaviour under test.
    undelivered = listed - available
    for storyline in cfg["storylines"]:
        assert not (undelivered & set(storyline["run_paths"]))


def test_unavailable_storylines_are_skipped_not_required():
    """An undelivered event must not block the pipeline.

    Deliberately SYNTHETIC: it marks a delivered storyline unavailable and strips its
    runs, rather than relying on one being undelivered in the real config. All seven
    catalogue events are in hand as of 2026-08-05, so a test written against the
    delivery would have started passing vacuously (or failing) the moment they landed,
    which is exactly when the skip mechanism stops being exercised and starts being
    assumed. The mechanism has to keep working for the next delivery gap.
    """
    cfg = load_config()
    victim = available_storylines(cfg)[-1]
    victim["available"] = False
    victim["run_paths"] = {}
    victim.pop("runs", None)

    # Skipped by the loader...
    assert victim["id"] not in {s["id"] for s in available_storylines(cfg)}
    # ...not existence-checked by validation, even though it now names no files...
    _validate_config(cfg)
    # ...and refused by name rather than opening the wrong file.
    with pytest.raises(FileNotFoundError, match="available: false"):
        open_scenario(cfg, "degraded", victim["id"])


def test_available_storylines_excludes_the_pilot_by_default():
    """The pilot is a superseded realisation, not one of the seven catalogue events.

    Notebook 02 iterates the catalogue and must not silently pick it up; notebook 01
    asks for it by flag.
    """
    cfg = load_config()
    catalogue = {s["id"] for s in available_storylines(cfg)}
    with_pilot = {s["id"] for s in available_storylines(cfg, include_pilot=True)}
    assert with_pilot - catalogue == {pilot_storyline(cfg)["id"]}
    assert not any(s.get("is_pilot") for s in available_storylines(cfg))


def test_every_available_storyline_names_every_available_scenario():
    """A run is a (land cover, event) pair, so the config must name all of them.

    This is the check that catches a delivery arriving with one land cover missing
    for one event, which would otherwise surface as a KeyError deep in a notebook.
    """
    cfg = load_config()
    scenario_ids = {s["id"] for s in available_scenarios(cfg)}
    for storyline in available_storylines(cfg, include_pilot=True):
        assert scenario_ids <= set(storyline["run_paths"]), storyline["id"]
        for path in storyline["run_paths"].values():
            assert path.exists(), path


def test_validation_rejects_a_storyline_missing_a_delivered_scenario():
    cfg = load_config()
    storyline = available_storylines(cfg)[0]
    storyline["run_paths"].pop("restored")
    with pytest.raises(ValueError, match="names no file for scenario"):
        _validate_config(cfg)


def test_validation_rejects_unavailable_baseline():
    """If the baseline is undelivered there is nothing to compare against."""
    cfg = load_config()
    for scenario in cfg["scenarios"]:
        if scenario.get("is_baseline"):
            scenario["available"] = False
    with pytest.raises(ValueError, match="nothing to compare"):
        _validate_config(cfg)


def test_historical_runs_declare_a_known_resolution():
    cfg = load_config()
    for run in cfg["historical"]["runs"]:
        assert run["resolution"] in {"daily", "monthly"}


def test_dump_sensitivity_runs_reference_real_scenarios():
    """A typo in scenario_id or dump_from would silently compare the wrong pair.

    The decomposition subtracts one run from another, so a bad id does not raise —
    it produces a plausible number attributed to the wrong land cover. Hence the
    validator checks the references, and this locks that in.
    """
    cfg = load_config()
    scenario_ids = {s["id"] for s in cfg["scenarios"]}
    for run in cfg.get("dump_sensitivity", []):
        assert run["scenario_id"] in scenario_ids
        assert run["dump_from"] in scenario_ids
        assert run["scenario_id"] != run["dump_from"], (
            "borrowing your own dump is just the main scenario run"
        )


def test_validation_rejects_unknown_dump_sensitivity_scenario():
    cfg = load_config()
    cfg["dump_sensitivity"][0]["scenario_id"] = "not_a_scenario"
    with pytest.raises(ValueError, match="not a known scenario id"):
        _validate_config(cfg)


# --- boundaries -----------------------------------------------------------
def test_exactly_one_boundary_layer_is_the_analysis_unit():
    """Which polygon the numbers are computed over must be unambiguous."""
    cfg = load_config()
    roles = [layer.get("role") for layer in cfg["boundaries"]["layers"].values()]
    assert roles.count("analysis") == 1
    assert analysis_boundary_name(cfg) == "catchment"


def test_validation_rejects_two_analysis_boundaries():
    cfg = load_config()
    cfg["boundaries"]["layers"]["municipal"]["role"] = "analysis"
    with pytest.raises(ValueError, match="role: analysis"):
        _validate_config(cfg)


def test_validation_rejects_unknown_clip_method():
    """A typo here would change every reported number without failing."""
    cfg = load_config()
    cfg["boundaries"]["clip_method"] = "all_touched"
    with pytest.raises(ValueError, match="clip_method"):
        _validate_config(cfg)


def test_dissolve_merges_features_without_losing_area():
    """The catchment is the union of the sub-basins, and loses none of them."""
    cfg = load_config()
    path = cfg["boundaries"]["layers"]["subcatchments"]["path"]

    parts = load_boundary(path)
    whole = load_boundary(path, dissolve=True).geometry.iloc[0]

    assert len(parts) > 1, "expected several sub-basins to merge"
    # Not `whole.covers(part)`: on shared boundaries that predicate is defeated by
    # floating-point vertex mismatch and returns False for a perfectly good union.
    # Zero difference AREA is the claim that actually matters.
    for part in parts.geometry:
        assert part.difference(whole).area == 0.0

    # Square degrees, via shapely rather than GeoSeries.area, which warns about a
    # geographic CRS. Fine for a conservation check: we compare the union against
    # its own parts, we do not report an area.
    assert whole.area == pytest.approx(
        sum(geom.area for geom in parts.geometry), rel=1e-3)


def test_dissolve_fills_the_sliver_gaps_between_sub_basins():
    """Adjacent HydroBASINS polygons do not share edges exactly, leaving holes.

    Unrepaired, the union carries 63 hairline interior rings. They are far too
    small to change which grid cells are selected today, but they clutter every map
    and a larger one in a future delivery could exclude a cell centre. Filling them
    is a documented repair, so this locks in both the repair and its reporting.
    """
    cfg = load_config()
    path = cfg["boundaries"]["layers"]["subcatchments"]["path"]
    whole = load_boundary(path, dissolve=True)

    assert whole.attrs["sliver_holes_filled"] > 0, "expected slivers to repair"
    assert len(whole.geometry.iloc[0].interiors) == 0


def test_dissolve_keeps_a_hole_too_big_to_be_a_sliver():
    """A real interior feature must survive; only topology noise is filled."""
    import geopandas as gpd
    import shapely
    from src.io import _fill_sliver_holes, _MAX_SLIVER_AREA_DEG2

    side = 4 * _MAX_SLIVER_AREA_DEG2 ** 0.5      # a hole well above the threshold
    with_hole = shapely.Polygon(
        shapely.box(0, 0, 1, 1).exterior,
        [shapely.box(0.4, 0.4, 0.4 + side, 0.4 + side).exterior])

    filled, n = _fill_sliver_holes(with_hole)
    assert n == 0
    assert len(filled.interiors) == 1
    assert isinstance(gpd.GeoDataFrame(geometry=[filled]), gpd.GeoDataFrame)


def test_load_map_boundaries_returns_every_configured_layer():
    cfg = load_config()
    boundaries = load_map_boundaries(cfg)
    assert set(boundaries) == set(cfg["boundaries"]["layers"])
    # The name filter on the district must actually select, not pass everything.
    assert len(boundaries["municipal"]) == 1
    assert boundaries["municipal"].iloc[0]["shapeName"] == "Morondava"
    # Same file, different reduction: one catchment, several sub-basins.
    assert len(boundaries["catchment"]) == 1
    assert len(boundaries["subcatchments"]) > 1


def test_missing_boundary_feature_fails_loudly():
    """An empty selection would clip to zero cells and surface much later."""
    cfg = load_config()
    path = cfg["boundaries"]["layers"]["municipal"]["path"]
    with pytest.raises(ValueError, match="no boundary feature"):
        load_boundary(path, name_field="shapeName", name_value="Nowhere")


def test_dump_sensitivity_metrics_returns_the_four_named_metrics():
    """A convenience bundle, not a new definition — every value must match calling
    the four metric functions directly, which is what the decomposition needs to
    stay comparable to notebook 01's.
    """
    runoff = _series([0, 2, 5, 1, 0], days=[-2, -1, 0, 1, 2])
    soil_moisture = _series([10, 12, 14, 11, 9], days=[-2, -1, 0, 1, 2])
    window = [-2, 2]

    result = metrics.dump_sensitivity_metrics(runoff, soil_moisture, window)

    assert set(result) == {"max_1day_runoff", "max_3day_runoff",
                           "event_total_runoff_mm", "antecedent_soil_moisture_mm"}
    assert float(result["max_1day_runoff"]) == float(metrics.max_1day(runoff, window))
    assert float(result["max_3day_runoff"]) == float(
        metrics.max_rolling_3day(runoff, window))
    assert float(result["event_total_runoff_mm"]) == float(
        metrics.event_total(runoff, window))
    assert float(result["antecedent_soil_moisture_mm"]) == float(
        metrics.antecedent_soil_moisture(soil_moisture, days_before=abs(window[0])))


def test_dump_sensitivity_metrics_works_on_a_per_subbasin_series():
    """Must reduce over time only, unchanged, on a (time, subcatchment) series —
    that is what lets notebook 02 call it once for the union and once per basin.
    """
    runoff = xr.concat(
        [_series([0, 2, 5, 1, 0], days=[-2, -1, 0, 1, 2]),
         _series([0, 1, 8, 2, 0], days=[-2, -1, 0, 1, 2])],
        dim="subcatchment").assign_coords(subcatchment=["SB1", "SB2"])
    soil_moisture = xr.concat(
        [_series([10, 12, 14, 11, 9], days=[-2, -1, 0, 1, 2]),
         _series([20, 22, 24, 21, 19], days=[-2, -1, 0, 1, 2])],
        dim="subcatchment").assign_coords(subcatchment=["SB1", "SB2"])

    result = metrics.dump_sensitivity_metrics(runoff, soil_moisture, [-2, 2])

    assert result["max_1day_runoff"].sizes == {"subcatchment": 2}
    assert list(result["max_1day_runoff"].values) == [5.0, 8.0]
    assert list(result["event_total_runoff_mm"].values) == [8.0, 11.0]


def test_decompose_land_cover_effect_parts_sum_to_the_total():
    """land_cover + initial_state == total, by construction — the whole point.

    If these ever stop summing, the decomposition is not a decomposition and the
    notebook's attribution claim is void.
    """
    split = metrics.decompose_land_cover_effect(
        baseline_value=100.0, common_dump_value=95.0, own_dump_value=94.0)
    assert split["total"] == pytest.approx(-6.0)
    assert split["land_cover"] == pytest.approx(-5.0)
    assert split["initial_state"] == pytest.approx(-1.0)
    assert split["land_cover"] + split["initial_state"] == pytest.approx(split["total"])
    # Percentages are relative to the BASELINE, so they add up the same way.
    assert split["total_pct"] == pytest.approx(-6.0)
    assert (split["land_cover_pct"] + split["initial_state_pct"]
            == pytest.approx(split["total_pct"]))


def test_decompose_handles_opposing_contributions():
    """The parts may have opposite signs — that is a finding, not an error.

    Antecedent soil moisture behaves exactly this way: restored cover raises it,
    while the drier restored spin-up lowers it.
    """
    split = metrics.decompose_land_cover_effect(
        baseline_value=800.0, common_dump_value=810.0, own_dump_value=802.0)
    assert split["land_cover"] > 0 and split["initial_state"] < 0
    assert split["land_cover"] + split["initial_state"] == pytest.approx(split["total"])


def test_historical_runs_filter_by_resolution():
    """The filter is what keeps callers from silently getting the wrong cadence.

    Deliberately asserts the MECHANISM, not the current inventory, so that
    delivering another historical run does not break this test.
    """
    cfg = load_config()
    for resolution in ("daily", "monthly"):
        runs = available_historical_runs(cfg, resolution=resolution)
        assert all(r["resolution"] == resolution for r in runs)
        assert all(r.get("available", True) for r in runs)

    everything = available_historical_runs(cfg)
    by_resolution = (available_historical_runs(cfg, resolution="daily")
                     + available_historical_runs(cfg, resolution="monthly"))
    assert len(everything) == len(by_resolution), "a run has an unknown resolution"


def test_every_available_scenario_has_a_daily_historical_run():
    """Each delivered land cover needs its own historical distribution.

    The like-for-like comparison in the notebook puts a storyline value against the
    35-year record for the SAME land cover, and DAILY is what makes the two
    commensurable — a monthly mean cannot resolve a single-day flood peak. If a
    scenario is delivered without its historical counterpart, that comparison
    silently falls back to another land cover's climatology, so assert the pairing.
    """
    cfg = load_config()
    daily_runs = {r["scenario_id"]
                  for r in available_historical_runs(cfg, resolution="daily")}
    for scenario in available_scenarios(cfg):
        assert scenario["id"] in daily_runs, (
            f"scenario {scenario['id']!r} is delivered but has no daily historical "
            f"run; available daily runs: {sorted(daily_runs)}"
        )


# --- unit conversion ------------------------------------------------------
def _tiny_lsm_file(tmp_path, **variables):
    """Write a minimal JULES-shaped NetCDF: end-of-period stamps plus time_bounds."""
    n = len(next(iter(variables.values())))
    stamps = pd.date_range("2011-02-17", periods=n)
    ds = xr.Dataset(
        {name: ("time", np.asarray(values, float))
         for name, values in variables.items()},
        coords={"time": stamps},
    )
    ds["time_bounds"] = (
        ("time", "nt"),
        np.stack([stamps - pd.Timedelta(days=1), stamps], axis=1),
    )
    path = tmp_path / "tiny.nc"
    ds.to_netcdf(path)
    return path


def test_et_is_derived_from_latent_heat(tmp_path):
    """ET = latent_heat / lambda, THEN x86400 — checked through open_lsm itself.

    245.4 W m-2 / 2454000 J kg-1 = 1e-4 kg m-2 s-1 = 8.64 mm/day. Round numbers
    chosen so the expected answer can be verified by eye.
    """
    cfg = load_config()
    assert cfg["variables"]["et"]["var"] == "latent_heat"

    path = _tiny_lsm_file(tmp_path, latent_heat=[245.4], runoff=[1e-4])
    out = open_lsm(path, cfg["variables"], constants=cfg["constants"])

    assert float(out["et"][0]) == pytest.approx(8.64)
    assert out["et"].attrs["units"] == "mm/day"
    assert out["et"].attrs["source_var"] == "latent_heat"
    # A plain flux gets x86400 only — no division.
    assert float(out["runoff"][0]) == pytest.approx(8.64)


def test_state_variables_are_not_scaled(tmp_path):
    """smc_tot is kg m-2 == mm ALREADY. Multiplying it by 86400 is the classic bug."""
    cfg = load_config()
    path = _tiny_lsm_file(tmp_path, smc_tot=[137.0])
    out = open_lsm(path, cfg["variables"], constants=cfg["constants"])
    assert float(out["soil_moisture"][0]) == pytest.approx(137.0)
    assert out["soil_moisture"].attrs["units"] == "mm"


def test_open_lsm_masks_the_ancillary_sentinel(tmp_path):
    cfg = load_config()
    path = _tiny_lsm_file(tmp_path, runoff=[1e-4, -1e10])
    out = open_lsm(path, cfg["variables"], constants=cfg["constants"])
    assert float(out["runoff"][0]) == pytest.approx(8.64)
    assert np.isnan(out["runoff"][1])


def test_unknown_divide_by_constant_fails_loudly(tmp_path):
    cfg = load_config()
    variables = {"et": {"var": "latent_heat", "kind": "flux",
                        "units_out": "mm/day", "divide_by": "not_a_constant"}}
    path = _tiny_lsm_file(tmp_path, latent_heat=[245.4])
    with pytest.raises(KeyError, match="not_a_constant"):
        open_lsm(path, variables, constants=cfg["constants"])


def test_missing_data_sentinel_is_masked():
    """-1e10 is NOT the declared fill value (-1e20), so it must be masked by hand."""
    da = xr.DataArray([1.5, -1e10, -1e20, 0.0], dims="x")
    masked = _mask_missing_data_sentinel(da, -1.0e9)
    assert float(masked[0]) == 1.5
    assert np.isnan(masked[1]), "the -1e10 ancillary sentinel must be masked"
    assert np.isnan(masked[2])
    assert float(masked[3]) == 0.0, "a genuine zero must survive"


# --- time axis ------------------------------------------------------------
def test_time_normalises_to_period_start_for_monthly():
    """JULES stamps at period END; a fixed one-day shift would be wrong for months."""
    stamps = pd.to_datetime(["1980-02-01", "1980-03-01"])
    starts = pd.to_datetime(["1980-01-01", "1980-02-01"])
    ends = pd.to_datetime(["1980-02-01", "1980-03-01"])
    ds = xr.Dataset(
        {"time_bounds": (("time", "nt"), np.stack([starts, ends], axis=1))},
        coords={"time": stamps},
    )
    out = _normalise_time_to_period_start(ds)
    assert list(pd.to_datetime(out["time"].values)) == list(starts)


def test_time_normalisation_refuses_to_guess():
    """Without time_bounds the averaging period is unknown — fail, don't assume."""
    ds = xr.Dataset(coords={"time": pd.to_datetime(["1980-02-01", "1980-03-01"])})
    with pytest.raises(ValueError, match="time_bounds"):
        _normalise_time_to_period_start(ds)


# --- event-relative time --------------------------------------------------
def test_add_days_from_t0():
    time = pd.date_range("2011-02-14", periods=5)
    da = xr.DataArray(np.arange(5), dims="time", coords={"time": time})
    out = add_days_from_t0(da, "2011-02-16")
    assert list(out["days_from_t0"].values) == [-2, -1, 0, 1, 2]


def test_select_window_is_inclusive():
    da = _series(np.arange(11), days=np.arange(-5, 6))
    win = select_window(da, [-2, 3])
    assert list(win["days_from_t0"].values) == [-2, -1, 0, 1, 2, 3]


def test_find_rainfall_peak_region_restricted():
    field = xr.DataArray(
        np.array([[[1.0]], [[9.0]], [[2.0]]]), dims=("time", "y", "x"),
        coords={"time": pd.date_range("2011-02-15", periods=3)})
    date, value = find_rainfall_peak(field, reduce="max")
    assert value == 9.0
    assert str(date) == "2011-02-16"


# --- metrics --------------------------------------------------------------
def test_max_1day_and_event_total():
    da = _series([0, 2, 5, 1, 0], days=[-2, -1, 0, 1, 2])
    assert float(metrics.max_1day(da, [-2, 2])) == 5.0
    assert float(metrics.event_total(da, [-2, 2])) == 8.0  # sum of mm/day -> mm


def test_rolling_3day_is_centred():
    da = _series([0, 0, 9, 0, 0], days=[-2, -1, 0, 1, 2])
    assert float(metrics.max_rolling_3day(da, [-2, 2])) == pytest.approx(3.0)


def test_peak_timing_flat_series_is_nan():
    flat = _series([0, 0, 0, 0, 0], days=[-2, -1, 0, 1, 2])
    assert np.isnan(metrics.peak_timing_and_lag(flat, [-2, 2])["lag_days"])
    peaked = _series([0, 0, 1, 5, 0], days=[-2, -1, 0, 1, 2])
    assert metrics.peak_timing_and_lag(peaked, [-2, 2])["lag_days"] == 1


def test_compare_to_baseline_handles_zero():
    absolute, percent = metrics.compare_to_baseline(0.0, 0.0)
    assert absolute == 0.0 and np.isnan(percent)
    absolute, percent = metrics.compare_to_baseline(3.0, 2.0)
    assert absolute == 1.0 and percent == pytest.approx(50.0)


# --- time resolution ------------------------------------------------------
def test_infer_time_step():
    assert metrics.infer_time_step(_series([1, 2, 3], days=[-1, 0, 1])) == "daily"
    assert metrics.infer_time_step(_monthly_series([1, 2, 3, 4])) == "monthly"


def test_infer_time_step_rejects_unknown_spacing():
    time = pd.date_range("1980-01-01", periods=4, freq="6h")
    da = xr.DataArray([1.0, 2, 3, 4], dims="time", coords={"time": time})
    with pytest.raises(ValueError, match="unrecognised time step"):
        metrics.infer_time_step(da)


def test_daily_only_metrics_refuse_monthly_data():
    """A 'max 1-day runoff' from monthly means would be plausible and wrong."""
    monthly = _monthly_series([1.0, 5.0, 2.0, 8.0, 3.0])
    monthly = monthly.assign_coords(days_from_t0=("time", [-60, -30, 0, 30, 60]))
    for name in ("max_1day", "max_rolling_3day"):
        with pytest.raises(ValueError, match="needs daily data"):
            getattr(metrics, name)(monthly, [-60, 60])
    with pytest.raises(ValueError, match="needs daily data"):
        metrics.peak_timing_and_lag(monthly, [-60, 60])


def test_annual_maximum_rolling_matches_the_storyline_definition():
    """The historical 3-day metric must be the SAME operation as max_rolling_3day.

    A storyline value and a historical distribution are only comparable if one
    function's definition matches the other's. Here a lone spike of 9 in an
    otherwise-zero year must give 3.0 under BOTH — the centred 3-day mean.
    """
    values = np.zeros(365)
    values[100] = 9.0
    time = pd.date_range("1980-01-01", periods=365, freq="D")
    daily = xr.DataArray(values, dims="time", coords={"time": time})
    daily.attrs["units"] = "mm/day"

    historical = metrics.annual_maximum_rolling(daily, window_days=3)
    assert float(historical.sel(year=1980)) == pytest.approx(3.0)

    # The storyline-side function, given the same spike, must agree.
    windowed = daily.assign_coords(
        days_from_t0=("time", np.arange(365) - 100))
    storyline = float(metrics.max_rolling_3day(windowed, [-30, 30]))
    assert storyline == pytest.approx(float(historical.sel(year=1980)))


def test_annual_maximum_rolling_refuses_monthly_data():
    monthly = _monthly_series(np.arange(36, dtype=float))
    with pytest.raises(ValueError, match="needs daily data"):
        metrics.annual_maximum_rolling(monthly)


def test_monthly_metrics_work_on_monthly_data():
    """36 months = 3 years; annual maximum and DJF mean are both legitimate here."""
    values = np.arange(36, dtype=float)
    monthly = _monthly_series(values)          # 1980-01 .. 1982-12

    annual = metrics.annual_maximum(monthly)
    assert list(annual["year"].values) == [1980, 1981, 1982]
    assert list(annual.values) == [11.0, 23.0, 35.0]   # last month of each year

    djf = metrics.seasonal_mean(monthly, season="DJF")
    # 1980 DJF = Jan(0), Feb(1), Dec(11) -> mean 4.0 (see the docstring's caveat
    # about December grouping with the preceding rather than following year).
    assert float(djf.sel(year=1980)) == pytest.approx(4.0)


# --- plotting ------------------------------------------------------------
def test_historical_context_axis_handles_negative_values():
    """ET is negative over Morondava; a multiplicative headroom would invert the axis."""
    from src import plotting
    series = _monthly_series([-3.0, -2.5, -2.0, -1.5])
    fig = plotting.plot_historical_context(series, storyline_value=-2.0)
    bottom, top = fig.axes[0].get_ylim()
    assert bottom < top, "axis must not be inverted"
    assert bottom <= -3.0 and top >= -1.5, "all data must be visible"
    assert bottom <= -2.0 <= top, "the storyline line must be inside the axis"


def test_historical_boxplot_separates_points_sharing_one_box():
    """Several scenarios against one distribution must not stack on identical x."""
    from src import plotting
    fig = plotting.plot_historical_boxplot(
        [1.0, 2.0, 3.0],
        {"degraded": 9.0, "restored": 8.0, "multi-use": 7.0},
    )
    scatter_x = [float(c.get_offsets()[0][0]) for c in fig.axes[0].collections]
    assert len(scatter_x) == 3
    assert len(set(scatter_x)) == 3, f"points overlap at {scatter_x}"


def test_historical_boxplot_matches_points_to_their_own_box():
    """When a scenario has its own distribution, its point belongs on that box."""
    from src import plotting
    fig = plotting.plot_historical_boxplot(
        {"degraded": [1.0, 2.0], "restored": [3.0, 4.0]},
        {"restored": 9.0},
    )
    scatter_x = [float(c.get_offsets()[0][0]) for c in fig.axes[0].collections]
    assert scatter_x == [1.0], "the restored point must sit on the restored box"


def _categorical_field(values):
    """A 2-D integer-coded field with the 2-D lat/lon the map functions expect."""
    values = np.asarray(values, dtype=float)
    ny, nx = values.shape
    lon, lat = np.meshgrid(np.linspace(43.9, 44.8, nx),
                           np.linspace(-21.1, -19.9, ny))
    return xr.DataArray(values, dims=("y", "x"),
                        coords={"latitude": (("y", "x"), lat),
                                "longitude": (("y", "x"), lon)})


def test_model_domain_extent_is_cell_edges_not_centres():
    """A map framed on it must show whole grid boxes, not half-clipped ones."""
    from src.io import model_domain_extent
    lon, lat = np.meshgrid(np.array([43.0, 43.25, 43.5]),
                           np.array([-21.0, -20.75]))
    grid = xr.DataArray(np.zeros(lon.shape), dims=("y", "x"),
                        coords={"latitude": (("y", "x"), lat),
                                "longitude": (("y", "x"), lon)})

    # Half a 0.25 degree cell beyond the outermost centres, on all four sides.
    assert model_domain_extent(grid) == pytest.approx(
        [42.875, 43.625, -21.125, -20.625])
    # The margin widens it symmetrically.
    assert model_domain_extent(grid, margin=0.5) == pytest.approx(
        [42.375, 44.125, -21.625, -20.125])


def _land_cover_field(values, lon0=43.0, lat0=-21.0, step=0.5):
    """A 2-D categorical raster with the 1-D lat/lon io.open_land_cover_map gives."""
    values = np.asarray(values, dtype="uint8")
    ny, nx = values.shape
    return xr.DataArray(
        values, dims=("latitude", "longitude"),
        coords={"latitude": lat0 + step * np.arange(ny),
                "longitude": lon0 + step * np.arange(nx)})


@pytest.fixture
def land_cover_classes():
    """A three-class stand-in for data/derived/land_cover_classes.csv."""
    return pd.DataFrame({
        "code": [1, 2, 3],
        "class_name": ["Grassland", "Tree cover", "Bare areas"],
        "colour": ["FFB432", "006400", "FFF5D7"],
    })


def test_land_cover_panels_one_per_scenario(morondava_boundaries,
                                            land_cover_classes):
    """One panel per scenario, each drawing that scenario's OWN raster."""
    from src import plotting
    fields = {"degraded": _land_cover_field([[1, 1], [1, 2]]),
              "restored": _land_cover_field([[2, 2], [1, 2]]),
              "multi-use": _land_cover_field([[1, 2], [3, 2]])}
    fig = plotting.plot_land_cover_by_scenario(
        fields, land_cover_classes, morondava_boundaries)
    assert len(fig.axes) == 3, "expected one map axis per scenario"


def test_land_cover_legend_covers_the_union_across_panels(morondava_boundaries,
                                                          land_cover_classes):
    """A class only one scenario has must still be in the legend.

    Otherwise a reader cannot tell whether a colour is absent from a panel or was
    never in the figure. Code 3 appears in the third panel only.
    """
    from src import plotting
    fields = {"degraded": _land_cover_field([[1, 1], [1, 1]]),
              "restored": _land_cover_field([[2, 2], [2, 2]]),
              "multi-use": _land_cover_field([[3, 3], [3, 3]])}
    fig = plotting.plot_land_cover_by_scenario(
        fields, land_cover_classes, morondava_boundaries)
    labels = [t.get_text() for t in fig.legends[0].get_texts()]

    # Classes first, in code order, then the boundary lines. The figure is read
    # standalone, so the outlines have to be identifiable from it alone.
    assert labels[:3] == ["Grassland", "Tree cover", "Bare areas"]
    assert "Catchment, the analysis unit" in labels[3:]
    assert "Morondava district" in labels[3:]


def test_land_cover_carries_no_model_data(morondava_boundaries,
                                          land_cover_classes):
    """This figure is land cover only: no colourbar, because no model field.

    Regression guard on the 2026-08-03 change. The runoff change field moved to
    03_change_*.png; drawing a 0.25 degree field over a ~1 km land-cover map
    invited a cell-by-cell reading neither resolution supports.
    """
    from src import plotting
    fields = {"degraded": _land_cover_field([[1, 2], [2, 1]])}
    fig = plotting.plot_land_cover_by_scenario(
        fields, land_cover_classes, morondava_boundaries)
    # A colorbar would add a second axes to a one-panel figure.
    assert len(fig.axes) == 1


def test_land_cover_panels_share_one_extent(morondava_boundaries,
                                            land_cover_classes):
    """Panels are only comparable if they show the same ground."""
    from src import plotting
    fields = {"a": _land_cover_field([[1, 2], [2, 1]]),
              "b": _land_cover_field([[2, 1], [1, 2]], lon0=48.0)}
    extent = [43.0, 44.0, -21.0, -20.0]
    fig = plotting.plot_land_cover_by_scenario(
        fields, land_cover_classes, morondava_boundaries, extent=extent)
    for ax in fig.axes:
        assert list(ax.get_extent(crs=ax.projection)) == pytest.approx(extent)


def _blank_map_axes():
    """One bare cartopy axis, for testing what _add_boundaries draws on it."""
    import matplotlib.pyplot as plt
    from src import plotting
    fig = plt.figure()
    return fig, plotting._map_axes(fig, 111)


def test_add_boundaries_draws_every_layer_in_order(morondava_boundaries):
    """One artist per layer, catchment last so it sits on top of the sub-basins."""
    from src import plotting
    _, ax = _blank_map_axes()

    # Coastline off: it is a cartopy feature artist, not a geometry collection, and
    # it needs a network on a cold cache. The polygon layers are what this asserts.
    handles = plotting._add_boundaries(ax, morondava_boundaries, coastline=False)

    assert [h.get_label() for h in handles] == [
        "Morondava district", "Sub-basins", "Catchment, the analysis unit"
    ], "draw order must put the catchment last"
    assert len(ax.collections) == 3, "expected one geometry collection per layer"


def test_catchment_line_is_heavier_than_the_subcatchment_lines(morondava_boundaries):
    """The analysis unit must be the line that reads first. Asserted, not assumed."""
    from src import plotting
    _, ax = _blank_map_axes()
    handles = plotting._add_boundaries(ax, morondava_boundaries, coastline=False)
    by_label = {h.get_label(): h for h in handles}

    assert (by_label["Catchment, the analysis unit"].get_linewidth()
            > by_label["Sub-basins"].get_linewidth())
    # And the config's weights, not just the defaults, must survive the round trip.
    cfg = load_config()
    assert (by_label["Catchment, the analysis unit"].get_linewidth()
            == pytest.approx(cfg["map_layers"]["catchment"]["linewidth"]))


def test_add_boundaries_honours_config_styling(morondava_boundaries):
    """A colour change in config.yaml must reach the figure."""
    from src import plotting
    _, ax = _blank_map_axes()
    handles = plotting._add_boundaries(
        ax, morondava_boundaries, {"catchment": {"colour": "#FF0000"}},
        coastline=False)
    catchment = next(h for h in handles
                     if h.get_label() == "Catchment, the analysis unit")
    assert catchment.get_color() == "#FF0000"
    # Overriding one key must not wipe the rest of that layer's style.
    assert catchment.get_linewidth() > 0


def test_add_boundaries_tolerates_a_missing_layer(morondava_boundaries):
    """A caller may pass a subset; absent layers are skipped, not an error."""
    from src import plotting
    _, ax = _blank_map_axes()
    only_catchment = {"catchment": morondava_boundaries["catchment"]}
    handles = plotting._add_boundaries(ax, only_catchment, coastline=False)
    assert [h.get_label() for h in handles] == ["Catchment, the analysis unit"]


def test_categorical_maps_render_one_panel_per_field(morondava_boundaries):
    """One panel per field, plus a legend entry per category."""
    from src import plotting
    fields = {"domain": _categorical_field([[0, 1], [2, 0]]),
              "zoom": _categorical_field([[0, 0], [0, 0]])}
    fig = plotting.plot_categorical_maps(
        fields, ["unset", "zero", "usable"], morondava_boundaries)
    assert len(fig.axes) == 2, "expected one map axis per field"
    assert len(fig.legends) == 1
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [
        "unset", "zero", "usable"]


@pytest.mark.parametrize("n_panels", [1, 2])
def test_categorical_maps_keep_everything_inside_the_figure(morondava_boundaries,
                                                            n_panels):
    """Nothing may be pushed off the canvas by the reserved-margin arithmetic.

    Regression test for a real bug: matplotlib's constrained-layout ``rect`` is
    (left, bottom, WIDTH, HEIGHT), and passing a "top" as the fourth value put
    the layout region's top edge at 1.10 of the figure — silently clipping the
    suptitle and the axis labels off the top. Checked at both panel counts
    because the margins are converted from inches and so depend on figure width.
    """
    from src import plotting
    fields = {f"panel {i}": _categorical_field([[0, 1], [1, 0]])
              for i in range(n_panels)}
    fig = plotting.plot_categorical_maps(
        fields, ["never", "sometimes"], morondava_boundaries, title="t")
    fig.canvas.draw()

    canvas = fig.bbox
    for ax in fig.axes:
        extent = ax.get_window_extent()
        assert canvas.y0 <= extent.y0 and extent.y1 <= canvas.y1, \
            "a map axis is off the top or bottom of the figure"
        assert canvas.x0 <= extent.x0 and extent.x1 <= canvas.x1, \
            "a map axis is off the side of the figure"

    legend = fig.legends[0].get_window_extent()
    assert canvas.y0 <= legend.y0, "the legend is off the bottom of the figure"
    assert legend.y1 <= fig.axes[0].get_window_extent().y0, \
        "the legend overlaps the map axes"


def test_catchment_mean_is_nan_aware():
    lat = xr.DataArray([[-20.0, -20.0]], dims=("y", "x"))
    da = xr.DataArray([[[3.0, np.nan]]], dims=("time", "y", "x"),
                      coords={"latitude": lat})
    da.attrs["units"] = "mm/day"
    result = metrics.catchment_mean(da)  # returns a (length-1) time series
    assert float(result.isel(time=0)) == pytest.approx(3.0)


# --- sub-basin aggregation ------------------------------------------------
def _tiny_grid(values, lon0=44.0, lat0=-20.0, cell=0.25):
    """A 2 x 2 model-shaped field with 2-D lat/lon coords, like the JULES output."""
    values = np.asarray(values, float)
    n_row, n_col = values.shape
    lon = np.tile(lon0 + cell * np.arange(n_col), (n_row, 1))
    lat = np.tile((lat0 - cell * np.arange(n_row))[:, None], (1, n_col))
    da = xr.DataArray(values, dims=("y", "x"),
                      coords={"longitude": (("y", "x"), lon),
                              "latitude": (("y", "x"), lat)})
    da.attrs["units"] = "mm/day"
    return da


def _basins(boxes, cell=0.25):
    """A GeoDataFrame of sub-basins with the `subcatchment` column the code needs."""
    import geopandas as gpd
    import shapely
    return gpd.GeoDataFrame(
        {"subcatchment": [f"SB{i + 1}" for i in range(len(boxes))]},
        geometry=[shapely.box(*box) for box in boxes], crs="EPSG:4326")


def test_subcatchment_weights_are_the_overlap_area():
    """A basin covering exactly half of one cell must weight it at half its area."""
    field = _tiny_grid([[1.0, 1.0]])
    # Cell 0 is centred on (44.0, -20.0), so its footprint spans 43.875-44.125 in
    # longitude and -20.125 to -19.875 in latitude. This box takes the eastern half
    # of it in longitude, spans it fully in latitude, and stops exactly on cell 1's
    # western edge so it picks up none of that cell.
    weights = metrics.subcatchment_weights(field, _basins([(44.0, -20.5, 44.125, -19.5)]))
    cell_area = 0.25 * 0.25 * np.cos(np.deg2rad(-20.0))
    assert float(weights.isel(subcatchment=0, y=0, x=0)) == pytest.approx(
        cell_area / 2, rel=1e-6)
    assert float(weights.isel(subcatchment=0, y=0, x=1)) == 0.0


def test_subcatchment_weights_split_a_shared_cell_between_basins():
    """Two basins meeting inside one cell each get their share, not the whole cell.

    Footprint intersection would give both of them the entire cell, double-counting
    it; that is the failure mode fractional weighting exists to avoid.
    """
    field = _tiny_grid([[1.0, 1.0]])
    # Together these two tile cell 0's footprint exactly, meeting down its middle.
    west = (43.875, -20.5, 44.0, -19.5)
    east = (44.0, -20.5, 44.125, -19.5)
    weights = metrics.subcatchment_weights(field, _basins([west, east]))
    shared = weights.isel(y=0, x=0).values
    assert shared[0] == pytest.approx(shared[1], rel=1e-6)
    cell_area = 0.25 * 0.25 * np.cos(np.deg2rad(-20.0))
    assert shared.sum() == pytest.approx(cell_area, rel=1e-6)


def test_subcatchment_weights_exclude_nan_cells():
    """Ocean and outside-the-clip cells are NaN and must carry no weight.

    Otherwise a coastal basin's mean would be diluted by sea cells that overlap it
    geometrically but hold no land-surface data.
    """
    field = _tiny_grid([[1.0, np.nan]])
    covers_both = (43.8, -20.4, 44.4, -19.8)
    weights = metrics.subcatchment_weights(field, _basins([covers_both]))
    assert float(weights.isel(subcatchment=0, y=0, x=0)) > 0
    assert float(weights.isel(subcatchment=0, y=0, x=1)) == 0.0


def test_subcatchment_mean_matches_catchment_mean_on_whole_cells():
    """With every cell wholly inside one basin, the two rules must agree.

    They weight differently (overlap area x cos lat vs cos lat), but when every
    overlap is a whole cell the extra factor is constant and divides out. Anchors
    the new path against the one the pilot already trusts.
    """
    field = _tiny_grid([[2.0, 6.0]])
    series = field.expand_dims(time=[np.datetime64("2011-02-16")])
    weights = metrics.subcatchment_weights(
        field, _basins([(43.8, -20.4, 44.4, -19.8)]))
    by_basin = metrics.subcatchment_mean(series, weights)
    assert float(by_basin.isel(subcatchment=0, time=0)) == pytest.approx(
        float(metrics.catchment_mean(series).isel(time=0)), rel=1e-9)


def test_subcatchment_mean_survives_a_basin_with_no_cell_centre():
    """The regression this whole approach exists to prevent.

    Two of the nine Morondava sub-basins are smaller than a 0.25 degree cell and
    contain no cell centre, so centre selection gives them zero cells and a NaN
    metric. Fractional weighting must still return a finite value.
    """
    import shapely
    field = _tiny_grid([[4.0, 9.0]])
    # Wholly inside cell 0's footprint (43.875-44.125, -20.125 to -19.875) and
    # containing neither cell centre.
    tiny = (43.90, -20.10, 43.95, -20.05)
    assert not shapely.box(*tiny).contains(shapely.Point(44.0, -20.0))
    series = field.expand_dims(time=[np.datetime64("2011-02-16")])
    weights = metrics.subcatchment_weights(field, _basins([tiny]))
    value = float(metrics.subcatchment_mean(series, weights).isel(subcatchment=0,
                                                                 time=0))
    assert np.isfinite(value)
    assert value == pytest.approx(4.0)  # only cell 0 overlaps it


def test_subcatchment_parts_sum_to_their_union():
    """The nine basin weight fields must add up to the union's, cell by cell.

    This is what makes a whole-catchment number the aggregate of the sub-basin
    numbers rather than a differently-defined quantity.

    Tolerance, not equality: dissolving the real sub-basins fills 63 hairline
    interior slivers (io._fill_sliver_holes), so the union polygon is very slightly
    larger than the parts. Together those are 0.007% of the catchment.
    """
    cfg = load_config()
    from src.io import load_subcatchments, clip_to_morondava
    boundaries = load_map_boundaries(cfg)
    subcatchments = load_subcatchments(cfg)
    storyline = available_storylines(cfg)[0]
    baseline_id = next(s["id"] for s in cfg["scenarios"] if s.get("is_baseline"))

    clipped = clip_to_morondava(
        open_scenario(cfg, baseline_id, storyline["id"]),
        boundaries[analysis_boundary_name(cfg)],
        method=cfg["boundaries"]["subcatchment_clip_method"])
    field = clipped["runoff"].isel(time=0)

    parts = metrics.subcatchment_weights(field, subcatchments).sum("subcatchment")
    union = metrics.subcatchment_weights(
        field, boundaries[analysis_boundary_name(cfg)].assign(subcatchment=["all"])
    ).isel(subcatchment=0)
    assert float(np.abs(parts - union).max()) < 1e-4
    # And every basin actually draws on some cells, including the two smallest.
    counts = (metrics.subcatchment_weights(field, subcatchments) > 0).sum(("y", "x"))
    assert int(counts.min()) > 0


# --- sub-basin selection --------------------------------------------------
def _selection_cfg(selection):
    """A config whose sub-basin selection is `selection`, everything else real."""
    cfg = load_config()
    cfg["boundaries"]["subcatchment_selection"] = selection
    return cfg


def test_subcatchment_selection_all_keeps_every_basin():
    from src.io import select_subcatchments
    frame = _basins([(43.0 + i, -21.0, 43.5 + i, -20.5) for i in range(3)])
    kept = select_subcatchments(frame, _selection_cfg("all"))
    assert list(kept["subcatchment"]) == ["SB1", "SB2", "SB3"]


def test_subcatchment_selection_keeps_the_frames_order_not_the_configs():
    """Panel order is set by the elevation sort, never by how the config lists names."""
    from src.io import select_subcatchments
    frame = _basins([(43.0 + i, -21.0, 43.5 + i, -20.5) for i in range(3)])
    kept = select_subcatchments(frame, _selection_cfg(["SB3", "SB1"]))
    assert list(kept["subcatchment"]) == ["SB1", "SB3"]
    # Index reset, so row order is still panel order downstream.
    assert list(kept.index) == [0, 1]


def test_unknown_subcatchment_name_fails_loudly():
    """A typo must name itself, and say what could have been meant."""
    from src.io import select_subcatchments
    frame = _basins([(43.0 + i, -21.0, 43.5 + i, -20.5) for i in range(3)])
    with pytest.raises(ValueError, match="SB99"):
        select_subcatchments(frame, _selection_cfg(["SB1", "SB99"]))
    try:
        select_subcatchments(frame, _selection_cfg(["SB99"]))
    except ValueError as error:
        assert "SB1" in str(error), "the message must list the names that do exist"


@pytest.mark.parametrize("selection", ["SB1", [], ["SB1", "SB1"], [1, 2]])
def test_validation_rejects_a_malformed_subcatchment_selection(selection):
    with pytest.raises(ValueError, match="subcatchment_selection"):
        _validate_config(_selection_cfg(selection))


def test_selection_cannot_move_a_whole_catchment_number():
    """The load-bearing guarantee: narrowing the per-basin view must not touch the union.

    The union is weighted from the dissolved catchment polygon, so it cannot see the
    selection at all, and a selected basin's own weights must be untouched too.
    """
    from src.io import select_subcatchments
    field = _tiny_grid([[1.0, 1.0], [1.0, 1.0]])
    all_basins = _basins([(43.875, -20.125, 44.125, -19.875),
                          (44.125, -20.125, 44.375, -19.875),
                          (43.875, -20.375, 44.125, -20.125)])
    union_gdf = all_basins.dissolve().assign(subcatchment=["Whole catchment"])

    selected = select_subcatchments(all_basins, _selection_cfg(["SB2"]))
    assert list(selected["subcatchment"]) == ["SB2"]

    # The union covers all three basins whichever one is selected, because it is
    # weighted from the dissolved polygon and never from the selected rows.
    union = metrics.subcatchment_weights(field, union_gdf).isel(subcatchment=0)
    parts = metrics.subcatchment_weights(field, all_basins).sum("subcatchment")
    assert float(np.abs(parts - union).max()) < 1e-9
    assert float(union.sum()) > float(
        metrics.subcatchment_weights(field, selected).sum())

    # And a selected basin's own weights are byte-for-byte what they were.
    full = metrics.subcatchment_weights(field, all_basins)
    subset = metrics.subcatchment_weights(field, selected)
    assert float(np.abs(full.sel(subcatchment="SB2")
                        - subset.sel(subcatchment="SB2")).max()) == 0.0


def test_raster_extent_is_pixel_edges_not_centres():
    """The 1-D-coordinate counterpart of model_domain_extent, same rule."""
    from src.io import raster_extent
    field = _land_cover_field([[1, 2, 3], [1, 2, 3]], lon0=43.0, lat0=-21.0, step=0.5)
    # Half a 0.5 degree pixel beyond the outermost centres, on all four sides.
    assert raster_extent(field) == pytest.approx([42.75, 44.25, -21.25, -20.25])
    assert raster_extent(field, margin=0.5) == pytest.approx(
        [42.25, 44.75, -21.75, -19.75])


# --- sub-basin time-series grid -------------------------------------------
def _basin_event_series(offset=0.0):
    """A 1-D event series carrying days_from_t0, as the grid figure expects."""
    days = np.arange(-5, 6)
    return _series(np.abs(days) * 0.1 + offset, days)


def test_subcatchment_timeseries_grid_one_panel_per_basin():
    from src import plotting
    basins = {f"SB{i}": {"degraded": _basin_event_series(i),
                         "restored": _basin_event_series(i - 0.05)}
              for i in range(1, 10)}
    fig = plotting.plot_subcatchment_timeseries_grid(basins, ylabel="Runoff [mm/day]")
    assert sum(ax.get_visible() for ax in fig.axes) == 9
    # A partial delivery draws a smaller grid rather than empty panels.
    fewer = {name: basins[name] for name in ["SB1", "SB2", "SB3", "SB4"]}
    assert sum(ax.get_visible() for ax in
               plotting.plot_subcatchment_timeseries_grid(fewer).axes) == 4


def test_subcatchment_timeseries_grid_shares_one_y_axis_and_marks_t0():
    """Between-panel comparison is the point, so the panels must share a scale."""
    from src import plotting
    basins = {"SB1": {"degraded": _basin_event_series(0.0)},
              "SB2": {"degraded": _basin_event_series(50.0)}}
    fig = plotting.plot_subcatchment_timeseries_grid(basins)
    assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()
    # t0 marked in every panel, as a vertical line at day 0.
    for ax in fig.axes[:2]:
        assert any(float(line.get_xdata()[0]) == 0.0 for line in ax.lines[1:])
    # ...and released when the caller asks for per-panel scaling.
    unshared = plotting.plot_subcatchment_timeseries_grid(basins, share_y=False)
    assert unshared.axes[0].get_ylim() != unshared.axes[1].get_ylim()


# --- series colours and markers -------------------------------------------
def test_series_colours_are_distinct_for_seven_series():
    """Seven storylines need seven colours; five cycled made F and G repeat A and B."""
    from src import plotting
    colours = plotting.series_colours([f"event {i}" for i in range(7)])
    assert len(set(colours.values())) == 7


def test_series_colours_accept_a_fixed_mapping():
    """A land cover must keep its colour on a figure that draws only some of them."""
    from src import plotting
    fixed = plotting.series_colours(["degraded", "restored", "multi-use"])
    subset = plotting.series_colours(["restored", "multi-use"], fixed)
    assert subset["restored"] == fixed["restored"]
    # Without the mapping, position decides, which is the bug this guards.
    assert plotting.series_colours(["restored"])["restored"] == fixed["degraded"]


def test_change_scatter_gives_each_series_its_own_marker():
    from src import plotting
    series = {f"event {i}": (np.arange(4.0), np.arange(4.0) * -1) for i in range(7)}
    fig = plotting.plot_change_scatter(series)
    shapes = {collection.get_paths()[0].vertices.tobytes()
              for collection in fig.axes[0].collections}
    assert len(shapes) == 7


# --- land-cover legend names ----------------------------------------------
def test_class_legend_names_carry_no_bracketed_text(morondava_boundaries):
    """UNLCCS qualifiers belong in the class table, not in a legend entry."""
    from src import plotting
    classes = pd.DataFrame({
        "code": [1, 2],
        "class_name": ["Sparse vegetation (tree, shrub, herbaceous cover) (<15%)",
                       "Tree cover, broadleaved, evergreen, closed to open (>15%)"],
        "colour": ["FFEBAF", "006400"],
    })
    fig = plotting.plot_land_cover_by_scenario(
        {"degraded": _land_cover_field([[1, 2], [1, 2]])},
        classes, morondava_boundaries)
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert "Sparse vegetation" in labels
    assert not any("(" in label for label in labels)


def test_shipped_class_names_stay_unique_when_shortened():
    """Shortening must not merge two real classes into one legend entry."""
    from pathlib import Path
    from src import plotting
    cfg = load_config()
    table = Path(cfg["land_cover"]["class_table_path"])
    if not table.is_file():
        pytest.skip("data/derived/land_cover_classes.csv not present")
    names = pd.read_csv(table)["class_name"]
    shortened = [plotting._short_class_name(name) for name in names]
    assert len(set(shortened)) == len(shortened)
