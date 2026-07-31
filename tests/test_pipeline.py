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
                    available_historical_runs, open_lsm)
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
def morondava_boundary():
    """A stand-in hub polygon, so map tests do not depend on the shapefile."""
    import geopandas as gpd
    import shapely
    return gpd.GeoDataFrame(
        {"shapeName": ["Morondava"]},
        geometry=[shapely.box(43.9, -21.1, 44.8, -19.9)],
        crs="EPSG:4326",
    )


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
    lists them so the 5-land-cover experiment stays described in one place.
    """
    cfg = load_config()
    available = {s["id"] for s in available_scenarios(cfg)}
    listed = {s["id"] for s in cfg["scenarios"]}
    assert available < listed, "expected some scenarios to be undelivered"
    # Files for undelivered scenarios genuinely do not exist, yet validation passed
    # in the fixture above — that IS the behaviour under test.
    for scenario in cfg["scenarios"]:
        if not scenario.get("available", True):
            assert not scenario["path"].exists()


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


def test_categorical_maps_render_one_panel_per_field(morondava_boundary):
    """One panel per field, plus a legend entry per category."""
    from src import plotting
    fields = {"domain": _categorical_field([[0, 1], [2, 0]]),
              "zoom": _categorical_field([[0, 0], [0, 0]])}
    fig = plotting.plot_categorical_maps(
        fields, ["unset", "zero", "usable"], morondava_boundary)
    assert len(fig.axes) == 2, "expected one map axis per field"
    assert len(fig.legends) == 1
    assert [t.get_text() for t in fig.legends[0].get_texts()] == [
        "unset", "zero", "usable"]


@pytest.mark.parametrize("n_panels", [1, 2])
def test_categorical_maps_keep_everything_inside_the_figure(morondava_boundary,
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
        fields, ["never", "sometimes"], morondava_boundary, title="t")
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
