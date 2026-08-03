"""
metrics.py — the hydrological metrics for the storyline analysis.

Each metric has a precise definition in its docstring. Metrics operate on data
that already carries a ``days_from_t0`` coordinate (see events.add_days_from_t0)
and take an event ``window`` = ``[start, end]`` days from t0. Because they only
reduce over the time (and optionally space) dimensions, the SAME function returns:

  * a grid-cell FIELD when given gridded data (dims include y, x), or
  * a catchment SCALAR when given a catchment-mean time series.

Units in == units out for the reducing metrics (max/mean); ``event_total`` turns a
daily flux (mm/day) into a depth (mm).
"""
from __future__ import annotations

import numpy as np

from src.events import select_window


def _carry_units(source, result, description):
    """Attach the source units and a human-readable metric description."""
    result.attrs["units"] = source.attrs.get("units", "")
    result.attrs["metric"] = description
    return result


# ---------------------------------------------------------------------------
# Time resolution — which metrics are honest on which data
# ---------------------------------------------------------------------------
def infer_time_step(da) -> str:
    """Return ``"daily"`` or ``"monthly"`` from the spacing of the time axis.

    Determined from the MEDIAN gap between consecutive time stamps, so a single
    ragged step cannot flip the answer. Months vary between 28 and 31 days, hence
    the band rather than an exact test.

    Raises
    ------
    ValueError
        If the spacing is neither daily nor monthly — better to stop than to let
        an unrecognised time step be treated as one of the two we handle.
    """
    times = da["time"].values
    if times.size < 2:
        raise ValueError(
            "cannot infer a time step from fewer than two time stamps"
        )
    median_gap_days = float(
        np.median(np.diff(times) / np.timedelta64(1, "D"))
    )
    if 0.5 <= median_gap_days <= 1.5:
        return "daily"
    if 27.0 <= median_gap_days <= 32.0:
        return "monthly"
    raise ValueError(
        f"unrecognised time step: median gap is {median_gap_days:.1f} days, "
        f"which is neither daily (~1) nor monthly (~28-31)"
    )


def require_daily(da, metric_name: str) -> None:
    """Refuse to compute a daily-resolution metric on coarser data.

    "Maximum 1-day runoff" and "maximum 3-day rolling runoff" are defined in terms
    of individual days. Computed from monthly means they would still return a
    number — the largest monthly mean — but that number is NOT the quantity the
    name promises, and it would be smaller than the true daily peak by roughly the
    ratio of the event duration to a month. Silently returning it would be the
    most damaging kind of bug: plausible, undetectable, and wrong.

    Call this at the top of any metric that assumes daily data.
    """
    step = infer_time_step(da)
    if step != "daily":
        raise ValueError(
            f"{metric_name!r} needs daily data but this series is {step}. "
            f"A {step} mean cannot resolve a single-day peak — the answer would "
            f"look reasonable and be wrong. Either use the {step}-appropriate "
            f"metrics (annual_maximum, seasonal_mean), or open the historical run "
            f"at resolution='daily' (io.open_historical) if you need this metric."
        )


def max_1day(da, window):
    """Maximum single-day value within the event window.

    Reduces over time, preserving any spatial dims. For runoff in mm/day this is
    the peak daily runoff. Units unchanged. DAILY DATA ONLY.
    """
    require_daily(da, "max_1day")
    windowed = select_window(da, window)
    result = windowed.max("time")
    return _carry_units(da, result, f"max 1-day within [{window[0]}, {window[1]}] d")


def max_rolling_3day(da, window):
    """Maximum of the CENTRED 3-day rolling mean within the event window.

    The rolling mean is computed over the FULL series first (so the values at the
    window edges use real neighbouring days), then restricted to the window and
    maximised over time. Units unchanged. DAILY DATA ONLY.
    """
    require_daily(da, "max_rolling_3day")
    rolled = da.rolling(time=3, center=True, min_periods=1).mean()
    rolled = rolled.assign_coords(days_from_t0=da["days_from_t0"])
    windowed = select_window(rolled, window)
    result = windowed.max("time")
    return _carry_units(
        da, result, f"max centred 3-day mean within [{window[0]}, {window[1]}] d"
    )


def event_total(da, window):
    """Total depth over the event window (sum of a daily flux).

    Intended for fluxes in mm/day: summing daily values over the window gives a
    depth in mm (e.g. event-total runoff). Do NOT use on a state like soil
    moisture. Units become mm.
    """
    windowed = select_window(da, window)
    result = windowed.sum("time")
    result.attrs["units"] = "mm"
    result.attrs["metric"] = f"event-total within [{window[0]}, {window[1]}] d"
    return result


def peak_timing_and_lag(series, window):
    """Timing of the peak (relative to t0) and its lag behind the rainfall peak.

    ``series`` must be a 1-D catchment time series carrying ``days_from_t0``.
    Because t0 (day 0) is the RAINFALL peak, the day of the runoff peak IS its lag
    behind the rainfall — a positive lag means runoff peaks after the rain. The
    lag is a RESULT of the model, never assumed.

    DAILY DATA ONLY — a lag measured in days is meaningless on monthly means.

    Returns
    -------
    dict with ``peak_day`` (== ``lag_days``) and ``peak_value``.
    """
    require_daily(series, "peak_timing_and_lag")
    windowed = select_window(series, window)
    values = windowed.values
    # A flat series (e.g. the all-zero provisional runoff) has no meaningful peak,
    # so the timing/lag is undefined rather than "day 0" or the window start.
    if not np.isfinite(values).any() or np.nanmax(values) == np.nanmin(values):
        return {"peak_day": np.nan, "lag_days": np.nan,
                "peak_value": float(np.nanmax(values)) if np.isfinite(values).any() else np.nan}
    position = int(np.nanargmax(values))
    peak_day = int(windowed["days_from_t0"].values[position])
    return {"peak_day": peak_day, "lag_days": peak_day, "peak_value": float(values[position])}


def antecedent_soil_moisture(smc, days_before=10):
    """Mean soil moisture over the ``days_before`` days immediately before t0.

    Window is ``[-days_before, -1]`` days from t0. ``smc`` is a state (mm) and is
    averaged, not summed. Returns a field or scalar depending on ``smc``.
    """
    windowed = select_window(smc, [-days_before, -1])
    result = windowed.mean("time")
    return _carry_units(
        smc, result, f"mean soil moisture over {days_before} d before t0"
    )


def catchment_mean(da):
    """Area-weighted, NaN-aware spatial mean over the catchment cells (a MEAN, not a sum).

    Cells are weighted by ``cos(latitude)`` because a 0.25 degree cell covers less
    ground toward the poles. NaN cells (ocean / missing) are excluded via
    ``skipna``. Returns a time series (dims: time) — the catchment-average value,
    e.g. mm/day. If ``da`` has no spatial dims it is returned unchanged.
    """
    spatial_dims = [d for d in da.dims if d in ("y", "x", "lat", "lon")]
    if not spatial_dims:
        return da
    weights = np.cos(np.deg2rad(da["latitude"])).fillna(0)
    result = da.weighted(weights).mean(dim=spatial_dims, skipna=True)
    result.attrs["units"] = da.attrs.get("units", "")
    result.attrs["aggregation"] = "area-weighted (cos lat) catchment mean, land only"
    return result


def compare_to_baseline(scenario_value, baseline_value):
    """Absolute and percentage change of a metric relative to the degraded baseline.

    ``absolute = scenario - baseline``; ``percent = 100 * absolute / baseline``.
    Works elementwise for scalars or grid-cell fields. Where the baseline is zero
    (which happens with the provisional pilot data) the percentage is inf/nan by
    construction — a signal, not a bug.
    """
    absolute = scenario_value - baseline_value
    # np.divide (not Python `/`) so a zero baseline yields inf/nan — a signal about
    # the provisional data — instead of raising ZeroDivisionError on plain floats.
    with np.errstate(divide="ignore", invalid="ignore"):
        percent = 100.0 * np.divide(absolute, baseline_value)
    return absolute, percent


def decompose_land_cover_effect(baseline_value, common_dump_value, own_dump_value):
    """Split a scenario's total effect into land-cover and antecedent-state parts.

    A scenario differs from the baseline for two reasons at once, and they are
    scientifically different claims:

    1. its **land cover acts during the run** — interception, roughness, rooting
       depth, infiltration; and
    2. it **started from a different state**, because it was spun up under its own
       vegetation and so entered the run with different soil moisture.

    The dump-sensitivity runs (see ``io.open_dump_sensitivity``) hold the land cover
    fixed while swapping the initial state back to the baseline's, which makes the
    split exact rather than an estimate:

    ==========================  ============================================
    ``total``                   ``own_dump_value - baseline_value``
    ``land_cover``              ``common_dump_value - baseline_value``
    ``initial_state``           ``own_dump_value - common_dump_value``
    ==========================  ============================================

    so ``land_cover + initial_state == total`` by construction.

    Parameters
    ----------
    baseline_value : float
        The metric for the baseline scenario (its own cover, its own dump).
    common_dump_value : float
        The metric for this scenario's LAND COVER started from the BASELINE's dump.
    own_dump_value : float
        The metric for this scenario's main run (its own cover and its own dump).

    Returns
    -------
    dict
        ``total``, ``land_cover``, ``initial_state`` in the input units, plus the
        same three as percentages of the baseline. Percentages are all relative to
        the BASELINE (not to the total), so the two contributions add to the total
        percentage — dividing by the total instead would blow up whenever the total
        is near zero.
    """
    total = own_dump_value - baseline_value
    land_cover = common_dump_value - baseline_value
    initial_state = own_dump_value - common_dump_value

    # np.divide (not Python `/`) so a zero baseline gives inf/nan rather than
    # raising — the same convention compare_to_baseline uses.
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "total": total,
            "land_cover": land_cover,
            "initial_state": initial_state,
            "total_pct": 100.0 * np.divide(total, baseline_value),
            "land_cover_pct": 100.0 * np.divide(land_cover, baseline_value),
            "initial_state_pct": 100.0 * np.divide(initial_state, baseline_value),
        }


def historical_distribution(series, reducer, groupby="time.year"):
    """Distribution of an annual (or seasonal) metric across the historical record.

    Groups a catchment time series by ``groupby`` (default calendar year) and
    applies ``reducer`` (e.g. ``lambda g: g.max("time")``) to each group, giving
    one value per year — the historical spread against which a storyline value is
    plotted. This is the general machinery; :func:`annual_maximum` and
    :func:`seasonal_mean` are the named cases you usually want.
    """
    return series.groupby(groupby).map(reducer)


def annual_maximum(series):
    """The largest value in each calendar year — one number per year.

    Works at ANY time resolution, but say what you got in the axis label. On the
    monthly historical run this is the "maximum monthly mean runoff in each year",
    which is a genuine and useful climatological statistic but is NOT comparable
    to a storyline's max 1-day runoff: a monthly mean averages the flood peak away
    across the other ~29 days. Compare like with like.

    Returns a series indexed by ``year``.
    """
    result = series.groupby("time.year").max()
    result.attrs["units"] = series.attrs.get("units", "")
    result.attrs["metric"] = (
        f"annual maximum of the {infer_time_step(series)} series"
    )
    return result


def annual_maximum_rolling(series, window_days=3):
    """Annual maximum of the centred N-day rolling mean — one value per year.

    This is the HISTORICAL ANALOGUE of :func:`max_rolling_3day`, and it is
    deliberately defined the same way: the rolling mean is computed over the full
    series first, then reduced. Comparing a storyline's max 3-day runoff against a
    historical distribution is only meaningful if both numbers were produced by
    the same operation — that is the whole point of this function existing rather
    than the notebook rolling its own.

    Requires DAILY data; a rolling mean over monthly means is not a 3-day mean.

    Returns a series indexed by ``year``.
    """
    require_daily(series, "annual_maximum_rolling")
    rolled = series.rolling(time=window_days, center=True, min_periods=1).mean()
    result = rolled.groupby("time.year").max()
    result.attrs["units"] = series.attrs.get("units", "")
    result.attrs["metric"] = f"annual max of the centred {window_days}-day mean"
    return result


def seasonal_mean(series, season="DJF"):
    """Mean over one meteorological season, one value per year.

    ``season`` is a standard three-month code (``"DJF"``, ``"MAM"``, ``"JJA"``,
    ``"SON"``). DJF is the default because the Morondava flood season — and the
    tropical-cyclone window the storyline catalogue targets — is austral summer.

    NOTE on DJF: December belongs to the season of the FOLLOWING year (Dec 1999
    groups with Jan/Feb 2000). We group by xarray's ``time.year`` for simplicity,
    which puts December with the *preceding* January and February instead. Over a
    35-year record the difference shifts at most one month per year and does not
    affect the spread; if you need the meteorologically strict grouping, shift the
    time axis forward one month before calling.

    Returns a series indexed by ``year``.
    """
    seasonal = series.where(series["time.season"] == season, drop=True)
    if seasonal.sizes.get("time", 0) == 0:
        raise ValueError(
            f"no time steps fall in season {season!r}; check the time axis"
        )
    result = seasonal.groupby("time.year").mean()
    result.attrs["units"] = series.attrs.get("units", "")
    result.attrs["metric"] = f"{season} mean"
    return result
