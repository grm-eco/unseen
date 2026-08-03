"""
events.py — event-relative time indexing and window construction.

t0 is the day of peak rainfall (the storyline anchor, from config.yaml). Every
event plot and metric is expressed relative to t0 through a ``days_from_t0``
coordinate — never a calendar date — so different storylines line up on the same
axis. The rainfall peak is found WITHIN the Morondava catchment, never over the
whole domain (the domain-wide maximum is an unrelated offshore event).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_days_from_t0(ds, t0):
    """Add an integer ``days_from_t0`` coordinate along the time axis.

    Parameters
    ----------
    ds : xarray.Dataset or DataArray
        Must have a datetime ``time`` coordinate already normalised to the
        calendar day (see io.open_lsm — JULES stamps are end-of-period).
    t0 : datetime.date, str, or pandas.Timestamp
        The rainfall-peak day.

    Returns
    -------
    Same type as ``ds`` with a ``days_from_t0`` coordinate: 0 at t0, negative
    before the event, positive after.
    """
    t0 = pd.Timestamp(t0)
    days = (ds["time"] - np.datetime64(t0)) / np.timedelta64(1, "D")
    days = days.round().astype(int)
    return ds.assign_coords(days_from_t0=("time", days.data))


def select_window(ds, window):
    """Slice ``ds`` to the inclusive event window ``[window[0], window[1]]`` days.

    Requires a ``days_from_t0`` coordinate (see :func:`add_days_from_t0`).
    """
    low, high = window
    in_window = (ds["days_from_t0"] >= low) & (ds["days_from_t0"] <= high)
    return ds.isel(time=np.flatnonzero(in_window.values))


def find_rainfall_peak(precip_catchment, reduce="mean"):
    """Return (date, value) of the rainfall peak over the Morondava catchment.

    IMPORTANT: pass rainfall that is ALREADY clipped to the catchment. The
    domain-wide maximum here is an unrelated offshore event (2011-04-06), so a
    whole-grid ``argmax`` would return the wrong t0. This function reduces over
    space and then finds the peak day:

      * ``reduce="mean"`` — day of peak area-mean rainfall (catchment scale).
      * ``reduce="max"``  — day of peak single-cell rainfall.

    Returns
    -------
    (datetime.date, float)
        The peak day and its value (mm/day). Use it to confirm the config t0 and
        to report the on-grid magnitude (which differs from the documented 218).
    """
    spatial_dims = [d for d in precip_catchment.dims if d != "time"]
    if reduce == "mean":
        series = precip_catchment.mean(dim=spatial_dims)
    elif reduce == "max":
        series = precip_catchment.max(dim=spatial_dims)
    else:
        raise ValueError(f"reduce must be 'mean' or 'max', got {reduce!r}")
    peak_day = pd.Timestamp(series.idxmax("time").values).date()
    return peak_day, float(series.max("time"))
