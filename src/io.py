"""
io.py — loading, unit conversion, and spatial subsetting for the UNSEEN NBS
Morondava analysis.

Everything that touches raw files on disk lives here so the rest of the code
(and the notebooks) works with clean, labelled, mm/day datasets:

  * load_config         — read + validate config.yaml (the contract)
  * open_lsm            — open a JULES scenario output; convert units; fix the time axis
  * open_scenario       — one land cover's run of one storyline, by config ids
  * open_driving        — open the SEAS5.1 rainfall forcing (Rainf.nc)
  * load_boundary       — read one boundary shapefile
  * load_map_boundaries — read every boundary layer named in the config
  * load_subcatchments  — the nine sub-basins with attributes, ordered
  * open_elevation      — the fetched DEM (optional input)
  * clip_to_morondava   — subset a gridded dataset to a polygon's cells

Three important conventions:

1. Units. LSM *fluxes* arrive as ``kg m-2 s-1``; multiply by 86400 to get mm/day
   (1 kg m-2 of water == 1 mm depth). Soil-moisture *states* arrive as ``kg m-2``
   which is ALREADY mm — they must NOT be multiplied. open_lsm applies the right
   rule per variable using the ``kind: flux|state`` field in config.yaml.

2. Time. JULES stamps each record at the END of its averaging day: the record
   labelled 2011-02-17 is really the daily mean for calendar day 2011-02-16 (see
   its ``time_bounds``). We shift the time axis back to the calendar (period-start)
   day so rainfall and runoff line up. A naive ``.sel(time="2011-02-16")`` on the
   raw output would silently pick the wrong day.

3. A run is a (scenario, storyline) PAIR. A scenario is a land cover, a storyline
   is an extreme event, and the delivery is one file per pair — so open_scenario
   takes both ids and the filenames live under ``storylines[].runs`` in the
   config, not on the scenario.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import re
import shapely
import xarray as xr
import yaml


# ---------------------------------------------------------------------------
# Config loading + validation
# ---------------------------------------------------------------------------
def load_config(path: str | Path = "config.yaml") -> dict:
    """Load config.yaml, resolve every path to absolute, and validate it.

    The config is the single source of truth that lets us grow from 1 storyline
    to 5 by editing YAML. This loader fails LOUDLY — listing every problem at
    once — rather than letting a silent typo surface later as a cryptic error.

    Parameters
    ----------
    path : str or Path
        Path to config.yaml. Relative paths *inside* the config are resolved
        against the folder that contains this file (treated as the repo root),
        so the notebook works regardless of the directory it is launched from.

    Returns
    -------
    dict
        The parsed config. Every file reference gains an absolute ``path``
        (pathlib.Path) alongside its original relative ``file``/``driving_file``.
        The repo root is stored under ``cfg["root"]``.

    Raises
    ------
    FileNotFoundError
        If config.yaml itself is missing.
    ValueError
        If the config is internally inconsistent or points at files that do not
        exist. The message lists all problems found.
    """
    config_path = Path(path)
    if not config_path.is_absolute() and not config_path.is_file():
        # Search upward from the working directory so the notebook finds
        # config.yaml whether launched from the repo root or from notebooks/.
        for parent in [Path.cwd(), *Path.cwd().parents]:
            candidate = parent / path
            if candidate.is_file():
                config_path = candidate
                break
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")
    with config_path.open() as handle:
        cfg = yaml.safe_load(handle)

    root = config_path.parent
    cfg["root"] = root
    data_root = root / cfg["paths"]["data_root"]

    # Resolve absolute paths once, here, so nothing downstream has to guess CWD.
    # Every boundary layer's `file` is relative to data_root, like the model runs.
    for layer in cfg["boundaries"]["layers"].values():
        layer["path"] = data_root / layer["file"]
    if "land_cover" in cfg:
        cfg["land_cover"]["class_table_path"] = (
            data_root / cfg["land_cover"]["class_table"]
        )
        cfg["land_cover"]["map_paths"] = {
            scenario_id: data_root / relative
            for scenario_id, relative in cfg["land_cover"]["maps"].items()
        }
        # The wide-region exports are optional: a checkout that has only ever run
        # the older export script has the Madagascar maps and not these, and the
        # regional figure is skipped rather than failing.
        cfg["land_cover"]["regional_map_paths"] = {
            scenario_id: data_root / relative
            for scenario_id, relative in cfg["land_cover"].get("regional_maps",
                                                               {}).items()
        }
    cfg["paths"]["outputs_figures_abs"] = root / cfg["paths"]["outputs_figures"]
    cfg["paths"]["outputs_tables_abs"] = root / cfg["paths"]["outputs_tables"]
    driving_dir = root / cfg["paths"]["driving_dir"]

    for sensitivity in cfg.get("sensitivity", []):
        sensitivity["path"] = data_root / sensitivity["file"]
    for run in cfg["historical"]["runs"]:
        run["path"] = data_root / run["file"]
    for run in cfg.get("dump_sensitivity", []):
        run["path"] = data_root / run["file"]
    if "elevation" in cfg:
        cfg["elevation"]["path"] = data_root / cfg["elevation"]["file"]

    # Storylines own their run files, so each one resolves its own `runs` mapping
    # into `run_paths`: scenario id -> absolute Path. An undelivered storyline has
    # no `runs` at all and simply gets an empty mapping; _validate_config skips it.
    for storyline in cfg["storylines"]:
        storyline_dir = data_root / storyline["dir"] if "dir" in storyline else data_root
        storyline["run_paths"] = {
            scenario_id: storyline_dir / filename
            for scenario_id, filename in storyline.get("runs", {}).items()
        }
        # The seven catalogue events ship their own Rainf.nc beside their runs;
        # only a storyline with no `dir` falls back to paths.driving_dir.
        driving_base = storyline_dir if "dir" in storyline else driving_dir
        storyline["driving_path"] = driving_base / storyline["driving_file"]

    _validate_config(cfg)
    return cfg


def available_scenarios(cfg: dict) -> list[dict]:
    """The scenario records whose output files are actually in hand.

    The config lists all five land covers of the full experiment, but a given
    delivery may not include them all (the July 2026 delivery withdrew the two
    afforestation runs). Iterate over THIS, not ``cfg["scenarios"]``, so the
    notebook adapts to whatever has been delivered without any code change.
    """
    return [s for s in cfg["scenarios"] if s.get("available", True)]


def available_storylines(cfg: dict, include_pilot: bool = False) -> list[dict]:
    """The storyline records whose model runs are actually in hand.

    The config lists all seven catalogue events plus the superseded pilot, but
    events F and G are undelivered. Iterate over THIS, not ``cfg["storylines"]``,
    so a notebook adapts to whatever has arrived without a code change: the grids
    in notebook 02 size themselves from ``len(available_storylines(cfg))``.

    Parameters
    ----------
    include_pilot : bool
        The pilot is a SUPERSEDED realisation, not one of the seven catalogue
        events, so it is excluded by default and notebook 02 never sees it.
        Notebook 01 passes ``True`` and then selects it by ``is_pilot``.

    Returns
    -------
    list of dict
        In config order, which is the pilot (if included) then A to G.
    """
    storylines = [s for s in cfg["storylines"] if s.get("available", True)]
    if not include_pilot:
        storylines = [s for s in storylines if not s.get("is_pilot", False)]
    return storylines


def pilot_storyline(cfg: dict) -> dict:
    """The storyline record flagged ``is_pilot: true``.

    Notebook 01 analyses the pilot event specifically. Looking it up by flag
    rather than by ``cfg["storylines"][0]`` means the catalogue events can be
    listed in any order without silently repointing that notebook at one of them.
    """
    for storyline in cfg["storylines"]:
        if storyline.get("is_pilot", False):
            return storyline
    raise KeyError("no storyline in config.yaml is marked `is_pilot: true`")


def available_historical_runs(cfg: dict, resolution: str | None = None) -> list[dict]:
    """Historical runs that are in hand, optionally filtered by time resolution.

    ``resolution`` is ``"monthly"`` or ``"daily"``. Monthly and daily historical
    files support DIFFERENT metrics (see metrics.py), so callers should always be
    explicit about which they want rather than taking whatever is first.
    """
    runs = [r for r in cfg["historical"]["runs"] if r.get("available", True)]
    if resolution is not None:
        runs = [r for r in runs if r["resolution"] == resolution]
    return runs


def available_dump_sensitivity_runs(cfg: dict) -> list[dict]:
    """Dump-sensitivity runs that are in hand.

    These re-run a scenario's LAND COVER from a different scenario's dump (the
    JULES restart state), which is what lets the notebook split a scenario's total
    effect into "the cover acting during the run" and "the antecedent state that
    cover produced during spin-up". See the ``dump_sensitivity`` block in
    config.yaml for the full rationale.
    """
    return [r for r in cfg.get("dump_sensitivity", []) if r.get("available", True)]


def _validate_config(cfg: dict) -> None:
    """Raise a single, readable error listing every problem in the config."""
    problems: list[str] = []

    # Exactly one baseline scenario — every other scenario is compared to it.
    baselines = [s["id"] for s in cfg["scenarios"] if s.get("is_baseline")]
    if len(baselines) != 1:
        problems.append(
            f"exactly one scenario must have is_baseline: true; found "
            f"{len(baselines)} ({baselines})"
        )

    # The baseline must be one of the scenarios we can actually open, or there is
    # nothing to compare the others against.
    available_ids = [s["id"] for s in available_scenarios(cfg)]
    if baselines and baselines[0] not in available_ids:
        problems.append(
            f"baseline scenario '{baselines[0]}' is marked available: false, so "
            f"there is nothing to compare the other scenarios against"
        )

    # Exactly one boundary layer defines the analysis unit. Same contract as
    # is_baseline above: two would make "the catchment mean" ambiguous, none would
    # leave nothing to clip to.
    boundaries = cfg["boundaries"]
    analysis_layers = [name for name, layer in boundaries["layers"].items()
                       if layer.get("role") == "analysis"]
    if len(analysis_layers) != 1:
        problems.append(
            f"exactly one boundary layer must have role: analysis; found "
            f"{len(analysis_layers)} ({analysis_layers})"
        )
    for name, layer in boundaries["layers"].items():
        if layer.get("role") not in {"analysis", "reference"}:
            problems.append(
                f"boundary layer '{name}' role must be 'analysis' or 'reference'; "
                f"got {layer.get('role')!r}"
            )

    # The clip rule decides how many grid cells every metric is computed over, so a
    # typo here would silently change every number rather than fail. The
    # sub-basin rule is optional (only notebook 02 uses it) but is held to the
    # same contract when present.
    if boundaries.get("clip_method") not in {"center", "intersect"}:
        problems.append(
            f"boundaries.clip_method must be 'center' or 'intersect'; got "
            f"{boundaries.get('clip_method')!r}"
        )
    if "subcatchment_clip_method" in boundaries and \
            boundaries["subcatchment_clip_method"] not in {"center", "intersect"}:
        problems.append(
            f"boundaries.subcatchment_clip_method must be 'center' or 'intersect'; "
            f"got {boundaries['subcatchment_clip_method']!r}"
        )
    if "subcatchment_order" in boundaries and \
            boundaries["subcatchment_order"] not in {"elevation", "id"}:
        problems.append(
            f"boundaries.subcatchment_order must be 'elevation' or 'id'; got "
            f"{boundaries['subcatchment_order']!r}"
        )
    # Sub-basin selection: SHAPE only. The names (SB1..SB9) are derived from the
    # shapefile when it is opened, so this function cannot know them; the name check
    # lives in select_subcatchments, where the names exist.
    selection = boundaries.get("subcatchment_selection", "all")
    if selection != "all":
        if (not isinstance(selection, list) or not selection
                or not all(isinstance(name, str) for name in selection)):
            problems.append(
                f"boundaries.subcatchment_selection must be 'all' or a non-empty "
                f"list of sub-basin names; got {selection!r}"
            )
        elif len(set(selection)) != len(selection):
            problems.append(
                f"boundaries.subcatchment_selection lists a name twice: {selection!r}"
            )

    # Only files we claim to HAVE must exist. Scenarios and historical runs marked
    # available: false are placeholders for a future delivery — listing them is how
    # the config stays a description of the full experiment.
    files_to_check = [
        (f"boundary layer '{name}'", layer["path"])
        for name, layer in boundaries["layers"].items()
    ]
    # Model runs hang off the storyline, so this is a nested check: for every
    # storyline we claim to have, every land cover we claim to have must be named
    # AND present. A storyline marked available: false is a placeholder for an
    # undelivered event (F and G) and is skipped whole.
    available_scenario_ids = [s["id"] for s in available_scenarios(cfg)]
    for storyline in available_storylines(cfg, include_pilot=True):
        for scenario_id in available_scenario_ids:
            if scenario_id not in storyline["run_paths"]:
                problems.append(
                    f"storyline '{storyline['id']}' names no file for scenario "
                    f"'{scenario_id}'; add it under that storyline's `runs`, or mark "
                    f"the storyline available: false"
                )
            else:
                files_to_check.append(
                    (f"storyline '{storyline['id']}' scenario '{scenario_id}'",
                     storyline["run_paths"][scenario_id]),
                )
    # The driving file is an optional cross-check on t0, not an input to any result,
    # so it follows the same `available` convention as everything else: listed
    # always, checked only when we claim to have it.
    files_to_check += [
        (f"storyline '{st['id']}' driving", st["driving_path"])
        for st in cfg["storylines"] if st.get("driving_available", True)
    ]
    files_to_check += [
        (f"historical '{r['scenario_id']}' ({r['resolution']})", r["path"])
        for r in available_historical_runs(cfg)
    ]
    # Sensitivity runs follow the same `available` convention as scenarios and
    # historical runs: listed as a record of the experiment, checked only if we
    # claim to have them. (The July 2026 pair was superseded and archived.)
    files_to_check += [
        (f"sensitivity '{s['id']}'", s["path"])
        for s in cfg.get("sensitivity", []) if s.get("available", True)
    ]
    files_to_check += [
        (f"dump_sensitivity '{r['scenario_id']}' from '{r['dump_from']}'", r["path"])
        for r in available_dump_sensitivity_runs(cfg)
    ]
    for label, file_path in files_to_check:
        if not Path(file_path).exists():
            problems.append(f"{label} file does not exist: {file_path}")

    # Each historical run must declare a resolution we know how to handle, because
    # resolution decides which metrics are legitimate (metrics.require_daily).
    for run in cfg["historical"]["runs"]:
        if run.get("resolution") not in {"daily", "monthly"}:
            problems.append(
                f"historical run '{run.get('scenario_id')}' resolution must be "
                f"'daily' or 'monthly'; got {run.get('resolution')!r}"
            )

    # A dump-sensitivity run is only meaningful if BOTH the land cover it uses and
    # the scenario it borrows its dump from are real scenarios — the decomposition
    # subtracts one from the other, so a typo here would silently compare the wrong
    # pair rather than fail.
    scenario_ids = {s["id"] for s in cfg["scenarios"]}
    storyline_ids = {s["id"] for s in cfg["storylines"]}
    for run in cfg.get("dump_sensitivity", []):
        for field in ("scenario_id", "dump_from"):
            if run.get(field) not in scenario_ids:
                problems.append(
                    f"dump_sensitivity run {field}={run.get(field)!r} is not a known "
                    f"scenario id; known ids: {sorted(scenario_ids)}"
                )
        # Which event the twin belongs to matters as much as which cover: comparing
        # a pilot twin against a catalogue-event baseline would subtract two
        # different storms and report the difference as a land-cover effect.
        if "storyline_id" in run and run["storyline_id"] not in storyline_ids:
            problems.append(
                f"dump_sensitivity run storyline_id={run['storyline_id']!r} is not a "
                f"known storyline id; known ids: {sorted(storyline_ids)}"
            )
        if run.get("scenario_id") == run.get("dump_from"):
            problems.append(
                f"dump_sensitivity run for {run.get('scenario_id')!r} borrows its own "
                f"dump, which is just the main scenario run — remove it"
            )

    # Windows must be [start, end] with start < end and must straddle t0 (day 0).
    for name, window in cfg["windows"].items():
        if not (isinstance(window, list) and len(window) == 2 and window[0] < window[1]):
            problems.append(
                f"window '{name}' must be [start, end] with start < end; got {window}"
            )
        elif not (window[0] <= 0 <= window[1]):
            problems.append(f"window '{name}' must span t0 (day 0); got {window}")

    # Each variable must declare a known kind so unit conversion is unambiguous.
    for name, spec in cfg["variables"].items():
        if spec.get("kind") not in {"flux", "state"}:
            problems.append(
                f"variable '{name}' kind must be 'flux' or 'state'; got {spec.get('kind')!r}"
            )

    if problems:
        bullets = "\n  - ".join(problems)
        raise ValueError(
            f"config.yaml has {len(problems)} problem(s):\n  - {bullets}"
        )


# ---------------------------------------------------------------------------
# Opening model output and forcing
# ---------------------------------------------------------------------------
# The storyline runs are small — 211 days on a 12 x 16 box (the delivery arrives
# pre-cropped around the catchment), so ~0.4 MB per gridbox variable. One dask chunk
# per array is plenty: big enough to be efficient, small enough to fit in memory
# many times over. Override via `chunks=` if a full-domain run is ever analysed.
_DEFAULT_CHUNKS = {"time": -1, "y": -1, "x": -1}


def _normalise_time_to_period_start(ds: xr.Dataset) -> xr.Dataset:
    """Shift a JULES end-of-period time axis back to the start of its period.

    JULES stamps each averaged record at the END of its averaging period, so the
    daily record labelled 2011-02-17 is the mean for calendar day 2011-02-16, and
    the monthly record labelled 1980-02-01 is the mean for January 1980. We move
    the label to the period start (the lower ``time_bounds`` edge) so rainfall,
    runoff, and calendar-date selections all refer to the same period.

    ``time_bounds`` is the ONLY reliable way to do this. A fixed offset would have
    to know the averaging period in advance, and "one day back" — correct for the
    daily files — is silently wrong for the monthly historical run. Both delivered
    file families carry ``time_bounds``, so we require it and fail loudly if it is
    ever absent rather than guessing.
    """
    if "time_bounds" in ds and np.issubdtype(ds["time_bounds"].dtype, np.datetime64):
        period_start = ds["time_bounds"].isel(nt=0).values
        return ds.assign_coords(time=("time", period_start))
    raise ValueError(
        "cannot normalise the time axis: this file has no usable `time_bounds`, "
        "so the averaging period is unknown. JULES stamps records at the END of "
        "their averaging period, so using the raw `time` values would silently "
        "shift every result by one period. Inspect the file before proceeding."
    )


def _mask_missing_data_sentinel(data, sentinel: float):
    """Mask JULES/UM 'unset' points, which the declared fill value does NOT catch.

    The delivered files declare ``_FillValue = missing_value = -1e20``, so any
    CF-compliant reader (xarray included) masks that automatically. But unset
    ANCILLARY points are written as **-1e10**, which is not the declared fill
    value and therefore survives as apparently-valid data. Averaging one of those
    into a result would produce a catastrophically wrong number with no warning.

    We mask anything at or below ``sentinel`` (default -1e9). Real hydrological
    quantities are never within nine orders of magnitude of that, so this cannot
    remove valid data. See data_notes.md, "Soil ancillary".
    """
    return data.where(data > sentinel)


def open_lsm(path, variables: dict, constants: dict | None = None,
             seconds_per_day: int | None = None,
             chunks: dict | None = None) -> xr.Dataset:
    """Open one JULES output, convert units, and fix the time axis.

    Works for both file families: the 211-day SEAS5.1 storyline runs and the
    420-month historical run. Nothing here is daily-specific — the time fix reads
    ``time_bounds``, and the unit rules are per-variable.

    Parameters
    ----------
    path : str or Path
        A JULES ``*.nc`` scenario or historical output (NetCDF-3).
    variables : dict
        The ``variables`` block of config.yaml: analysis-name -> {var, kind,
        units_out, ...}. Each on-disk variable is renamed to its analysis name
        and converted:

        * ``kind: flux``  — kg m-2 s-1, multiplied by ``seconds_per_day`` to give
          mm/day (kg m-2 == 1 mm of water).
        * ``kind: state`` — kg m-2 == mm ALREADY, left unscaled.
        * ``divide_by: <constant name>`` — applied BEFORE the flux conversion.
          Used for evapotranspiration: JULES has no ET output, so we take the
          surface latent heat flux (W m-2 = J s-1 m-2) and divide by the latent
          heat of vaporisation (J kg-1), which leaves a water flux in kg m-2 s-1.
    constants : dict, optional
        The ``constants`` block of config.yaml. Supplies ``seconds_per_day``, any
        constant named by a ``divide_by``, and ``missing_data_sentinel``.
    seconds_per_day : int, optional
        Overrides ``constants["seconds_per_day"]``. Defaults to 86400.
    chunks : dict, optional
        dask chunking; defaults to one chunk per array (see ``_DEFAULT_CHUNKS``).

    Returns
    -------
    xarray.Dataset
        Variables named by analysis name, in output units, with a period-start
        time axis and the 2-D ``latitude``/``longitude`` coordinates preserved.
        Downstream code never sees ``kg m-2 s-1``, ``W m-2``, end-of-period
        stamps, or unmasked missing-data sentinels.
    """
    constants = constants or {}
    if seconds_per_day is None:
        seconds_per_day = constants.get("seconds_per_day", 86400)
    sentinel = constants.get("missing_data_sentinel")

    raw = xr.open_dataset(path, chunks=_DEFAULT_CHUNKS if chunks is None else chunks)
    raw = _normalise_time_to_period_start(raw)

    out = xr.Dataset(attrs={"source_file": str(path)})
    for analysis_name, spec in variables.items():
        source_var = spec["var"]
        if source_var not in raw:
            continue  # tolerate configs naming variables absent from this file
        data = raw[source_var]
        long_name = data.attrs.get("long_name", analysis_name)

        if sentinel is not None:
            data = _mask_missing_data_sentinel(data, sentinel)

        # Order matters: convert the source quantity into a water flux FIRST, then
        # apply the seconds-per-day rule. Doing it the other way round would be
        # arithmetically identical here but obscures what each step means.
        divide_by = spec.get("divide_by")
        if divide_by is not None:
            if divide_by not in constants:
                raise KeyError(
                    f"variable {analysis_name!r} asks to divide by "
                    f"{divide_by!r}, which is not defined in config constants"
                )
            data = data / constants[divide_by]

        if spec["kind"] == "flux":
            data = data * seconds_per_day  # kg m-2 s-1 -> mm/day
        # 'state' (kg m-2 == mm) is already in output units; do NOT scale it.

        data.attrs["units"] = spec["units_out"]
        data.attrs["long_name"] = long_name
        data.attrs["source_var"] = source_var
        if divide_by is not None:
            data.attrs["derivation"] = f"{source_var} / {divide_by}"
        out[analysis_name] = data

    for coord in ("latitude", "longitude"):
        if coord in raw.coords or coord in raw:
            out = out.assign_coords({coord: raw[coord]})
    return out


def open_driving(path, seconds_per_day: int = 86400, var: str = "Rainf") -> xr.DataArray:
    """Open the SEAS5.1 rainfall forcing (Rainf.nc) and return mm/day.

    Rainf.nc is HDF5 (opened via h5netcdf/netCDF4) with 1-D lat/lon and is stamped
    on the calendar day, so — unlike the JULES outputs — its time axis needs NO
    shift. Returns a DataArray named ``precip`` in mm/day.
    """
    ds = xr.open_dataset(path)
    rain = ds[var] * seconds_per_day
    rain.attrs["units"] = "mm/day"
    rain.attrs["long_name"] = ds[var].attrs.get("long_name", "rainfall rate")
    rain.name = "precip"
    return rain


def open_scenario(cfg: dict, scenario_id: str, storyline_id: str,
                  **kwargs) -> xr.Dataset:
    """Open one land cover's run of one storyline, by their config ids.

    BOTH ids are required. A scenario is a land cover, a storyline is an event,
    and the delivery is one file per pair, so neither alone identifies a run.
    (Before 2026-08-05 the filename hung off the scenario, which only worked while
    there was a single storyline.)

    See :func:`open_lsm` for the unit and time conventions applied.

    Parameters
    ----------
    scenario_id : str
        A land cover, e.g. ``"degraded"``. Must appear in ``cfg["scenarios"]``.
    storyline_id : str
        An event, e.g. ``"event_A"``. Must appear in ``cfg["storylines"]``.

    Returns
    -------
    xarray.Dataset
        Hydrology-named variables in mm/day (fluxes) and mm (states), on the full
        delivered domain. ``attrs`` records ``scenario_id`` and ``storyline_id``
        so a dataset passed around on its own can still say what it is.

    Raises
    ------
    KeyError
        If either id is unknown.
    FileNotFoundError
        If either is marked ``available: false``, or the storyline names no file
        for that land cover.
    """
    scenario = next((s for s in cfg["scenarios"] if s["id"] == scenario_id), None)
    if scenario is None:
        raise KeyError(f"no scenario with id {scenario_id!r}")
    if not scenario.get("available", True):
        raise FileNotFoundError(
            f"scenario {scenario_id!r} is marked available: false in config.yaml "
            f"— its output file has not been delivered yet"
        )

    storyline = next((s for s in cfg["storylines"] if s["id"] == storyline_id), None)
    if storyline is None:
        raise KeyError(f"no storyline with id {storyline_id!r}")
    if not storyline.get("available", True):
        raise FileNotFoundError(
            f"storyline {storyline_id!r} is marked available: false in config.yaml "
            f"— its runs have not been delivered yet"
        )
    if scenario_id not in storyline["run_paths"]:
        raise FileNotFoundError(
            f"storyline {storyline_id!r} names no file for scenario {scenario_id!r}; "
            f"it has: {sorted(storyline['run_paths'])}"
        )

    dataset = open_lsm(storyline["run_paths"][scenario_id], cfg["variables"],
                       constants=cfg["constants"], **kwargs)
    dataset.attrs["scenario_id"] = scenario_id
    dataset.attrs["storyline_id"] = storyline_id
    return dataset


def open_dump_sensitivity(cfg: dict, scenario_id: str,
                          storyline_id: str | None = None, **kwargs) -> xr.Dataset:
    """Open the dump-sensitivity twin of a scenario, by the scenario's config id.

    The returned run uses ``scenario_id``'s LAND COVER but starts from the dump
    (JULES restart state) of the scenario named in its ``dump_from`` field —
    ``degraded`` for everything delivered so far. Comparing it against the *main*
    run of the same scenario isolates the effect of the initial state; comparing it
    against the baseline isolates the effect of the land cover itself.

    Units, time stamps and masking are identical to :func:`open_scenario`, so the
    two are directly comparable without any further handling.

    Parameters
    ----------
    storyline_id : str, optional
        Which event's twin to open. These runs were delivered for the pilot only,
        so leaving it None matches on land cover alone, which is unambiguous
        today. Pass it whenever you have it: matching a twin to the wrong event
        would subtract two different storms and report the difference as a
        land-cover effect.

    Raises
    ------
    FileNotFoundError
        If no dump-sensitivity run is delivered for that scenario, listing what IS
        available.
    """
    for run in cfg.get("dump_sensitivity", []):
        if run["scenario_id"] != scenario_id:
            continue
        if storyline_id is not None and run.get("storyline_id") != storyline_id:
            continue
        if not run.get("available", True):
            break
        dataset = open_lsm(run["path"], cfg["variables"],
                           constants=cfg["constants"], **kwargs)
        dataset.attrs["land_cover_from"] = scenario_id
        dataset.attrs["dump_from"] = run["dump_from"]
        if "storyline_id" in run:
            dataset.attrs["storyline_id"] = run["storyline_id"]
        return dataset

    delivered = [(r["scenario_id"], r.get("storyline_id"))
                 for r in available_dump_sensitivity_runs(cfg)]
    raise FileNotFoundError(
        f"no dump-sensitivity run delivered for scenario {scenario_id!r}"
        + (f" and storyline {storyline_id!r}" if storyline_id else "")
        + f". Available (scenario, storyline): {delivered or 'none'}"
    )


# The historical runs are 12,784 DAILY records on the same pre-cropped 12 x 16 box.
# Each 2-D field is only ~20 MB in total, but `smcl` (4 soil layers) and `frac`
# (13 surface types) are 4-13x that, so we still chunk along time. 2000 days keeps
# each chunk comfortably small while leaving only seven chunks to schedule — far
# less scheduling overhead than the 120-step chunks the old monthly file needed.
_HISTORICAL_CHUNKS = {"time": 2000, "y": -1, "x": -1}


def open_historical(cfg: dict, scenario_id: str = "degraded",
                    resolution: str = "daily", **kwargs) -> xr.Dataset:
    """Open a historical (observation-forced) run by scenario id and resolution.

    The historical runs give the climatological range against which a storyline
    event is judged. Be explicit about ``resolution``: monthly and daily files
    support different metrics, because a "max 1-day runoff" cannot be recovered
    from monthly means (see :func:`src.metrics.require_daily`).

    The current delivery is DAILY for all three land covers, which is why that is
    the default. The monthly code path is retained and still correct — a future
    delivery may be coarse again, and ``metrics.require_daily`` is what keeps a
    daily-only metric from being computed from it.

    Raises
    ------
    FileNotFoundError
        If no such run is delivered yet, listing what IS available so the caller
        can see how far the historical set has arrived.
    """
    for run in cfg["historical"]["runs"]:
        if run["scenario_id"] == scenario_id and run["resolution"] == resolution:
            if not run.get("available", True):
                break
            chunks = kwargs.pop("chunks", _HISTORICAL_CHUNKS)
            dataset = open_lsm(run["path"], cfg["variables"],
                               constants=cfg["constants"], chunks=chunks, **kwargs)
            dataset.attrs["historical_period"] = cfg["historical"]["period"]
            dataset.attrs["historical_resolution"] = resolution
            dataset.attrs["forcing"] = cfg["historical"]["forcing"]
            return dataset

    delivered = [f"{r['scenario_id']} ({r['resolution']})"
                 for r in available_historical_runs(cfg)]
    raise FileNotFoundError(
        f"no historical run delivered for scenario {scenario_id!r} at "
        f"{resolution!r} resolution. Available: {delivered or 'none'}"
    )


# ---------------------------------------------------------------------------
# Boundary + spatial subsetting
# ---------------------------------------------------------------------------
def land_cover_available(cfg: dict, scenario_id: str = "degraded") -> bool:
    """Have the land-cover GeoTIFFs been exported from the geodatabase yet?

    The exports are produced by ``scripts/export_land_cover.py``, which needs an
    external GDAL and is therefore NOT part of `uv sync` — see the README. They are
    also written into `data/`, which is git-ignored, so a fresh clone will not have
    them. Anything that draws the regional map should check this first and skip
    rather than fail: the land cover is context for one figure, and its absence
    must not stop the analysis.
    """
    land_cover = cfg.get("land_cover")
    if not land_cover:
        return False
    map_path = land_cover.get("map_paths", {}).get(scenario_id)
    return bool(map_path
                and Path(map_path).is_file()
                and Path(land_cover["class_table_path"]).is_file())


def open_land_cover_map(path) -> xr.DataArray:
    """Open an exported categorical land-cover GeoTIFF as a labelled 2-D array.

    Reads one of the ``data/derived/land_cover_*.tif`` files written by
    ``scripts/export_land_cover.py`` out of the ArcGIS geodatabase. Pixel values
    are codes into the shared class table (see :func:`load_land_cover_classes`);
    ``0`` means no data (ocean, or outside the mapped area).

    The export already put every scenario on ONE shared code scheme. Inside the
    geodatabase each scenario numbers its own classes alphabetically, so the same
    code means different things in different rasters — never read those directly.

    Returns
    -------
    xarray.DataArray
        Dims ``(latitude, longitude)`` with 1-D coordinates of pixel centres, in
        the CRS of the file (EPSG:4326). Integer codes; 0 = no data.
    """
    with rasterio.open(path) as src:
        codes = src.read(1)
        transform = src.transform
        height, width = src.height, src.width
    # Pixel CENTRES, so pcolormesh(shading="nearest") puts each cell where it belongs.
    longitude = transform.c + transform.a * (np.arange(width) + 0.5)
    latitude = transform.f + transform.e * (np.arange(height) + 0.5)

    land_cover = xr.DataArray(
        codes, dims=("latitude", "longitude"),
        coords={"latitude": latitude, "longitude": longitude},
        name="land_cover",
    )
    land_cover.attrs["description"] = "land-cover class code; 0 = no data"
    land_cover.attrs["source_file"] = str(path)
    return land_cover


def load_land_cover_classes(path) -> pd.DataFrame:
    """Read the land-cover class table: code -> class name -> hex colour.

    Written by ``scripts/export_land_cover.py`` from the geodatabase's raster
    attribute tables joined to ``data/colours_lc_classes.xlsx``. One table serves
    every scenario, because the export remaps them all onto a shared code scheme.

    Returns
    -------
    pandas.DataFrame
        Columns ``code`` (int), ``class_name`` (str), ``colour`` (hex RGB, no '#').
    """
    classes = pd.read_csv(path)
    missing = {"code", "class_name", "colour"} - set(classes.columns)
    if missing:
        raise ValueError(
            f"{Path(path).name} is missing column(s) {sorted(missing)}; "
            f"re-run scripts/export_land_cover.py to regenerate it"
        )
    return classes


# ---------------------------------------------------------------------------
# Elevation
# ---------------------------------------------------------------------------
def elevation_available(cfg: dict) -> bool:
    """Has the elevation raster been fetched yet?

    Written by ``scripts/fetch_elevation.py``, which needs network once, into
    `data/derived/` which is git-ignored — so a fresh clone will not have it.
    Anything that draws the thematic map or reports mean elevation per sub-basin
    should check this first and skip rather than fail. Elevation is an
    explanatory axis, not an input to any hydrological metric, so its absence
    must not stop the analysis. Same contract as :func:`land_cover_available`.
    """
    elevation = cfg.get("elevation")
    return bool(elevation and Path(elevation["path"]).is_file())


def open_elevation(path) -> xr.DataArray:
    """Open the elevation GeoTIFF as a labelled 2-D array, in metres.

    Reads ``data/derived/elevation.tif``, written once by
    ``scripts/fetch_elevation.py`` from Copernicus DEM GLO-90. Ocean and any
    unmapped pixel come back as NaN, so a mean over a coastal sub-basin is
    land-only without further masking.

    The dim naming (1-D ``latitude``/``longitude``) matches
    :func:`open_land_cover_map` and deliberately DIFFERS from the JULES grid's
    2-D ``(y, x)`` coordinates — this is a plain raster on its own regular grid,
    not model output, and the two are never combined cell-for-cell.

    Returns
    -------
    xarray.DataArray
        Dims ``(latitude, longitude)`` with 1-D coordinates of pixel centres, in
        the CRS of the file (EPSG:4326). Units metres. NaN where no data.
    """
    with rasterio.open(path) as src:
        elevation_m = src.read(1).astype("float32")
        transform = src.transform
        height, width = src.height, src.width
        nodata = src.nodata
    if nodata is not None:
        elevation_m = np.where(elevation_m == nodata, np.nan, elevation_m)

    # Pixel CENTRES, so pcolormesh(shading="nearest") puts each cell where it belongs.
    longitude = transform.c + transform.a * (np.arange(width) + 0.5)
    latitude = transform.f + transform.e * (np.arange(height) + 0.5)

    elevation = xr.DataArray(
        elevation_m, dims=("latitude", "longitude"),
        coords={"latitude": latitude, "longitude": longitude},
        name="elevation",
    )
    elevation.attrs["units"] = "m"
    elevation.attrs["long_name"] = "elevation above sea level"
    elevation.attrs["source_file"] = str(path)
    return elevation


# Interior rings smaller than this (square degrees) are treated as digitisation
# slivers when dissolving and are filled in. Adjacent HydroBASINS sub-basins do not
# share vertex-for-vertex edges, so unioning them leaves dozens of hairline gaps —
# 63 of them here, the largest 2.6e-5 deg2, together 0.007% of the catchment.
#
# The threshold is 0.005 deg2: about 8% of a 0.25 degree grid cell, so it is two
# orders of magnitude above the slivers observed and still far below anything that
# could swallow a grid-cell centre. A genuine hole (an endorheic depression) would
# be larger than this and is deliberately KEPT. None of the nine sub-basins is
# endorheic (`ENDO` is 0 for all), so nothing here should be preserved.
_MAX_SLIVER_AREA_DEG2 = 0.005


def _fill_sliver_holes(polygon, max_area: float = _MAX_SLIVER_AREA_DEG2):
    """Remove hairline interior rings left behind by unioning adjacent polygons.

    Returns ``(geometry, n_filled)``. Holes at or above ``max_area`` are kept, so a
    real interior feature survives while topology noise does not. Handles both
    Polygon and MultiPolygon; anything else is returned untouched.
    """
    if polygon.geom_type == "MultiPolygon":
        parts, total = [], 0
        for part in polygon.geoms:
            filled, n = _fill_sliver_holes(part, max_area)
            parts.append(filled)
            total += n
        return shapely.MultiPolygon(parts), total

    if polygon.geom_type != "Polygon":
        return polygon, 0

    keep = [ring for ring in polygon.interiors
            if shapely.Polygon(ring).area >= max_area]
    n_filled = len(polygon.interiors) - len(keep)
    if n_filled == 0:
        return polygon, 0
    return shapely.Polygon(polygon.exterior, keep), n_filled


def load_boundary(path, name_field: str | None = None,
                  name_value: str | None = None,
                  dissolve: bool = False) -> gpd.GeoDataFrame:
    """Read a boundary shapefile, optionally selecting one feature or merging all.

    One function serves all three layers the project uses, because they differ only
    in how the file's features are reduced to the geometry we want:

    * the ADM2 district — one named feature out of a file that may hold several,
      so pass ``name_field="shapeName", name_value="Morondava"``;
    * the nine sub-basins — every feature, drawn as separate outlines, so pass
      neither;
    * the catchment — those same nine unioned into a single drainage polygon, so
      pass ``dissolve=True``.

    Parameters
    ----------
    path : str or Path
        A vector file geopandas can read (a shapefile here).
    name_field, name_value : str, optional
        Select the feature whose ``name_field`` equals ``name_value``. Both must be
        given together; omit both to keep every feature.
    dissolve : bool
        Union all remaining features into ONE row, then fill hairline interior
        rings (see ``_fill_sliver_holes``). Attribute columns are dropped, because
        summing or averaging them across sub-basins would be wrong for most of the
        HydroBASINS fields (an area sums, a mean slope does not).

    Returns
    -------
    geopandas.GeoDataFrame
        In the file's own CRS (EPSG:4326 for everything delivered here, the same
        as the model grid, so no reprojection is needed before clipping). When
        dissolved, ``gdf.attrs["sliver_holes_filled"]`` records how many gaps were
        closed, so the repair is reported rather than silent.

    Raises
    ------
    ValueError
        If a name filter matches nothing — a silent empty boundary would clip the
        dataset to zero cells and only surface much later as an all-NaN result.
    """
    gdf = gpd.read_file(path)

    if name_field is not None and name_value is not None:
        gdf = gdf[gdf[name_field] == name_value]
        if gdf.empty:
            raise ValueError(
                f"no boundary feature with {name_field} == {name_value!r} in {path}"
            )

    if dissolve:
        merged, n_filled = _fill_sliver_holes(gdf.union_all())
        gdf = gpd.GeoDataFrame(geometry=[merged], crs=gdf.crs)
        gdf.attrs["sliver_holes_filled"] = n_filled

    return gdf


def load_map_boundaries(cfg: dict) -> dict[str, gpd.GeoDataFrame]:
    """Read every boundary layer named in the config, keyed by layer name.

    One call gives the whole set the notebook needs: the catchment that selects the
    analysis cells, plus the reference outlines drawn on every map. Which one is
    which is a config question, not a code question — see :func:`analysis_boundary`.

    Returns
    -------
    dict
        Layer name -> GeoDataFrame, e.g. ``{"catchment": ..., "subcatchments": ...,
        "municipal": ...}``. Pass this whole dict to the plotting functions; pass
        ``boundaries["catchment"]`` to :func:`clip_to_morondava`.
    """
    return {
        name: load_boundary(layer["path"],
                            name_field=layer.get("name_field"),
                            name_value=layer.get("name_value"),
                            dissolve=layer.get("dissolve", False))
        for name, layer in cfg["boundaries"]["layers"].items()
    }


def load_subcatchments(cfg: dict, elevation=None) -> gpd.GeoDataFrame:
    """The nine sub-basins as separate rows, with their attributes and an order.

    ``load_map_boundaries`` gives the sub-basins too, but the analysis layer is
    the DISSOLVED union and dissolving drops every attribute column. This is the
    only route to the per-basin HydroBASINS fields, and it is what notebook 02
    iterates over to produce a value per sub-basin.

    Two columns are added:

    * ``subcatchment`` — a short label for panel titles and table rows, built
      from ``boundaries.subcatchment_id_field`` (``PFAF_ID``), e.g. ``"SB1"``.
      The full id stays in its original column, so nothing is lost.
    * ``mean_elevation_m`` — area-mean elevation from the DEM, when one is
      passed. NaN otherwise, and the elevation ordering then falls back to id.

    Parameters
    ----------
    elevation : xarray.DataArray, optional
        From :func:`open_elevation`. Guard the call with
        :func:`elevation_available` — this is the one optional input.

    Returns
    -------
    geopandas.GeoDataFrame
        One row per sub-basin, sorted per ``boundaries.subcatchment_order``
        (``elevation`` sorts lowland to highland, so a 9-panel grid reads as a
        topographic gradient; ``id`` sorts by the id field). Index is reset, so
        row order IS panel order.
    """
    boundaries = cfg["boundaries"]
    layer = boundaries["layers"]["subcatchments"]
    subcatchments = load_boundary(layer["path"])

    id_field = boundaries.get("subcatchment_id_field", "PFAF_ID")
    if id_field not in subcatchments.columns:
        raise ValueError(
            f"boundaries.subcatchment_id_field is {id_field!r}, which is not a "
            f"column of {Path(layer['path']).name}; it has: "
            f"{sorted(c for c in subcatchments.columns if c != 'geometry')}"
        )
    # "SB1".."SB9" from the last digits of the PFAF id, which run 1815001..1815009.
    # Short enough for a panel title; the full id stays in its own column.
    ids = subcatchments[id_field].astype(str)
    suffix_start = len(ids.iloc[0]) - 1 if ids.str.len().nunique() == 1 else 0
    subcatchments["subcatchment"] = "SB" + ids.str[suffix_start:].str.lstrip("0")

    subcatchments["mean_elevation_m"] = (
        _mean_elevation_per_polygon(elevation, subcatchments)
        if elevation is not None else np.nan
    )

    order = boundaries.get("subcatchment_order", "id")
    sort_column = ("mean_elevation_m"
                   if order == "elevation"
                   and subcatchments["mean_elevation_m"].notna().all()
                   else id_field)
    return subcatchments.sort_values(sort_column).reset_index(drop=True)


def select_subcatchments(subcatchments: gpd.GeoDataFrame,
                         cfg: dict) -> gpd.GeoDataFrame:
    """The sub-basins the per-basin analysis reports, per ``subcatchment_selection``.

    ``"all"`` (the default, and what an absent key means) returns the frame
    unchanged. A list keeps only the named sub-basins, so the 9-panel grids, the
    per-sub-basin tables and the per-basin headline rows all shrink together.

    Rows come back in the FRAME's order, which is the elevation order set by
    :func:`load_subcatchments`, not in the order the config happens to list them.
    Panel order is a scientific choice made once; a config listing must not
    silently reorder every grid in the notebook.

    This CANNOT move a whole-catchment number. The union is aggregated from the
    dissolved catchment polygon, not from these rows, so the catchment-scale
    series, metrics and headline table are the same whatever is selected. Keep the
    unfiltered frame around for anything describing the catchment as a whole (the
    thematic map, the total area, the parts-sum-to-whole weight check).

    Parameters
    ----------
    subcatchments : geopandas.GeoDataFrame
        From :func:`load_subcatchments`, carrying the ``subcatchment`` column.

    Returns
    -------
    geopandas.GeoDataFrame
        The selected rows, index reset, so row order is still panel order.

    Raises
    ------
    ValueError
        If any name is not a sub-basin of this shapefile. Lists every unknown name
        at once, and the names that do exist, the same contract as
        ``_validate_config``.
    """
    selection = cfg["boundaries"].get("subcatchment_selection", "all")
    if selection == "all":
        return subcatchments

    available = list(subcatchments["subcatchment"])
    unknown = [name for name in selection if name not in available]
    if unknown:
        raise ValueError(
            f"boundaries.subcatchment_selection names sub-basins that are not in "
            f"this shapefile: {unknown}. Available: {available}"
        )

    kept = subcatchments[subcatchments["subcatchment"].isin(selection)]
    return kept.reset_index(drop=True)


def _mean_elevation_per_polygon(elevation, polygons) -> np.ndarray:
    """Area-mean elevation (m) inside each polygon, one value per row.

    A plain unweighted mean over the DEM pixels whose CENTRE falls inside the
    polygon. No cos(latitude) weighting: the DEM is 3 arc-second, so a polygon
    spans thousands of rows and the cell-area variation across one sub-basin is
    far below the DEM's own vertical error. NaN pixels (ocean) are skipped, so a
    coastal basin's mean is land-only.

    Rasterising each polygon is much faster than testing pixel centres directly:
    the DEM here is ~3600 x 3600, and 13 million point-in-polygon tests per basin
    would dominate the notebook's runtime.
    """
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin

    longitude = elevation["longitude"].values
    latitude = elevation["latitude"].values
    # Reconstruct the affine transform from the pixel-centre coordinates. Exact for
    # a regular grid: step back half a pixel from the first centre to reach the
    # raster's outer corner, which is what from_origin expects.
    pixel_width = float(longitude[1] - longitude[0])
    pixel_height = float(latitude[0] - latitude[1])
    transform = from_origin(longitude[0] - pixel_width / 2,
                            latitude[0] + pixel_height / 2,
                            pixel_width, pixel_height)

    values = elevation.values
    means = []
    for geometry in polygons.geometry:
        # geometry_mask returns True OUTSIDE the shape by default, hence invert.
        inside = geometry_mask([geometry], out_shape=values.shape,
                               transform=transform, invert=True)
        means.append(float(np.nanmean(np.where(inside, values, np.nan))))
    return np.array(means)


def analysis_boundary_name(cfg: dict) -> str:
    """The name of the layer that defines the analysis unit (``role: analysis``).

    ``_validate_config`` has already guaranteed there is exactly one, so this is a
    lookup, not a search. Use it instead of hardcoding ``"catchment"``, so swapping
    the analysis unit stays a config edit.
    """
    return next(name for name, layer in cfg["boundaries"]["layers"].items()
                if layer.get("role") == "analysis")


def clip_to_morondava(ds, gdf, method: str = "center", drop: bool = True):
    """Subset a gridded dataset to the cells covered by a polygon.

    The caller supplies the polygon, so this function is not tied to any one
    boundary. In the analysis it is always the catchment (the union of the nine
    sub-basins); pass ``boundaries["catchment"]`` from :func:`load_map_boundaries`
    and ``cfg["boundaries"]["clip_method"]``.

    The JULES grid stores ``latitude``/``longitude`` as 2-D ``(y, x)`` coordinates,
    so ``.sel()`` cannot be used; we build a boolean ``(y, x)`` mask instead. Two
    selection rules are offered:

      * ``method="center"`` (default) keeps only cells whose CENTRE lies inside the
        polygon. Over the Morondava catchment this gives 29 cells spanning
        ~20,300 km2, within 6% of the true 21,658.
      * ``method="intersect"`` keeps every cell whose 0.25 degree footprint overlaps
        the polygon (all-touched). More inclusive, but at this catchment size it
        gives 51 cells spanning ~35,700 km2, a 65% overshoot. It was the right rule
        for the much smaller ADM2 district the pilot originally used, where the
        edge effect was minor.

    Neither weights a cell by the fraction of its area inside the polygon — that
    refinement is noted in data_notes.md as a future option. With ``drop=True`` the
    result is trimmed to the bounding block of selected cells, leaving non-selected
    cells inside that block as NaN.
    """
    lon = ds["longitude"]
    lat = ds["latitude"]
    polygon = gdf.union_all()

    if method == "center":
        mask = shapely.contains_xy(polygon, lon.values, lat.values)
    elif method == "intersect":
        # Regular grid: infer the cell size from the coordinate spacing, then test
        # each cell's footprint. Only cells near the hull are tested, for speed.
        dx = float(np.nanmedian(np.abs(np.diff(lon.values, axis=1))))
        dy = float(np.nanmedian(np.abs(np.diff(lat.values, axis=0))))
        minx, miny, maxx, maxy = polygon.bounds
        near = ((lon.values >= minx - dx) & (lon.values <= maxx + dx) &
                (lat.values >= miny - dy) & (lat.values <= maxy + dy))
        footprints = shapely.box(
            lon.values[near] - dx / 2, lat.values[near] - dy / 2,
            lon.values[near] + dx / 2, lat.values[near] + dy / 2,
        )
        mask = np.zeros(lon.shape, dtype=bool)
        mask[near] = shapely.intersects(polygon, footprints)
    else:
        raise ValueError(f"method must be 'intersect' or 'center', got {method!r}")

    mask_da = xr.DataArray(mask, dims=lon.dims, coords=lon.coords)
    clipped = ds.where(mask_da, drop=drop)
    clipped.attrs["clip"] = f"Morondava catchment ({method})"
    return clipped


def model_domain_extent(ds, margin: float = 0.0) -> list[float]:
    """The map view covering exactly the cells the model was run on.

    Returns ``[lon_min, lon_max, lat_min, lat_max]`` at the OUTER EDGES of the
    corner cells, not their centres, so a map framed on it shows whole grid boxes
    with nothing clipped in half.

    Derived from the delivered grid rather than written in config.yaml on purpose:
    it is a property of the delivery, so deriving it means it cannot drift when the
    domain changes. The cell size is inferred from the coordinate spacing, so this
    works for any regular grid, not just the 0.25 degree one.

    For a raster with 1-D coordinates (land cover, elevation) use
    :func:`raster_extent`, which applies the same rule to that coordinate shape.

    Parameters
    ----------
    ds : xarray.Dataset or DataArray
        Anything carrying the 2-D ``latitude``/``longitude`` coordinates the JULES
        output uses. Pass the UNCLIPPED domain; a clipped one gives the extent of
        the clip, which is a different (and usually smaller) question.
    margin : float
        Extra degrees added on all four sides. 0 frames tightly on the data.

    Returns
    -------
    list of float
        ``[lon_min, lon_max, lat_min, lat_max]``, ready for
        ``cartopy.GeoAxes.set_extent``.
    """
    lon = ds["longitude"].values
    lat = ds["latitude"].values
    # Half a cell, from the median spacing along each axis: robust to the NaN
    # padding a clipped dataset carries, where a plain diff of the edge would not be.
    half_dx = float(np.nanmedian(np.abs(np.diff(lon, axis=1)))) / 2
    half_dy = float(np.nanmedian(np.abs(np.diff(lat, axis=0)))) / 2
    return [
        float(np.nanmin(lon)) - half_dx - margin,
        float(np.nanmax(lon)) + half_dx + margin,
        float(np.nanmin(lat)) - half_dy - margin,
        float(np.nanmax(lat)) + half_dy + margin,
    ]


def raster_extent(field, margin: float = 0.0) -> list[float]:
    """The map view covering exactly the pixels of a 1-D-coordinate raster.

    The land-cover and elevation rasters carry 1-D ``latitude``/``longitude`` pixel
    centres where the JULES output carries 2-D ones, so
    :func:`model_domain_extent` cannot read them. Same rule and same reason:
    return the OUTER EDGES so a map framed on it shows whole pixels, and derive it
    from the file rather than from config so the view cannot drift from the data.

    Parameters
    ----------
    field : xarray.DataArray
        From :func:`open_land_cover_map` or :func:`open_elevation`.
    margin : float
        Extra degrees added on all four sides. 0 frames tightly on the raster.

    Returns
    -------
    list of float
        ``[lon_min, lon_max, lat_min, lat_max]``, ready for
        ``cartopy.GeoAxes.set_extent``.
    """
    lon = field["longitude"].values
    lat = field["latitude"].values
    # Half a pixel from the median spacing, matching model_domain_extent. Latitude
    # usually runs north to south on these rasters, hence the absolute value.
    half_dx = float(np.nanmedian(np.abs(np.diff(lon)))) / 2
    half_dy = float(np.nanmedian(np.abs(np.diff(lat)))) / 2
    return [
        float(np.nanmin(lon)) - half_dx - margin,
        float(np.nanmax(lon)) + half_dx + margin,
        float(np.nanmin(lat)) - half_dy - margin,
        float(np.nanmax(lat)) + half_dy + margin,
    ]


def filename_slug(label: str) -> str:
    """Turn a human label into a safe lowercase filename fragment.

    Used to give one output file per surface type, so a figure can be found by
    the name a hydrologist would use. Everything that is not a letter or digit
    becomes a single underscore, and leading/trailing underscores are dropped:

        "Tropical broadleaf evergreen tree" -> "tropical_broadleaf_evergreen_tree"
        "C3 grass"                          -> "c3_grass"
        "Snow / ice"                        -> "snow_ice"
    """
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
