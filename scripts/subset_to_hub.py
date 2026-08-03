"""Crop a full-domain JULES output down to the Morondava catchment.

WHY THIS EXISTS
---------------
The daily historical runs are ~153 GB each on the full 128 x 168 domain, but the
analysis only ever uses the few dozen grid cells over the Morondava catchment —
well under 1% of every field. Carrying the full domain around is impractical
(three land covers would be ~460 GB), so each delivery is cropped once, here, and
the analysis reads the small result.

WHAT IT PRODUCES
----------------
A file that is a **drop-in replacement** for the original: same variable names,
same raw units (kg m-2 s-1 etc.), same `time_bounds`, same 2-D latitude/longitude
coordinates — just spatially cropped. Nothing is converted or renamed here, so
`src.io.open_lsm` treats the cropped file exactly as it would the original. Keep
it that way: this script is a spatial crop and nothing more. Unit and time
conventions belong in `src/io.py`, in one place.

USAGE
-----
    uv run python scripts/subset_to_hub.py <input.nc> <output.nc>

    # then, in config.yaml, point the historical run at the cropped file and
    # flip `available: true`.

Reading 153 GB takes roughly half an hour on a laptop. The output is ~40 MB.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import xarray as xr

# Make `src` importable when this is run as a plain script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io import (analysis_boundary_name, clip_to_morondava,  # noqa: E402
                    load_map_boundaries, load_config)


# Variables worth keeping. Everything the analysis reads, plus `frac` for the
# land-cover maps and `time_bounds` because io.open_lsm requires it to undo the
# end-of-period time stamping. Ancillary fields (sm_sat, satcon, ...) are kept
# too: they are tiny and they are how we diagnose the soil problem.
ANCILLARY_VARS = ["sm_sat", "sm_crit", "sm_wilt", "satcon", "sathh"]
EXTRA_VARS = ["frac", "time_bounds"]

# Read a few hundred days at a time. Small enough that one chunk is a modest
# allocation, large enough that we are not paying per-chunk overhead 12784 times.
READ_CHUNKS = {"time": 365}


def variables_to_keep(cfg: dict, available: set[str]) -> list[str]:
    """The on-disk variable names to carry into the cropped file.

    Driven by config.yaml so that adding a variable to the analysis automatically
    adds it here — there is no second list to keep in sync.
    """
    wanted = [spec["var"] for spec in cfg["variables"].values()]
    wanted += ANCILLARY_VARS + EXTRA_VARS
    # Preserve order, drop duplicates, and skip anything this file does not have.
    seen: set[str] = set()
    kept = []
    for name in wanted:
        if name in available and name not in seen:
            seen.add(name)
            kept.append(name)
    return kept


def subset_to_hub(input_path: Path, output_path: Path, cfg: dict) -> None:
    """Crop one full-domain file to the catchment and write it, preserving units."""
    catchment = load_map_boundaries(cfg)[analysis_boundary_name(cfg)]

    # decode_cf=False keeps the raw stored values and attributes untouched, so the
    # cropped file is a faithful copy. The one exception is `time_bounds`, which
    # clip_to_morondava does not touch anyway (it has no y/x dimensions).
    raw = xr.open_dataset(input_path, chunks=READ_CHUNKS)
    kept = variables_to_keep(cfg, set(raw.variables))
    print(f"keeping {len(kept)} variables: {', '.join(kept)}")

    # Split by whether a variable is actually gridded. `time_bounds` has no y/x,
    # so it must bypass the clip and be re-attached afterwards.
    gridded = [name for name in kept
               if {"y", "x"} <= set(raw[name].dims)]
    ungridded = [name for name in kept if name not in gridded]

    # Deliberately "intersect", NOT the analysis rule in cfg["boundaries"]. This
    # crop is permanent and the analysis rule is not: cropping with the more
    # inclusive footprint rule keeps every cell that a later switch back to
    # "intersect" would ask for. Cropping with "center" would silently throw those
    # cells away, and the only fix would be re-reading the 153 GB original.
    clipped = clip_to_morondava(raw[gridded], catchment, method="intersect")
    for name in ungridded:
        clipped[name] = raw[name]

    # Count cells the clip actually KEPT, not the bounding block. latitude is a
    # coordinate and survives the mask, so counting it would report the block size.
    # `precip` is finite everywhere on land and sea, so it reflects the mask itself.
    n_kept = int(clipped["precip"].isel(time=0).notnull().sum())
    print(f"cropped {raw.sizes['y']} x {raw.sizes['x']} -> "
          f"{clipped.sizes['y']} x {clipped.sizes['x']} bounding block, "
          f"{n_kept} cells inside the catchment, {clipped.sizes['time']} time steps")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    clipped.attrs["subset_of"] = str(input_path)
    clipped.attrs["subset_note"] = (
        "Cropped to grid cells intersecting the Morondava catchment by "
        "scripts/subset_to_hub.py. Units and time stamps are UNCHANGED from the "
        "source file."
    )

    started = time.time()
    clipped.to_netcdf(output_path)
    elapsed = time.time() - started
    size_mb = output_path.stat().st_size / 1e6
    print(f"wrote {output_path} ({size_mb:.1f} MB) in {elapsed / 60:.1f} min")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="full-domain JULES NetCDF")
    parser.add_argument("output", type=Path, help="cropped NetCDF to write")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"input file does not exist: {args.input}")

    cfg = load_config()
    subset_to_hub(args.input, args.output, cfg)


if __name__ == "__main__":
    main()
