"""
export_land_cover.py — ONE-TIME preprocessing, not part of the analysis.

Pulls the categorical land-cover rasters out of `data/landcover_arcgis.gdb` and
writes plain GeoTIFFs that the analysis can read, plus one CSV giving the class
name and colour of every code.

WHY THIS SCRIPT EXISTS
----------------------
The land cover ships as raster datasets inside an ESRI File Geodatabase. GDAL can
read those, but only from version 3.7 onward and only in a build that includes
raster support in the OpenFileGDB driver — and the GDAL bundled with the `rasterio`
wheel in this project's uv environment does NOT have it (`OpenFileGDB` appears in
the vector driver list but not the raster one). So the extraction is done once,
here, with an external GDAL, and everything downstream reads ordinary GeoTIFFs.
That keeps the analysis environment pure-uv, exactly as `subset_to_hub.py` keeps
the 153 GB crop out of the analysis path.

TWO THINGS THIS SCRIPT GETS RIGHT, both of which are easy to get wrong
---------------------------------------------------------------------
1. **Every scenario raster has its OWN class codes.** They are numbered
   alphabetically within each raster, so `rst_lc_Adjusted_c` has 23 classes and
   `rst_lc_Restored` has 13 — and value 2 means "Bush encroached savanna" in the
   first and "Grassland" in the second. Colouring them all with one lookup would
   mislabel every map and look completely plausible. We therefore read each
   raster's own attribute table and REMAP every scenario onto one shared scheme
   (the row order of `colours_lc_classes.xlsx`), so a single colour list is
   correct for all of them and the maps are directly comparable.
2. **Resampling uses `mode` (majority), never bilinear.** These are class codes.
   Averaging code 4 ("Cropland, rainfed") and code 6 ("Deforested evergreen
   forests") would produce code 5 ("Deforested deciduous forests") — a class that
   is not there.

USAGE
-----
    uv run python scripts/export_land_cover.py

Writes into `data/derived/`:
    land_cover_<scenario>.tif     one per raster in the geodatabase
    land_cover_classes.csv        code -> class name -> hex colour

Re-run it only if the geodatabase or the colour spreadsheet changes.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

REPO_ROOT = Path(__file__).resolve().parent.parent
GEODATABASE = REPO_ROOT / "data" / "landcover_arcgis.gdb"
COLOUR_TABLE = REPO_ROOT / "data" / "colours_lc_classes.xlsx"
OUTPUT_DIR = REPO_ROOT / "data" / "derived"

# Crop window: [lon_min, lon_max, lat_min, lat_max]. Cropping here rather than at
# plot time keeps the exported files manageable — the source raster is 14390 x 11100
# over all of southern Africa, of which we need Madagascar. Kept deliberately wider
# than the modelled domain so the exports stay useful if the domain moves; the
# figure zooms at plot time.
EXTENT = [41.0, 51.5, -26.5, -11.0]

# Resolution in degrees, or None to keep the source's own (~0.0028 deg, ~300 m).
#
# 0.01 (~1 km) is a compromise, and the resolution the delivered exports carry.
# Native looks better zoomed to the modelled domain, but it is 3781 x 5581 per
# scenario, and figure 09 pcolormeshes three of them: 63 million quads for a figure
# printed a few inches wide. Set None here for the sharper, slower version.
# Whenever a number is set, resampling is `mode` (majority), NEVER interpolation,
# because these are class codes.
TARGET_RESOLUTION = 0.01

# SECOND export of every raster, over the WHOLE source region (southern and eastern
# Africa plus Madagascar) for the regional figure 09b, written as
# `land_cover_<scenario>_regional.tif`.
#
# Coarsened on purpose. The source is 14390 x 11100 at ~300 m; kept at that
# resolution this window is 160 million cells per scenario, which is minutes of
# pcolormesh and hundreds of megabytes for a figure printed a few inches wide. At
# 0.02 degrees it is 2025 x 1550, the same order as the Madagascar exports.
# Downsampling uses `mode`, like every other resample here, because these are codes.
REGIONAL_EXTENT = [11.0, 51.5, -35.0, -4.0]
REGIONAL_RESOLUTION = 0.02

# Human-readable scenario names for the geodatabase's raster names.
RASTER_TO_SCENARIO = {
    "rst_lc_Adjusted_c": "adj_current",
    "rst_lc_Restored": "restored",
    "rst_lc_approp_com": "approp_combos",
    "rst_lc_Afforest_e": "afforest_exotic",
    "rst_lc_Afforest_i": "afforest_indigenous",
}


def gdal_candidate_folders() -> list[Path]:
    """Folders that might hold a gdalinfo/gdal_translate pair, likeliest first.

    Split out from find_gdal_tools below because it is all platform trivia and
    nothing else: conda and mamba put the GDAL binaries in `envs/<name>/bin` on
    macOS and Linux but in `envs/<name>/Library/bin` on Windows, and the
    system-wide install is Homebrew on a Mac, OSGeo4W or QGIS on Windows.
    Anything already on PATH wins, so an environment the user has activated
    themselves is tried before any of these guesses.
    """
    folders = []
    on_path = shutil.which("gdalinfo")
    if on_path:
        folders.append(Path(on_path).parent)

    home = Path.home()
    conda_roots = ["mambaforge", "miniforge3", "miniconda3", "anaconda3"]
    if sys.platform == "win32":
        for root in conda_roots:
            folders.extend(sorted((home / root / "envs").glob("*/Library/bin")))
        folders.append(Path(r"C:\OSGeo4W\bin"))
        folders.extend(sorted(Path(r"C:\Program Files").glob("QGIS*/bin")))
    else:
        for root in conda_roots:
            folders.extend(sorted((home / root / "envs").glob("*/bin")))
        folders.append(Path("/opt/homebrew/bin"))     # Homebrew, Apple silicon
        folders.append(Path("/usr/local/bin"))        # Homebrew, Intel
    return folders


def find_gdal_tools() -> tuple[str, str]:
    """Locate a gdalinfo/gdal_translate pair that can read FileGDB rasters.

    Tries each candidate folder in turn. Returns the two executable paths, or
    exits with an explanation — a missing external tool should say what to
    install, not fail with a confusing GDAL error three steps later.
    """
    for folder in gdal_candidate_folders():
        # shutil.which, not a plain is_file() check: on Windows the executables
        # are gdalinfo.exe and gdal_translate.exe, and only which() consults
        # PATHEXT to find them. It also skips a name that is not executable.
        gdalinfo = shutil.which("gdalinfo", path=str(folder))
        gdal_translate = shutil.which("gdal_translate", path=str(folder))
        if not (gdalinfo and gdal_translate):
            continue
        # Version alone is not enough — the build must actually carry raster
        # support in OpenFileGDB, so ask it to open the real file.
        probe = subprocess.run([gdalinfo, str(GEODATABASE)],
                               capture_output=True, text=True)
        if probe.returncode == 0 and "SUBDATASET_1_NAME" in probe.stdout:
            return gdalinfo, gdal_translate

    sys.exit(
        "No GDAL that can read FileGDB rasters was found.\n"
        "Need GDAL >= 3.7 built with raster support in the OpenFileGDB driver.\n"
        "Install one with:  conda create -n gdal -c conda-forge gdal\n"
        "(or `brew install gdal` on macOS, or the OSGeo4W installer on Windows),\n"
        "then re-run this script."
    )


def read_class_table(gdalinfo: str, subdataset: str) -> pd.DataFrame:
    """Read one raster's attribute table: its own code -> class name mapping."""
    result = subprocess.run([gdalinfo, "-json", subdataset],
                            capture_output=True, text=True, check=True)
    # Where the attribute table sits in the JSON depends on the GDAL version: at the
    # TOP level up to 3.9 (even though the text output prints it after the band
    # block), under the BAND from 3.13. Look in both rather than pinning a version.
    info = json.loads(result.stdout)
    rat = info.get("rat")
    if not rat:
        for band in info.get("bands", []):
            if band.get("rat"):
                rat = band["rat"]
                break
    if not rat:
        sys.exit(f"{subdataset} has no raster attribute table, so its class codes "
                 f"cannot be resolved to class names. Check the geodatabase.")
    fields = [f["name"] for f in rat["fieldDefn"]]
    table = pd.DataFrame([r["f"] for r in rat["row"]], columns=fields)
    return pd.DataFrame({
        "raster_value": table["Value"].astype(int),
        "class_name": table["ClassName"].astype(str).str.strip(),
    })


def crop_raster(gdal_translate: str, subdataset: str, extent, resolution):
    """Crop one geodatabase raster to `extent`, optionally coarsening it.

    Returns the pixel values and the GeoTIFF profile they came with. The crop goes
    through a temporary file rather than a pipe because gdal_translate writes a
    format, not a stream.

    `resolution` is degrees, or None to keep the source grid exactly. Resampling,
    when asked for, is ALWAYS `mode` (majority): averaging class codes 4 and 6
    would produce code 5, a class that is not there.
    """
    with tempfile.TemporaryDirectory() as tmp:
        cropped = Path(tmp) / "cropped.tif"
        command = [
            gdal_translate, "-q",
            # -projwin is (ulx uly lrx lry): upper-left then lower-right.
            "-projwin", str(extent[0]), str(extent[3]),
            str(extent[1]), str(extent[2]),
        ]
        if resolution is not None:
            command += ["-tr", str(resolution), str(resolution), "-r", "mode"]
        command += [subdataset, str(cropped)]
        subprocess.run(command, check=True)

        with rasterio.open(cropped) as src:
            return src.read(1), src.profile


def remap_to_shared_codes(values, classes, name_to_code):
    """Translate one raster's private class codes onto the shared scheme.

    Each geodatabase raster numbers its own classes alphabetically, so code 2 means
    different things in different scenarios. A lookup array is both faster and
    clearer than a chain of np.where calls.
    """
    lookup = np.zeros(int(values.max()) + 1, dtype="uint8")
    for raster_value, class_name in classes.itertuples(index=False):
        if raster_value < lookup.size:
            lookup[raster_value] = name_to_code[class_name.casefold()]
    return lookup[values]


def main() -> None:
    gdalinfo, gdal_translate = find_gdal_tools()
    print(f"using GDAL at {Path(gdalinfo).parent}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # The shared code scheme: row order of the colour spreadsheet, 1-based so that
    # 0 can mean "no data". Every scenario is remapped onto this.
    palette = pd.read_excel(COLOUR_TABLE)
    palette["class_name"] = palette["UNLCCS ClassName"].astype(str).str.strip()
    palette["code"] = np.arange(1, len(palette) + 1)
    # Match class names case-insensitively: the geodatabase and the spreadsheet
    # disagree on capitalisation for at least one class ("Sparse vegetation ..."
    # vs "sparse vegetation ..."), and a case-sensitive join would drop it.
    name_to_code = {name.casefold(): code
                    for name, code in zip(palette["class_name"], palette["code"])}

    listing = subprocess.run([gdalinfo, str(GEODATABASE)],
                             capture_output=True, text=True, check=True).stdout
    raster_names = [line.split(":")[-1].strip().strip('"')
                    for line in listing.splitlines() if "_NAME=" in line]
    print(f"found {len(raster_names)} rasters: {', '.join(raster_names)}")

    for raster_name in raster_names:
        scenario = RASTER_TO_SCENARIO.get(raster_name, raster_name)
        subdataset = f'OpenFileGDB:"{GEODATABASE}":{raster_name}'
        classes = read_class_table(gdalinfo, subdataset)

        unknown = {n for n in classes["class_name"] if n.casefold() not in name_to_code}
        if unknown:
            sys.exit(f"{raster_name}: classes missing from {COLOUR_TABLE.name}: "
                     f"{sorted(unknown)}")

        # Two windows off the same source raster and the same class table: the
        # Madagascar crop the analysis figures use, and the whole-region crop
        # figure 09b uses. Same remapping for both, so a colour means the same
        # thing on either.
        for suffix, extent, resolution in (
                ("", EXTENT, TARGET_RESOLUTION),
                ("_regional", REGIONAL_EXTENT, REGIONAL_RESOLUTION)):
            values, profile = crop_raster(gdal_translate, subdataset, extent,
                                          resolution)
            remapped = remap_to_shared_codes(values, classes, name_to_code)

            profile.update(dtype="uint8", count=1, nodata=0, compress="deflate")
            destination = OUTPUT_DIR / f"land_cover_{scenario}{suffix}.tif"
            with rasterio.open(destination, "w", **profile) as dst:
                dst.write(remapped, 1)

            present = sorted(set(np.unique(remapped).tolist()) - {0})
            print(f"  {scenario:20s} -> {destination.name}  "
                  f"{remapped.shape[1]}x{remapped.shape[0]}, {len(present)} classes")

    class_csv = OUTPUT_DIR / "land_cover_classes.csv"
    palette[["code", "class_name", "hexcol"]].rename(
        columns={"hexcol": "colour"}).to_csv(class_csv, index=False)
    print(f"wrote {class_csv.name} ({len(palette)} classes)")


if __name__ == "__main__":
    main()
