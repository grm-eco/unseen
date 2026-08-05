"""
fetch_elevation.py — ONE-TIME preprocessing, not part of the analysis.

Downloads a digital elevation model covering the Morondava catchment and writes
one GeoTIFF the analysis can read.

WHY THIS SCRIPT EXISTS
----------------------
Elevation is not in the model output. JULES writes no orography field — all 55
delivered variables were checked — so the topographic angle the analysis needs
(runoff change against sub-basin mean elevation, plus a thematic map) has to come
from outside. Fetching it once, here, keeps a network call out of the notebook,
which must run headless on a cluster.

Unlike `export_land_cover.py` this needs NO external GDAL. Copernicus DEM GLO-90
is published as cloud-optimised GeoTIFF on AWS open data with no authentication,
and the `rasterio` already pinned in this project reads it over `/vsicurl/` with
windowed reads. So the download is only the pixels inside the bounding box, not
whole tiles.

WHY GLO-90 AND NOT GLO-30
-------------------------
90 m (3 arc-second) is about 40 MB over this box; 30 m would be nine times that
for a map covering two degrees of longitude, where the extra detail is invisible.
The sub-basin means are area averages over hundreds to thousands of square
kilometres, so they are identical at either resolution.

WHAT IT WRITES
--------------
One float32 GeoTIFF in EPSG:4326, NaN over the ocean, cropped to
`elevation.bbox` in config.yaml. `src.io.open_elevation` reads it;
`src.io.elevation_available` is the guard both notebooks use, so the analysis
still runs on a machine that has never had network.

USAGE
-----
    uv run python scripts/fetch_elevation.py

Re-run it only if `elevation.bbox` in config.yaml changes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
import yaml
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG = REPO_ROOT / "config.yaml"

# Copernicus DEM GLO-90 on AWS open data. Tiles are 1 x 1 degree, named for the
# SOUTH-WEST corner of the tile, e.g. S21_00_E044_00 spans 21S-20S, 44E-45E.
TILE_URL = (
    "/vsicurl/https://copernicus-dem-90m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
    "Copernicus_DSM_COG_30_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif"
)


def tile_url(lat_south: int, lon_west: int) -> str:
    """URL of the GLO-90 tile whose south-west corner is at (lat_south, lon_west)."""
    return TILE_URL.format(
        ns="S" if lat_south < 0 else "N", lat=abs(lat_south),
        ew="W" if lon_west < 0 else "E", lon=abs(lon_west),
    )


def main() -> int:
    with CONFIG.open() as handle:
        cfg = yaml.safe_load(handle)

    elevation_cfg = cfg["elevation"]
    lon_min, lon_max, lat_min, lat_max = elevation_cfg["bbox"]
    output_path = REPO_ROOT / cfg["paths"]["data_root"] / elevation_cfg["file"]

    print(f"bounding box: {lon_min}-{lon_max} E, {lat_min}-{lat_max} N")
    print(f"source:       {elevation_cfg['source']}")

    # Build the output grid FIRST, from the bounding box and the tiles' native
    # 3 arc-second spacing, then read each tile into its slice of that grid. Doing
    # it this way means no resampling and no mosaic seams: every source pixel lands
    # on exactly one output pixel, because all tiles share one global grid.
    pixel = 1.0 / 1200
    width = int(round((lon_max - lon_min) / pixel))
    height = int(round((lat_max - lat_min) / pixel))
    mosaic = np.full((height, width), np.nan, dtype="float32")
    transform = from_origin(lon_min, lat_max, pixel, pixel)

    tiles = [(lat, lon)
             for lat in range(int(np.floor(lat_min)), int(np.ceil(lat_max)))
             for lon in range(int(np.floor(lon_min)), int(np.ceil(lon_max)))]
    print(f"reading {len(tiles)} tile(s) over the network")

    n_read = 0
    for lat_south, lon_west in tiles:
        url = tile_url(lat_south, lon_west)
        try:
            with rasterio.open(url) as src:
                # Clamp the request to the tile's own bounds, so a tile only
                # partly inside the box does not ask for pixels it does not hold.
                left = max(lon_min, src.bounds.left)
                right = min(lon_max, src.bounds.right)
                bottom = max(lat_min, src.bounds.bottom)
                top = min(lat_max, src.bounds.top)
                if left >= right or bottom >= top:
                    continue
                window = from_bounds(left, bottom, right, top, src.transform)
                patch = src.read(1, window=window).astype("float32")
                if src.nodata is not None:
                    patch = np.where(patch == src.nodata, np.nan, patch)
        except rasterio.RasterioIOError as exc:
            # A missing tile is normal: GLO-90 publishes land tiles only, so an
            # all-ocean square of the box simply has no file. Say so and continue.
            print(f"  {lat_south:>4d}, {lon_west:>4d}: no tile ({type(exc).__name__})")
            continue

        # Where this patch belongs in the output grid. Rounding is safe because
        # both grids are the same global 1/1200 degree lattice.
        row0 = int(round((lat_max - top) / pixel))
        col0 = int(round((left - lon_min) / pixel))
        mosaic[row0:row0 + patch.shape[0], col0:col0 + patch.shape[1]] = patch
        n_read += 1
        print(f"  {lat_south:>4d}, {lon_west:>4d}: {patch.shape[0]} x {patch.shape[1]} px")

    if n_read == 0:
        print("no tiles could be read — check the network and the bbox", file=sys.stderr)
        return 1

    # GLO-90 writes 0.0 over the sea rather than a nodata value, which would drag a
    # coastal sub-basin's mean elevation towards zero and put a flat blue shelf on
    # the map. Anything at or below sea level here is ocean: the catchment's lowest
    # land is several metres up, and Madagascar has no below-sea-level land.
    mosaic = np.where(mosaic <= 0.0, np.nan, mosaic)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        output_path, "w", driver="GTiff", height=height, width=width, count=1,
        dtype="float32", crs="EPSG:4326", transform=transform, nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(mosaic, 1)

    land = np.isfinite(mosaic)
    print(f"\nwrote {output_path}")
    print(f"  {width} x {height} px at {pixel * 3600:.0f} arc-second")
    print(f"  {100 * land.mean():.1f}% land, elevation "
          f"{np.nanmin(mosaic):.0f} to {np.nanmax(mosaic):.0f} m")
    print(f"  {output_path.stat().st_size / 1e6:.1f} MB on disk")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
