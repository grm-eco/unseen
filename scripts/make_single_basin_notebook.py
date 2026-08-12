"""
make_single_basin_notebook.py — derive a one-sub-basin copy of notebook 02.

WHY THIS EXISTS
---------------
`notebooks/03_Seven_Events_SB6.ipynb` is notebook 02 with exactly one setting
changed: the per-basin analysis is restricted to a single sub-basin, and the
artefacts go to their own output directory so notebook 02's are untouched. Every
section is repeated, so the SB6 run is a self-contained read.

Keeping it as a hand-edited copy would mean 1,700 lines that drift from notebook
02 the first time anyone edits one and not the other. So the copy is GENERATED:
edit `notebooks/02_Seven_Events.py`, re-run this, and the two cannot disagree
about anything except the sub-basin selection.

The generated notebook is a normal notebook. It is committed, it runs on its own,
and a reader never needs this script. Only an EDITOR does.

USAGE
-----
    uv run python scripts/make_single_basin_notebook.py            # SB6, the default
    uv run python scripts/make_single_basin_notebook.py --basin SB4

Writes `notebooks/03_Seven_Events_<BASIN>.py` and pairs it to an `.ipynb` with
jupytext. Execute it the same way as notebook 02:

    uv run python notebooks/03_Seven_Events_SB6.py
    uv run python -m nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.kernel_name=unseen-nbs \
        notebooks/03_Seven_Events_SB6.ipynb
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE = REPO_ROOT / "notebooks" / "02_Seven_Events.py"

# The title block of notebook 02, replaced wholesale so the derived notebook says
# what it is in its first cell rather than reading as a duplicate.
SOURCE_TITLE = "# # Seven events: land cover and flood response in the Morondava catchment"

# Where the selection is applied. Anchored on the line that reads the config, so a
# mis-anchored patch fails loudly here rather than producing a silent whole-catchment
# copy of notebook 02.
CONFIG_ANCHOR = "cfg = load_config()\n"

# Where the output directories are set, likewise anchored on notebook 02's own lines.
FIGDIR_ANCHOR = (
    'figdir = cfg["paths"]["outputs_figures_abs"] / cfg["paths"]["seven_events_subdir"]\n'
    'tabdir = cfg["paths"]["outputs_tables_abs"] / cfg["paths"]["seven_events_subdir"]\n'
)


def selection_patch(basin: str) -> str:
    """The cell text that restricts the per-basin analysis to one sub-basin."""
    return (
        f'cfg = load_config()\n'
        f'# THE ONE DIFFERENCE from notebook 02. Overridden here rather than in\n'
        f'# config.yaml so both notebooks can be run from one checkout without\n'
        f'# editing anything between them. Everything downstream reads this, so the\n'
        f'# 9-panel grids become single panels and the per-basin tables carry one\n'
        f'# basin. Catchment-scale numbers are unaffected by construction: the union\n'
        f'# is aggregated from the dissolved catchment polygon, not from these rows.\n'
        f'cfg["boundaries"]["subcatchment_selection"] = ["{basin}"]\n'
    )


def output_patch(basin: str) -> str:
    """The cell text that sends artefacts to their own directory."""
    slug = basin.lower()
    return (
        f'# Own output directory, derived from the selection rather than written out,\n'
        f'# so notebook 02\'s artefacts are never overwritten and a second basin needs\n'
        f'# no further edit.\n'
        f'single_basin_subdir = (cfg["paths"]["seven_events_subdir"] + "_"\n'
        f'                       + "_".join(cfg["boundaries"]["subcatchment_selection"]).lower())\n'
        f'figdir = cfg["paths"]["outputs_figures_abs"] / single_basin_subdir\n'
        f'tabdir = cfg["paths"]["outputs_tables_abs"] / single_basin_subdir\n'
    )


def title_block(basin: str) -> str:
    """The replacement title line for the derived notebook."""
    return (f"# # Seven events in {basin}: land cover and flood response in one "
            f"Morondava sub-basin")


def derive(basin: str) -> Path:
    """Write the derived notebook for `basin` and pair it with jupytext."""
    text = SOURCE.read_text()

    # Three patches, each asserted before it is applied. A silently unpatched copy
    # would be notebook 02 writing over notebook 02's own outputs.
    for anchor in (SOURCE_TITLE, CONFIG_ANCHOR, FIGDIR_ANCHOR):
        if anchor not in text:
            raise SystemExit(
                f"cannot find this in {SOURCE.name}, so notebook 02 has been "
                f"restructured and this script needs updating:\n{anchor!r}"
            )

    text = text.replace(SOURCE_TITLE, title_block(basin), 1)
    text = text.replace(CONFIG_ANCHOR, selection_patch(basin), 1)
    text = text.replace(FIGDIR_ANCHOR, output_patch(basin), 1)

    # A banner under the title, so a reader of the derived notebook knows both that
    # it is restricted and that it is generated.
    banner = (
        f"#\n"
        f"# Notebook 02, restricted to sub-basin {basin}. Every section is repeated;\n"
        f"# only the per-basin view changes, so the sub-basin grids are single panels\n"
        f"# and the per-basin tables carry one row per event. Catchment-scale results\n"
        f"# are identical to notebook 02's, by construction.\n"
        f"#\n"
        f"# GENERATED by `scripts/make_single_basin_notebook.py` from\n"
        f"# `notebooks/02_Seven_Events.py`. Edit notebook 02 and re-run that script;\n"
        f"# an edit made here is lost the next time it runs.\n"
    )
    text = text.replace(title_block(basin), title_block(basin) + "\n" + banner, 1)

    target = REPO_ROOT / "notebooks" / f"03_Seven_Events_{basin}.py"
    target.write_text(text)

    # Pair it, so the .ipynb exists and stays in step exactly as notebook 02's does.
    subprocess.run([sys.executable, "-m", "jupytext", "--set-formats",
                    "ipynb,py:percent", str(target)], check=True)
    subprocess.run([sys.executable, "-m", "jupytext", "--sync", str(target)],
                   check=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basin", default="SB6",
                        help="sub-basin short name, as io.load_subcatchments builds "
                             "it from PFAF_ID (SB1..SB9). Default SB6.")
    args = parser.parse_args()
    target = derive(args.basin)
    print(f"wrote {target} and its paired .ipynb")


if __name__ == "__main__":
    main()
