"""
plotting.py — every figure, one function per figure type.

Each function takes prepared data, returns a matplotlib ``Figure``, and (when
given a ``save_path``) writes it to outputs/figures. Keep this module linear and
readable: a scientist should be able to change a colour or an axis label without
reading the whole file. matplotlib is the deliverable; hvplot (in the notebook)
is a bonus.

Spatial maps use cartopy for a proper lon/lat aspect and gridlines. Every map
carries the same four reference layers, drawn by ``_add_boundaries``: the
coastline, the ADM2 district, the nine sub-basins, and the catchment on top in a
heavier line. The catchment is the analysis unit, so it is the line that should
read first.

The coastline is cartopy's Natural Earth coastline. Unlike the other three it is
not a file in this repo: cartopy downloads it once (~1 MB at 10 m) and caches it
in ``~/.local/share/cartopy``. That is a deliberate relaxation of this module's
earlier offline-only rule, so it is wrapped in a try/except — a first run with no
network prints one note and draws the map without a coastline rather than failing.
Everything else here still works entirely offline.
"""
from __future__ import annotations

import re
import textwrap
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D


# Resolution every figure is saved at. A module default so the module still works
# from a scratch script, overridden once per session from config.yaml by
# `set_figure_dpi`. Notebook 02 saves 78 figures and embeds each of them in the
# executed .ipynb, so this number sets the notebook's size as much as the images'.
_FIGURE_DPI = 150


def set_figure_dpi(dpi):
    """Set the resolution every later ``save_path`` is written at.

    Call it once, near the top of a notebook, with
    ``cfg["plotting"]["figure_dpi"]``. Passing None leaves the current value, so a
    config without the key changes nothing.
    """
    global _FIGURE_DPI
    if dpi is not None:
        _FIGURE_DPI = int(dpi)


def _save(fig, save_path):
    """Write the figure to save_path (creating parent dirs) and return it.

    We deliberately avoid ``bbox_inches="tight"``: it mis-crops cartopy GeoAxes
    that carry gridline labels and a colorbar (collapsing the map to the
    colorbar). Layout is handled per-figure instead (constrained / tight_layout).
    """
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=_FIGURE_DPI)
    return fig


def _map_axes(fig, *subplot_spec, tick_step=None, left_labels=True,
              bottom_labels=True):
    """A bare PlateCarree axis with labelled gridlines.

    Reference layers are NOT added here: call ``_add_boundaries`` after the data is
    drawn, so the boundaries end up on top of the pcolormesh rather than under it.

    ``subplot_spec`` is forwarded to ``fig.add_subplot`` — either a 3-digit int
    (e.g. ``111``) or separate ``(nrow, ncol, index)`` arguments.

    ``tick_step`` (degrees) forces a coarser gridline spacing. Cartopy's automatic
    locator is chosen for a full-width figure; in a narrow small-multiple panel it
    produces labels that run into each other.

    ``left_labels`` / ``bottom_labels`` turn off the latitude / longitude labels for
    a panel that is not on the figure's left or bottom edge. In a row of panels
    sharing one view, repeating the latitudes between every pair is clutter, and the
    repeat is what pushes the leftmost panel's labels off the figure edge.
    """
    ax = fig.add_subplot(*subplot_spec, projection=ccrs.PlateCarree())
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.5)
    gl.top_labels = gl.right_labels = False
    gl.left_labels = left_labels
    gl.bottom_labels = bottom_labels
    if tick_step is not None:
        gl.xlocator = mticker.MultipleLocator(tick_step)
        gl.ylocator = mticker.MultipleLocator(tick_step)
    return ax


# Draw order for the polygon layers, back to front. The catchment goes LAST so its
# heavier line sits on top of the sub-basin outlines it is the union of; drawn
# first it would be half-hidden by them. Any layer named here but absent from the
# `boundaries` dict is simply skipped, so a caller may pass a subset.
_BOUNDARY_DRAW_ORDER = ("municipal", "subcatchments", "catchment")

# Fallback styling, used when no `map_layers` block is passed. config.yaml is the
# real source of truth; this exists so the plotting functions stay usable on their
# own (in tests, or from a scratch script) without a config.
_DEFAULT_MAP_LAYERS = {
    "coastline":     {"resolution": "10m", "colour": "#595959",
                      "linewidth": 0.7, "linestyle": "-"},
    "municipal":     {"colour": "#7B3294", "linewidth": 0.9, "linestyle": "--"},
    "subcatchments": {"colour": "#1F4E79", "linewidth": 0.6, "linestyle": "-"},
    "catchment":     {"colour": "#1F4E79", "linewidth": 2.0, "linestyle": "-"},
}

# Human labels for the map legend. Kept beside the draw order rather than in the
# config, because they describe what the LINE means, not what the file is.
_BOUNDARY_LABELS = {
    "coastline": "Coastline",
    "municipal": "Morondava district",
    "subcatchments": "Sub-basins",
    "catchment": "Catchment, the analysis unit",
}

# Printed at most once per session. A missing coastline is worth saying out loud,
# but not once per figure — the PFT section alone draws 26 maps.
_coastline_note_printed = False


def _add_coastline(ax, style):
    """Draw the Natural Earth coastline, or carry on without it if unavailable.

    cartopy DOWNLOADS this on first use and caches it under
    ``~/.local/share/cartopy``. On a machine with no network and a cold cache the
    call raises, and a missing coastline must not take down a whole analysis run,
    so we swallow the error and note it once. Returns True if it was drawn.
    """
    global _coastline_note_printed
    try:
        ax.coastlines(resolution=style.get("resolution", "10m"),
                      color=style.get("colour", "#595959"),
                      linewidth=style.get("linewidth", 0.7),
                      linestyle=style.get("linestyle", "-"))
        return True
    except Exception as exc:  # network down, cold cache, corrupt download
        if not _coastline_note_printed:
            print(f"coastline not drawn ({type(exc).__name__}: {exc}). "
                  "cartopy fetches Natural Earth on first use; every other map "
                  "layer is local and unaffected.")
            _coastline_note_printed = True
        return False


def _add_boundaries(ax, boundaries, map_layers=None, coastline=True):
    """Draw the geographic reference layers on a map axis, back to front.

    Parameters
    ----------
    ax : cartopy GeoAxes
        The axis to draw on.
    boundaries : dict
        Layer name -> GeoDataFrame, from ``io.load_map_boundaries``. Recognised
        names are ``municipal``, ``subcatchments`` and ``catchment``; anything else
        is ignored, and any of them may be absent.
    map_layers : dict, optional
        The ``map_layers`` block of config.yaml: layer name -> {colour, linewidth,
        linestyle}. Defaults to ``_DEFAULT_MAP_LAYERS``. Per-layer keys fall back
        individually, so a config may override only the colour of one layer.
    coastline : bool
        Draw the Natural Earth coastline too. Set False for a map where it would
        only add clutter.

    Returns
    -------
    list of matplotlib.lines.Line2D
        Proxy artists in draw order, for a caller that has room for a legend.
        ``add_geometries`` returns a collection that legends badly, so we build
        plain line proxies instead — the legend only has to convey colour, weight
        and dash pattern.
    """
    styles = dict(_DEFAULT_MAP_LAYERS)
    for name, override in (map_layers or {}).items():
        styles[name] = {**styles.get(name, {}), **override}

    handles = []

    # Coastline first: it is context, so everything else draws over it.
    if coastline and _add_coastline(ax, styles["coastline"]):
        handles.append(_legend_line("coastline", styles["coastline"]))

    for name in _BOUNDARY_DRAW_ORDER:
        gdf = boundaries.get(name)
        if gdf is None:
            continue
        style = styles[name]
        ax.add_geometries(
            gdf.geometry, crs=ccrs.PlateCarree(), facecolor="none",
            edgecolor=style["colour"], linewidth=style["linewidth"],
            linestyle=style["linestyle"],
        )
        handles.append(_legend_line(name, style))

    return handles


def _legend_line(name, style):
    """A proxy artist matching one boundary layer's line, labelled for a legend."""
    return Line2D([], [], color=style["colour"], linewidth=style["linewidth"],
                  linestyle=style["linestyle"], label=_BOUNDARY_LABELS[name])


def _add_boundary_legend(ax, handles):
    """Put the boundary legend inside a single-panel map, bottom left.

    Only for single-panel figures. On the small-multiple maps the panels already
    carry a colourbar or a land-cover legend, and repeating this on all 26 PFT
    figures would be noise; the notebook states the convention once instead.
    """
    if handles:
        ax.legend(handles=handles, loc="lower left", fontsize=7,
                  framealpha=0.85, borderpad=0.4)


def _layout_map_grid(fig, mesh, colorbar_label, nrow=1):
    """Place a grid of GeoAxes on explicit margins and add a colorbar to the right.

    Constrained layout is deliberately NOT used for these small-multiple map
    figures. Cartopy creates its gridline label artists during its own draw, after
    the layout engine has measured the figure, so the engine reserves no room for
    them and the leftmost latitude labels are clipped straight off the figure edge.
    Forcing an early draw does not help; the engine does not revisit the decision.

    ``bbox_inches="tight"`` is not the answer either: on GeoAxes carrying both
    gridline labels and a colorbar it mis-crops badly, dropping whole panels (see
    the note in ``_save``). Fixed fractional margins are predictable, so we set
    them here and give the colorbar its own axes rather than stealing space from
    the panels.
    """
    fig.subplots_adjust(left=0.075, right=0.85, top=0.88, bottom=0.12,
                        wspace=0.30, hspace=0.25 if nrow > 1 else 0.20)
    cax = fig.add_axes([0.875, 0.20, 0.015, 0.58])
    fig.colorbar(mesh, cax=cax, label=colorbar_label)


def _panel_label(ax, label, fontsize=9):
    """Draw a small-multiple panel label above a map axis.

    Use this instead of ``ax.set_title`` on any cartopy GeoAxes inside a
    ``layout="constrained"`` figure: there the title artist is given a NaN
    bounding box and never renders, so the panel ends up silently unlabelled.
    Positioning in axes coordinates sidesteps the layout engine entirely.

    The label sits INSIDE the axes rather than above them. Above, it would collide
    with the figure suptitle, which the layout engine cannot see it to avoid. The
    semi-transparent white box keeps it readable over the map beneath.
    """
    ax.text(0.5, 0.985, label, transform=ax.transAxes,
            ha="center", va="top", fontsize=fontsize,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="none", alpha=0.75))


def _set_extent_from(ax, field, margin=0.15):
    """Frame the map on a field's lon/lat bounds.

    cartopy GeoAxes do not auto-scale to a pcolormesh the way plain axes do, so
    for a small region we must set the extent explicitly or the map collapses.
    """
    lon = field["longitude"].values
    lat = field["latitude"].values
    ax.set_extent(
        [float(np.nanmin(lon)) - margin, float(np.nanmax(lon)) + margin,
         float(np.nanmin(lat)) - margin, float(np.nanmax(lat)) + margin],
        crs=ccrs.PlateCarree(),
    )


# ---------------------------------------------------------------------------
# 1. Boundary-over-grid sanity map
# ---------------------------------------------------------------------------
def plot_boundary_over_grid(field2d, boundaries, save_path=None,
                            title="Morondava catchment over the model grid",
                            cmap="viridis", map_layers=None):
    """Show a 2-D field with every boundary layer overlaid — a clip sanity check.

    ``field2d`` is a 2-D DataArray with 2-D ``latitude``/``longitude`` coords
    (e.g. rainfall on t0, clipped or a local subset). Cells are drawn with
    ``shading="nearest"`` so each grid box is visible, and cell edges are outlined
    so you can count which boxes fall inside the catchment.

    ``boundaries`` is the dict from ``io.load_map_boundaries``. This figure carries
    the boundary legend, so it is where a reader learns what each line means.
    """
    fig = plt.figure(figsize=(7.5, 6))
    ax = _map_axes(fig, 111)
    mesh = ax.pcolormesh(
        field2d["longitude"], field2d["latitude"], field2d,
        transform=ccrs.PlateCarree(), shading="nearest", cmap=cmap,
        edgecolors="white", linewidth=0.3,
    )
    _add_boundary_legend(ax, _add_boundaries(ax, boundaries, map_layers))
    _set_extent_from(ax, field2d)
    _layout_map_grid(fig, mesh,
                     f"{field2d.attrs.get('long_name', field2d.name)} "
                     f"[{field2d.attrs.get('units', '')}]")
    # fig.suptitle, not ax.set_title: the axes-level title never renders on a
    # cartopy GeoAxes (NaN bounding box). The figure-level one is unaffected.
    fig.suptitle(title)
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# 2. Event-relative time series
# ---------------------------------------------------------------------------
def plot_event_timeseries(panels, save_path=None,
                          title="Event-relative hydrological response",
                          colors=None):
    """Stacked panels of catchment series vs days-from-t0, one line per scenario.

    ``panels`` is an ordered list of ``(variable_label, series_by_scenario)``,
    where ``series_by_scenario`` maps a scenario label to a 1-D DataArray carrying
    a ``days_from_t0`` coordinate. A dashed vertical line marks t0 (day 0). Every
    panel shares the same x-axis so rainfall, runoff, soil moisture and ET line up.

    ``colors`` is a palette or, better, the fixed mapping from
    :func:`series_colours`, so a land cover has the same colour here as on every
    other figure in the notebook.
    """
    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(9, 2.4 * n), sharex=True)
    axes = np.atleast_1d(axes)
    # One colour per scenario, taken from the first panel's series order so every
    # panel colours the same scenario the same way.
    colour_of = _series_colours(list(panels[0][1]), colors) if panels else {}
    for ax, (var_label, series_by_scenario) in zip(axes, panels):
        for scenario_label, series in series_by_scenario.items():
            ax.plot(series["days_from_t0"], series.values, label=scenario_label,
                    linewidth=1.4, color=colour_of.get(scenario_label))
        ax.axvline(0, color="k", linestyle="--", linewidth=0.8, alpha=0.6)
        units = next(iter(series_by_scenario.values())).attrs.get("units", "")
        ax.set_ylabel(f"{var_label}\n[{units}]")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Days from t0 (rainfall peak)")
    axes[0].legend(fontsize=8, ncol=2, loc="upper right")
    fig.suptitle(title)
    fig.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# 3. Spatial change map (scenario minus baseline)
# ---------------------------------------------------------------------------
def plot_spatial_change_map(change_field, boundaries, save_path=None, title=None,
                            cmap="RdBu_r", units="", map_layers=None):
    """Map a (scenario - baseline) field with a diverging colour scale.

    The colour scale is symmetric about zero so increases and decreases are
    comparable. ``change_field`` is a 2-D DataArray (dims y, x) with 2-D lat/lon,
    usually the full delivered domain rather than the clip — the response does not
    stop at the catchment boundary, and seeing that is the point of the figure.
    Carries the boundary legend, since it is read standalone.
    """
    fig = plt.figure(figsize=(7.5, 6))
    ax = _map_axes(fig, 111)
    vmax = float(np.nanmax(np.abs(change_field))) or 1.0
    mesh = ax.pcolormesh(
        change_field["longitude"], change_field["latitude"], change_field,
        transform=ccrs.PlateCarree(), shading="nearest", cmap=cmap,
        vmin=-vmax, vmax=vmax,
    )
    _add_boundary_legend(ax, _add_boundaries(ax, boundaries, map_layers))
    _set_extent_from(ax, change_field)
    _layout_map_grid(fig, mesh, f"change [{units}]")
    # See plot_boundary_over_grid: an axes-level title never renders on GeoAxes.
    fig.suptitle(title or "Change vs degraded baseline")
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# 4. Metric bars across scenarios
# ---------------------------------------------------------------------------
def plot_metric_bars(table, save_path=None, title="Metric across scenarios",
                     ylabel="value", baseline_id=None):
    """Grouped bar chart of one or more metrics across scenarios.

    ``table`` is a pandas DataFrame indexed by scenario label, with one column per
    metric. If ``baseline_id`` is given, that scenario's bars are outlined so the
    reference is obvious.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    scenarios = list(table.index)
    metrics = list(table.columns)
    x = np.arange(len(scenarios))
    width = 0.8 / max(len(metrics), 1)
    for i, metric in enumerate(metrics):
        bars = ax.bar(x + i * width, table[metric].values, width, label=metric)
        if baseline_id is not None and baseline_id in scenarios:
            bars[scenarios.index(baseline_id)].set_edgecolor("black")
            bars[scenarios.index(baseline_id)].set_linewidth(1.5)
    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(scenarios, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    if len(metrics) > 1:
        ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# 5. Historical distribution with storyline points
# ---------------------------------------------------------------------------
def plot_historical_boxplot(distributions, storyline_values, save_path=None,
                            title="Storyline vs historical range", ylabel="value",
                            caveat=None):
    """Boxes of historical metric distributions with storyline values as points.

    Parameters
    ----------
    distributions : dict or array-like
        Either a mapping of scenario label -> array of yearly values (one box per
        scenario), or a single array (one box, labelled "historical"). The mapping
        form is what the full experiment needs, once the historical ``restored``
        and ``restored_multi_use`` runs are delivered; passing a bare array still
        works so the single-run case stays simple.
    storyline_values : dict
        Scenario label -> its single storyline value, drawn as points so you can
        see where the extreme event sits against the climatological spread.
    caveat : str, optional
        Stamped on the figure in red. Use it whenever the distribution should not
        be read at face value — e.g. when the underlying hydrology is known bad.
    """
    if not isinstance(distributions, dict):
        distributions = {"historical": distributions}

    fig, ax = plt.subplots(figsize=(max(6, 2 + 1.6 * len(distributions)), 5))
    labels = list(distributions)
    positions = np.arange(len(labels))

    for position, label in zip(positions, labels):
        values = np.asarray(distributions[label], dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            ax.boxplot(values, positions=[position], widths=0.5)

    # Storyline points sit on the box for their own scenario when there is one,
    # otherwise on the single shared box — so the comparison is always like-for-like.
    # Several scenarios sharing one box would land on identical coordinates and
    # hide each other, so we fan them out slightly around the box centre. The
    # offset is cosmetic: the x axis is categorical, not a measured quantity.
    shared = [label for label in storyline_values if label not in labels]
    offsets = (np.linspace(-0.2, 0.2, len(shared)) if len(shared) > 1
               else np.zeros(len(shared)))
    offset_for = dict(zip(shared, offsets))

    for label, value in storyline_values.items():
        if label in labels:
            position = labels.index(label)
        else:
            position = 0 + offset_for[label]
        ax.scatter(position, value, s=60, zorder=3, label=label)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, axis="y", alpha=0.3)
    if caveat:
        ax.text(0.5, 0.02, caveat, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=8, color="crimson",
                bbox=dict(boxstyle="round", fc="mistyrose", ec="crimson"))
    fig.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# 5b. Historical time series with the storyline event marked
# ---------------------------------------------------------------------------
def plot_historical_context(series, storyline_value=None, save_path=None,
                            title="Historical record", ylabel="value",
                            storyline_label="storyline event", caveat=None):
    """The full historical series through time, with the storyline value marked.

    Complements the boxplot: the box shows the spread, this shows the record as it
    actually unfolded — trends, gaps, and whether the storyline value is beyond
    anything observed. ``series`` is a 1-D DataArray with a ``time`` coordinate.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(series["time"], series.values, linewidth=0.9, color="steelblue")

    if storyline_value is not None:
        ax.axhline(storyline_value, color="crimson", linestyle="--", linewidth=1.4,
                   label=f"{storyline_label} ({storyline_value:.1f})")
        # Frame the axis on BOTH the series and the storyline line, then add
        # headroom so the legend has somewhere to sit that is not on top of the
        # line. Scaling the storyline value by a factor would break for negative
        # quantities — ET over Morondava is negative — so we work from the span.
        finite = series.values[np.isfinite(series.values)]
        low = min(float(finite.min()), storyline_value) if finite.size else storyline_value
        high = max(float(finite.max()), storyline_value) if finite.size else storyline_value
        span = (high - low) or abs(high) or 1.0
        ax.set_ylim(low - 0.05 * span, high + 0.25 * span)
        ax.legend(fontsize=8, loc="best")

    ax.set_ylabel(ylabel)
    ax.set_xlabel("year")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if caveat:
        ax.text(0.5, 0.02, caveat, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=8, color="crimson",
                bbox=dict(boxstyle="round", fc="mistyrose", ec="crimson"))
    fig.tight_layout()
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# 5c. Categorical maps (for diagnostics: which cells are in which state)
# ---------------------------------------------------------------------------
# A deliberately plain, colour-blind-safe set (Okabe-Ito): distinguishable under
# all common forms of colour vision deficiency and in greyscale. Eight, because
# seven storylines need seven; the first five are the original list, unchanged, so
# the three land covers keep the colours earlier figures gave them.
#
# This is the standalone FALLBACK, the same arrangement as `_DEFAULT_MAP_LAYERS`.
# config.yaml `plotting.category_colours` is the source of truth, passed in by the
# notebook as `colors=`.
_CATEGORY_COLORS = ["#E69F00", "#56B4E9", "#999999", "#009E73", "#CC79A7",
                    "#0072B2", "#D55E00", "#000000"]

# Marker cycle, paired with the colours. Shape survives overlapping points where
# hue alone does not. Fallback for `plotting.series_markers` in config.yaml.
_SERIES_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

# The same idea for lines. The two restoration covers often lie within a line width
# of each other, so the one drawn first disappears under the second unless the
# dashes differ.
_SERIES_LINESTYLES = ["-", "--", ":", "-."]


def plot_categorical_maps(fields_by_title, category_labels, boundaries,
                          save_path=None, title=None, colors=None,
                          map_layers=None):
    """Small-multiples of INTEGER-CODED fields sharing one discrete legend.

    Unlike the continuous maps above, this is for fields whose values are class
    codes, not measurements — e.g. "is this cell's soil ancillary unset, zero, or
    usable?". A continuous colourbar would imply an ordering and a distance
    between classes that do not exist, so we use flat colours and a patch legend.

    Parameters
    ----------
    fields_by_title : dict
        Panel title -> 2-D DataArray of integer codes 0..n-1, with 2-D
        ``latitude``/``longitude`` coordinates. One panel per entry.
    category_labels : list of str
        Label for each code, in code order. ``category_labels[2]`` names code 2.
    boundaries : dict
        Layer name -> GeoDataFrame (``io.load_map_boundaries``), outlined on every
        panel for geographic reference.
    colors : list of str, optional
        One colour per category; defaults to a colour-blind-safe palette.

    Returns
    -------
    matplotlib.figure.Figure
    """
    labels = list(fields_by_title)
    n_categories = len(category_labels)
    colors = (colors or _CATEGORY_COLORS)[:n_categories]

    # BoundaryNorm maps each integer code onto exactly one colour. The boundaries
    # sit on the half-integers (-0.5, 0.5, 1.5, ...) so code k lands squarely in
    # the k-th colour band rather than on a boundary between two.
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, n_categories + 0.5), n_categories)

    fig_width, fig_height = 6.5 * len(labels), 6.0
    fig = plt.figure(figsize=(fig_width, fig_height), layout="constrained")
    for i, panel_title in enumerate(labels):
        ax = _map_axes(fig, 1, len(labels), i + 1)
        field = fields_by_title[panel_title]
        ax.pcolormesh(field["longitude"], field["latitude"], field,
                      transform=ccrs.PlateCarree(), shading="nearest",
                      cmap=cmap, norm=norm)
        _add_boundaries(ax, boundaries, map_layers)
        _set_extent_from(ax, field)
        ax.set_title(panel_title, fontsize=10)

    # Reserve margins for the legend (bottom), the suptitle (top) and cartopy's
    # gridline labels (left/right). This has to be explicit: cartopy draws its
    # gridline labels OUTSIDE the axes bounding box, so constrained layout does
    # not know they are there and will happily place a legend on top of them.
    #
    # The margins are specified in INCHES and converted, so a one-panel figure
    # gets the same physical room for its latitude labels as a three-panel one.
    # A fixed fraction would be too narrow whenever the figure is narrow.
    left, right, bottom, top = 0.60, 0.20, 0.70, 0.45   # inches
    # NOTE the argument convention is (left, bottom, WIDTH, HEIGHT) — not
    # (left, bottom, right, top). Passing a "top" here silently pushes the whole
    # layout off the top of the figure.
    fig.get_layout_engine().set(rect=(
        left / fig_width,
        bottom / fig_height,
        1 - (left + right) / fig_width,
        1 - (bottom + top) / fig_height,
    ))

    # One shared legend of flat colour patches — the categorical equivalent of a
    # colourbar, for values that have no ordering or units.
    handles = [mpatches.Patch(facecolor=color, edgecolor="black", linewidth=0.4,
                              label=label)
               for color, label in zip(colors, category_labels)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=min(n_categories, 3), frameon=False, fontsize=10)
    if title:
        fig.suptitle(title)
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# 5d. Land cover by scenario, over the modelled domain
# ---------------------------------------------------------------------------
def _short_class_name(name):
    """A land-cover class name with its parenthetical qualifiers removed.

    UNLCCS names carry their cover-fraction thresholds in brackets ("Sparse
    vegetation (tree, shrub, herbaceous cover) (<15%)"), which is three quarters of
    a legend entry and pushes the legend past the edge of the figure.

    Stripped at DISPLAY time, not in ``data/derived/land_cover_classes.csv``: that
    table is written by ``scripts/export_land_cover.py``, which needs an external
    GDAL, so an edit there is lost on the next export and cannot be reproduced by
    anyone without GDAL. The full name stays authoritative in the file.

    Checked against the shipped 27-class table: all 27 stay distinct once stripped.
    The closest pairs are codes 3 and 4 ("Mosaic cropland / natural vegetation"
    against "Mosaic natural vegetation / cropland") and 8 and 9.
    """
    without_brackets = re.sub(r"\s*\([^()]*\)", "", str(name))
    return re.sub(r"\s+", " ", without_brackets).strip().rstrip(",/ ").strip()


def plot_land_cover_by_scenario(
        land_cover_by_scenario, classes, boundaries,
        save_path=None, title=None, ocean_color="#AFC8DC",
        extent=None, map_layers=None, panel_height=5.0, legend_ncol=2):
    """One panel per scenario, each showing THAT scenario's own land cover.

    The orientation figure: it answers "what is the landscape each scenario
    represents, and where is the catchment in it?". Deliberately carries NO model
    output — no runoff, no rainfall, no change field. The modelled response is in
    ``03_change_*.png``; mixing the two put a 0.25 degree field over a ~1 km one and
    invited the eye to read a correspondence at a resolution neither supports.

    Every scenario shares one code -> colour lookup, which is only valid because
    ``scripts/export_land_cover.py`` remaps them all onto one scheme at export time.
    Inside the geodatabase each raster numbers its own classes alphabetically, so
    code 2 means different things in different scenarios. Never colour the raw
    geodatabase codes with a single palette.

    Parameters
    ----------
    land_cover_by_scenario : dict
        Scenario label -> 2-D DataArray of class codes with ``latitude``/
        ``longitude`` coordinates; ``0`` = no data (ocean). See
        ``io.open_land_cover_map``. One panel each, in insertion order.
    classes : pandas.DataFrame
        Columns ``code``, ``class_name``, ``colour`` (hex RGB). See
        ``io.load_land_cover_classes``.
    boundaries : dict
        Layer name -> GeoDataFrame (``io.load_map_boundaries``), outlined on every
        panel.
    extent : sequence of float, optional
        Map view as ``[lon_min, lon_max, lat_min, lat_max]``, shared by every panel
        so the scenarios are directly comparable. Pass the modelled domain
        (``io.model_domain_extent``); without it each panel frames on its own
        raster, which is the whole of Madagascar and far wider than the model runs.
    panel_height : float
        Height of one panel in inches. Raise it for a tall region (the full mapped
        region is 15.5 degrees of latitude against the modelled domain's 4), where
        the default leaves the legend competing with the maps for the page.
    legend_ncol : int
        Legend columns. Two suits the modelled domain; a wider figure can take
        three. The class names are long, so more columns run off both edges.

    Returns
    -------
    matplotlib.figure.Figure
    """
    labels = list(land_cover_by_scenario)
    n_panels = len(labels)

    # Build a colour lookup indexed BY CODE, so slot k is the colour of code k and
    # the colormap can be indexed with the raw raster values. Slot 0 is no-data.
    highest_code = int(classes["code"].max())
    colors = [ocean_color] + ["#dddddd"] * highest_code
    for code, colour in zip(classes["code"], classes["colour"]):
        colors[int(code)] = colour if str(colour).startswith("#") else f"#{colour}"
    cmap = ListedColormap(colors)
    # Boundaries on the half-integers so code k lands squarely in the k-th band.
    norm = BoundaryNorm(np.arange(-0.5, highest_code + 1.5), len(colors))

    # The legend is built before the figure because its HEIGHT decides the figure's.
    # Legend covers the union of classes present across ALL panels, not just the
    # first. A class that restoration removes still gets an entry, so a reader can
    # see it is absent from one panel rather than wondering what the colour was.
    # The class table spans every scenario (27 classes) and a given view uses ~14,
    # so listing all of them would imply classes that are not on the page.
    code_to_name = {int(code): _short_class_name(name)
                    for code, name in zip(classes["code"], classes["class_name"])}
    present = set()
    for field in land_cover_by_scenario.values():
        present.update(int(v) for v in np.unique(field) if v > 0)
    present = sorted(present)
    handles = [mpatches.Patch(facecolor=colors[code], edgecolor="black",
                              linewidth=0.4, label=code_to_name.get(code, f"code {code}"))
               for code in present]

    # Wrap at three panels a row. The pilot has three land covers, the full
    # experiment will have five, and five 4:3 maps in a row is a figure no one can
    # read. Deliberately the same rule as the PFT map functions.
    ncol = min(3, n_panels)
    nrow = int(np.ceil(n_panels / ncol))

    # Size the panels to the MAP's aspect ratio so a tall region does not get
    # squashed into a square axis.
    if extent is not None:
        lon_span, lat_span = extent[1] - extent[0], extent[3] - extent[2]
    else:
        first = land_cover_by_scenario[labels[0]]
        lon_span = float(first["longitude"].max() - first["longitude"].min())
        lat_span = float(first["latitude"].max() - first["latitude"].min())
    panel_width = max(2.6, panel_height * lon_span / max(lat_span, 1e-6))

    # Add the legend's height to the FIGURE rather than letting it eat the panels'.
    # Constrained layout shrinks the axes to make room for an "outside" legend, and
    # a cartopy axis at fixed aspect loses width as well as height when it shrinks —
    # so a tall legend leaves the maps stranded in white space. `legend_ncol` entries
    # per row at ~0.17 inch, plus padding for the suptitle.
    #
    # The legend also carries the boundary lines, so count those rows too. One entry
    # per drawn polygon layer plus the coastline; if the coastline fails offline we
    # over-reserve by one row, which is invisible.
    n_legend_entries = len(handles) + 1 + sum(
        1 for name in _BOUNDARY_DRAW_ORDER if name in boundaries)
    legend_inches = 0.17 * int(np.ceil(n_legend_entries / legend_ncol)) + 0.8

    fig_width = panel_width * ncol
    fig_height = panel_height * nrow + legend_inches
    fig = plt.figure(figsize=(fig_width, fig_height), layout="constrained")

    # Gridline spacing scales with the view: a few degrees needs 1-degree ticks,
    # where a Madagascar-wide view needs 3. Chosen from the span so the figure stays
    # legible if the domain or the delivery changes.
    tick_step = 1 if lon_span <= 6 else 3

    # Collected from the last panel drawn; every panel gets the same layers, and an
    # empty figure (no scenarios) leaves the legend with classes only.
    boundary_handles = []

    for i, label in enumerate(labels):
        # Latitudes on the left column only, longitudes on the bottom row only. All
        # panels share one view, so repeating them is clutter, and the repeats are
        # what push the leftmost panel's labels off the edge of the figure.
        ax = _map_axes(fig, nrow, ncol, i + 1, tick_step=tick_step,
                       left_labels=(i % ncol == 0),
                       bottom_labels=(i >= (nrow - 1) * ncol))
        ax.pcolormesh(
            land_cover_by_scenario[label]["longitude"],
            land_cover_by_scenario[label]["latitude"],
            land_cover_by_scenario[label],
            transform=ccrs.PlateCarree(), shading="nearest", cmap=cmap, norm=norm,
        )
        boundary_handles = _add_boundaries(ax, boundaries, map_layers)
        # Every panel shares one view, so the catchment stays in the same place and
        # the scenarios can be compared cell for cell.
        if extent is not None:
            ax.set_extent(list(extent), crs=ccrs.PlateCarree())
        else:
            _set_extent_from(ax, land_cover_by_scenario[label], margin=0.0)
        # Panel labels are drawn INSIDE the axes rather than with ax.set_title().
        # A cartopy GeoAxes at a fixed aspect inside a constrained layout reports
        # no usable title position (the title artist ends up with a NaN bounding
        # box) and the title silently never renders — no error, just a missing
        # label. Placing the text in axes coordinates sidesteps that entirely.
        ax.text(0.5, 0.985, label, transform=ax.transAxes,
                ha="center", va="top", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="none", alpha=0.75))

    # `loc="outside lower center"` makes constrained layout RESERVE room for the
    # legend and shrink the axes to fit. Do not go back to reserving margins by
    # hand with `layout_engine.set(rect=...)`: with cartopy axes at a fixed aspect
    # that silently collapses the axes boxes, and the per-panel titles then get
    # positions of NaN and never draw at all.
    #
    # Two columns by default, not more: UNLCCS class names are long even with their
    # brackets stripped ("Mosaic natural vegetation / cropland") and a wider legend
    # runs off both edges. A wider figure can afford `legend_ncol=3`.
    # Extra padding around the axes. Cartopy draws its gridline labels OUTSIDE the
    # axes bounding box, so constrained layout does not know they are there: without
    # h_pad it butts the legend against the longitude labels, and without w_pad the
    # leftmost panel's latitude labels are clipped off the figure edge.
    # Both are safe to set here; `rect` is not (see the panel-label note above).
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.40)

    # Boundary lines share the class legend. This figure is read standalone, so a
    # reader needs to know what the outlines are without going back to figure 00.
    # Appended after the classes so the two groups stay visually separate.
    fig.legend(handles=handles + boundary_handles, loc="outside lower center",
               ncol=legend_ncol, frameon=False, fontsize=7.5)
    if title:
        fig.suptitle(title)
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# 6. PFT / land-cover fraction maps
# ---------------------------------------------------------------------------
def plot_pft_fraction_maps(fields_by_scenario, boundaries, save_path=None,
                           title="Land-cover fraction by scenario", cmap="YlGn",
                           map_layers=None):
    """Small-multiples of a surface-type fraction field, one map per scenario.

    ``fields_by_scenario`` maps a scenario label to a 2-D fraction DataArray (0-1)
    with 2-D lat/lon. All panels share one 0-1 colour scale so scenarios are
    directly comparable. ``boundaries`` is the dict from
    ``io.load_map_boundaries``; the panels are too small for a boundary legend, so
    the notebook states the line convention once instead.
    """
    labels = list(fields_by_scenario)
    ncol = min(3, len(labels))
    nrow = int(np.ceil(len(labels) / ncol))
    fig = plt.figure(figsize=(4 * ncol, 3.2 * nrow))
    for i, label in enumerate(labels):
        # tick_step keeps the gridline labels sparse enough not to run together in
        # a narrow panel; the hub spans well under a degree.
        ax = _map_axes(fig, nrow, ncol, i + 1, tick_step=0.5)
        field = fields_by_scenario[label]
        mesh = ax.pcolormesh(field["longitude"], field["latitude"], field,
                             transform=ccrs.PlateCarree(), shading="nearest",
                             cmap=cmap, vmin=0, vmax=1)
        _add_boundaries(ax, boundaries, map_layers)
        _set_extent_from(ax, field)
        # Panel label via ax.text, NOT ax.set_title: on a cartopy GeoAxes the title
        # artist gets a NaN bounding box and never renders, silently leaving the
        # panels unlabelled.
        _panel_label(ax, label)
    _layout_map_grid(fig, mesh, "fraction (0-1)", nrow=nrow)
    fig.suptitle(title)
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# 10. PFT fraction CHANGE maps (scenario minus baseline)
# ---------------------------------------------------------------------------
def plot_pft_fraction_change_maps(changes_by_scenario, boundaries, save_path=None,
                                  title="Land-cover fraction change vs baseline",
                                  cmap="BrBG", map_layers=None):
    """Small-multiples of a surface-type fraction DIFFERENCE, one map per scenario.

    ``changes_by_scenario`` maps a scenario label to a 2-D DataArray of
    (scenario - baseline) fraction, dimensionless and in the range -1 to 1, with
    2-D lat/lon. The baseline itself is expected to be absent: differencing it
    against itself is identically zero and carries no information.

    All panels share ONE symmetric colour scale spanning the largest absolute
    change found anywhere in the input, so panels are comparable with each other
    and gain reads the opposite of loss. Returns the Figure.
    """
    labels = list(changes_by_scenario)
    ncol = min(3, len(labels))
    nrow = int(np.ceil(len(labels) / ncol))
    fig = plt.figure(figsize=(4 * ncol, 3.2 * nrow))

    # One symmetric limit for every panel. Falling back to 1.0 keeps the colour
    # scale valid if two land covers happen to be identical for this surface type.
    vmax = max(float(np.nanmax(np.abs(field))) for field in
               changes_by_scenario.values()) or 1.0

    for i, label in enumerate(labels):
        ax = _map_axes(fig, nrow, ncol, i + 1, tick_step=0.5)
        field = changes_by_scenario[label]
        mesh = ax.pcolormesh(field["longitude"], field["latitude"], field,
                             transform=ccrs.PlateCarree(), shading="nearest",
                             cmap=cmap, vmin=-vmax, vmax=vmax)
        _add_boundaries(ax, boundaries, map_layers)
        _set_extent_from(ax, field)
        _panel_label(ax, label)
    _layout_map_grid(fig, mesh, "fraction change vs baseline", nrow=nrow)
    fig.suptitle(title)
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# 10. Seven-event figures
#
# Notebook 02 compares SEVEN storylines across NINE sub-basins, so its figures
# are grids where the pilot's were single panels. None of the functions above
# accepts an `ax`, by design — each owns its whole figure — so the grids are
# built here from the same private helpers rather than by calling them.
#
# One colour per scenario throughout, from `_CATEGORY_COLORS`, so a reader learns
# the mapping once and it holds across every figure in the notebook.
# ---------------------------------------------------------------------------
def _cycle_over(labels, chosen, fallback):
    """Map an ordered list of series labels onto a palette or marker cycle.

    A dict is passed straight through, which is how a caller pins one land cover
    to one colour across every figure. A list is cycled by POSITION, so the same
    label can come out differently on two figures that list their series
    differently: use `series_colours` once and pass the mapping when that matters.
    """
    if isinstance(chosen, dict):
        return chosen
    palette = chosen or fallback
    return {label: palette[i % len(palette)] for i, label in enumerate(labels)}


def _series_colours(labels, colors=None):
    """Map an ordered list of series labels to colours, cycling if it runs out."""
    return _cycle_over(labels, colors, _CATEGORY_COLORS)


def _series_markers(labels, markers=None):
    """Map an ordered list of series labels to markers, cycling if it runs out."""
    return _cycle_over(labels, markers, _SERIES_MARKERS)


def series_colours(labels, colors=None) -> dict:
    """A fixed label -> colour map, so one series keeps its colour on every figure.

    Build it ONCE (over every land cover, say) and pass it as ``colors=`` to each
    figure. Without it, colours are assigned by position in whatever list a figure
    happens to draw, so a land cover shown on its own picks up the first colour,
    which belongs to a different land cover everywhere else.

    Parameters
    ----------
    labels : sequence of str
        Every series label that should have a reserved colour, in the order the
        colours are handed out.
    colors : sequence of str, optional
        Palette; ``plotting.category_colours`` from config.yaml. Defaults to the
        module's own Okabe-Ito set.
    """
    return _cycle_over(list(labels), colors, _CATEGORY_COLORS)


def series_markers(labels, markers=None) -> dict:
    """A fixed label -> marker map, the partner of :func:`series_colours`."""
    return _cycle_over(list(labels), markers, _SERIES_MARKERS)


def _caveat_stamp(fig, caveat, fig_height):
    """Stamp a limitation across the top of a figure, in crimson.

    For something a reader must not miss while looking at the PNG on its own, away
    from the notebook cell that explains it.
    """
    fig.text(0.5, 1 - 0.62 / fig_height, caveat, ha="center", fontsize=8,
             color="crimson",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="mistyrose",
                       edgecolor="crimson", alpha=0.9))


def plot_thematic_map(elevation, boundaries, subcatchments=None, save_path=None,
                      title="Morondava catchment: elevation and boundaries",
                      cmap="terrain", map_layers=None, extent=None,
                      ocean_colour="#AFC8DC"):
    """Thematic map of the region: elevation under every boundary layer.

    The orientation figure for notebook 02, and the visual counterpart to the
    elevation analysis: sub-basin mean elevation spans about 13 m on the coast to
    277 m inland, and this is where a reader sees what that gradient looks like.

    TWO THINGS THIS GETS RIGHT, both of which look fine until you check them.
    ``terrain`` reserves its bottom quarter for BELOW sea level, so used whole it
    paints the coastal plain — which is a third of this catchment and entirely
    land — in the same blues as the sea. We therefore use only its land portion.
    And the ocean is NaN in the raster, which would otherwise render as the white
    figure background and read as "no data" rather than "sea", so it is given an
    explicit colour.

    Parameters
    ----------
    elevation : xarray.DataArray
        From ``io.open_elevation``: dims ``(latitude, longitude)``, metres, NaN
        over the sea. Drawn with ``imshow`` rather than ``pcolormesh`` because at
        3 arc-second this is ~13 million cells and pcolormesh would draw every
        quadrilateral individually.
    subcatchments : geopandas.GeoDataFrame, optional
        From ``io.load_subcatchments``. When given, each sub-basin is labelled at
        its centroid with its short name, so the 9-panel grids elsewhere in the
        notebook can be located on the map.
    extent : list, optional
        ``[lon_min, lon_max, lat_min, lat_max]``. Defaults to the elevation
        raster's own bounds.
    ocean_colour : str
        Fill for NaN. Defaults to the same pale blue the land-cover figure uses
        (``land_cover.ocean_colour`` in config.yaml), so the two maps agree.
    """
    fig = plt.figure(figsize=(8, 7))
    ax = _map_axes(fig, 111)

    # Drop the water end of the colormap: for `terrain` that is the lower 25%.
    # Colormaps with no water range are left alone.
    land_cmap = plt.get_cmap(cmap)
    if cmap == "terrain":
        land_cmap = ListedColormap(land_cmap(np.linspace(0.25, 1.0, 256)),
                                   name="terrain_land")
    else:
        land_cmap = land_cmap.copy()
    land_cmap.set_bad(ocean_colour)

    longitude = elevation["longitude"].values
    latitude = elevation["latitude"].values
    mesh = ax.imshow(
        elevation.values, transform=ccrs.PlateCarree(), origin="upper",
        extent=[longitude.min(), longitude.max(), latitude.min(), latitude.max()],
        cmap=land_cmap, vmin=0, interpolation="nearest",
    )

    _add_boundary_legend(ax, _add_boundaries(ax, boundaries, map_layers))
    if extent is None:
        extent = [float(longitude.min()), float(longitude.max()),
                  float(latitude.min()), float(latitude.max())]
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    # Sub-basin names at their centroids. representative_point(), not centroid():
    # a centroid can fall outside a concave basin, putting the label on a
    # neighbour. This is geopandas' guaranteed-inside alternative.
    if subcatchments is not None:
        for _, row in subcatchments.iterrows():
            point = row.geometry.representative_point()
            ax.text(point.x, point.y, row["subcatchment"],
                    transform=ccrs.PlateCarree(), ha="center", va="center",
                    fontsize=8, fontweight="bold", color="#1F4E79",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                              edgecolor="none", alpha=0.7))

    _layout_map_grid(fig, mesh, "elevation [m]")
    # fig.suptitle, not ax.set_title: an axes-level title never renders on GeoAxes.
    fig.suptitle(title)
    return _save(fig, save_path)


def plot_subcatchment_bar_grid(values, save_path=None,
                               title="Max 1-day runoff by storyline and sub-basin",
                               ylabel="mm/day", colors=None, baseline_label=None):
    """Grid of grouped bars: one row per storyline, one column per sub-basin.

    The headline figure of notebook 02's section 7. Each panel holds one bar per
    scenario, drawn touching so the comparison a reader makes is within the
    panel: how much lower is the restored bar than the degraded one, in THIS
    sub-basin under THIS event.

    Rows share a y-axis, columns do not. Events differ in magnitude by a factor
    of four, so one scale across the whole grid would flatten the smaller events
    to invisibility; within a row the scale is common, so bar heights are
    comparable across sub-basins for that event, which is the comparison the
    sub-basin breakdown exists to support.

    Parameters
    ----------
    values : dict
        ``{storyline_label: {subcatchment_label: {scenario_label: value}}}``.
        Row order is the outer dict's order, column order the first inner dict's,
        so the caller controls both (the notebook orders sub-basins by elevation).
    baseline_label : str, optional
        That scenario's bars get a black outline, so the reference is obvious.

    Returns
    -------
    matplotlib.figure.Figure
    """
    storyline_labels = list(values)
    subcatchment_labels = list(next(iter(values.values())))
    scenario_labels = list(next(iter(next(iter(values.values())).values())))
    colour_of = _series_colours(scenario_labels, colors)

    n_row, n_col = len(storyline_labels), len(subcatchment_labels)

    # Column headings WRAP to the panel width. They are usually short sub-basin
    # codes ("SB7"), but section 7b reuses this figure with the storylines as
    # columns, and "A: most intense (2679 yr)" is several times wider than a 1.35
    # inch panel: unwrapped, neighbouring headings overprint each other. Roughly
    # 0.075 inch per character at this font size.
    panel_width = 1.35
    heading_chars = max(8, int(panel_width / 0.075))
    headings = [textwrap.fill(str(label), heading_chars)
                for label in subcatchment_labels]
    heading_lines = max(heading.count("\n") + 1 for heading in headings)

    fig_width = panel_width * n_col + 1.6
    # Room for the suptitle plus however many lines the headings wrapped onto.
    top_inches = 0.42 + 0.15 * heading_lines
    fig_height = 1.5 * n_row + 0.75 + top_inches
    fig, axes = plt.subplots(n_row, n_col, figsize=(fig_width, fig_height),
                             sharey="row", squeeze=False)

    for row, storyline_label in enumerate(storyline_labels):
        for col, subcatchment_label in enumerate(subcatchment_labels):
            ax = axes[row][col]
            per_scenario = values[storyline_label][subcatchment_label]
            # width=1.0 with integer positions: bars touch, which reads as one
            # group per panel rather than three separate measurements.
            bars = ax.bar(range(len(scenario_labels)),
                          [per_scenario[s] for s in scenario_labels],
                          width=1.0,
                          color=[colour_of[s] for s in scenario_labels])
            if baseline_label in scenario_labels:
                bar = bars[scenario_labels.index(baseline_label)]
                bar.set_edgecolor("black")
                bar.set_linewidth(1.4)
            ax.set_xticks([])
            ax.margins(x=0.05)
            ax.grid(True, axis="y", alpha=0.3)
            ax.tick_params(labelsize=7)
            if row == 0:
                ax.set_title(headings[col], fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{storyline_label}\n[{ylabel}]", fontsize=7)

    fig.legend(handles=[mpatches.Patch(facecolor=colour_of[s], label=s)
                        for s in scenario_labels],
               loc="lower center", ncol=len(scenario_labels), fontsize=8,
               frameon=False)
    # Margins are set in INCHES and converted, not as fixed fractions. The figure
    # grows with the number of storylines, so a fixed 0.92 top reserves more and
    # more space as rows are added, while the suptitle and the column headings it
    # has to clear stay the same size — at five rows it is generous, at two the
    # suptitle lands on top of the headings. tight_layout is not an option here:
    # the figure-level legend is not an axes artist, so it reserves no room for it
    # and the bottom row draws straight through the legend.
    fig.suptitle(title, y=1 - 0.26 / fig_height)
    fig.subplots_adjust(left=1.15 / fig_width, right=1 - 0.15 / fig_width,
                        top=1 - top_inches / fig_height, bottom=0.55 / fig_height,
                        wspace=0.25, hspace=0.30)
    return _save(fig, save_path)


def plot_storyline_map_grid(fields_by_storyline, boundaries, save_path=None,
                            title=None, cmap="RdBu_r", units="", map_layers=None,
                            extent=None, symmetric=True, ncol=3):
    """Small-multiple maps sharing one colour scale, one panel per storyline.

    The seven-event form of ``plot_spatial_change_map``. One scale across all
    panels is the point: it is what lets a reader see that one event's response
    is several times another's, which per-panel scaling would hide.

    Parameters
    ----------
    fields_by_storyline : dict
        ``{storyline_label: 2-D DataArray}`` with 2-D lat/lon coords. Usually the
        full delivered domain rather than the clip: the response does not stop at
        the catchment divide, and seeing that is the point.
    symmetric : bool
        Centre the scale on zero, for a difference field. Set False for a field
        that is not a difference.
    extent : list, optional
        Shared ``[lon_min, lon_max, lat_min, lat_max]`` for every panel, e.g. from
        ``io.model_domain_extent``. Defaults to each panel's own field bounds,
        which is fine when they share a grid.
    """
    labels = list(fields_by_storyline)
    n_col = min(ncol, len(labels))
    n_row = int(np.ceil(len(labels) / n_col))

    if symmetric:
        vmax = max(float(np.nanmax(np.abs(field)))
                   for field in fields_by_storyline.values()) or 1.0
        vmin = -vmax
    else:
        vmin = min(float(np.nanmin(field)) for field in fields_by_storyline.values())
        vmax = max(float(np.nanmax(field)) for field in fields_by_storyline.values())

    fig = plt.figure(figsize=(4 * n_col, 3.4 * n_row))
    for index, label in enumerate(labels):
        field = fields_by_storyline[label]
        ax = _map_axes(fig, n_row, n_col, index + 1, tick_step=1,
                       left_labels=index % n_col == 0,
                       bottom_labels=index >= len(labels) - n_col)
        mesh = ax.pcolormesh(
            field["longitude"], field["latitude"], field,
            transform=ccrs.PlateCarree(), shading="nearest", cmap=cmap,
            vmin=vmin, vmax=vmax,
        )
        _add_boundaries(ax, boundaries, map_layers)
        if extent is not None:
            ax.set_extent(extent, crs=ccrs.PlateCarree())
        else:
            _set_extent_from(ax, field)
        _panel_label(ax, label)

    _layout_map_grid(fig, mesh, f"change [{units}]" if symmetric else units,
                     nrow=n_row)
    fig.suptitle(title)
    return _save(fig, save_path)


def plot_subcatchment_historical_grid(distributions, storyline_values,
                                      save_path=None, title=None, ylabel="value",
                                      ncol=3, colors=None, caveat=None):
    """Grid of historical distributions with storyline points, one panel per basin.

    Section 10's figure. Each panel is one sub-basin: boxes give that basin's
    1980-2014 distribution of the annual metric under each land cover, and each
    storyline's value for that basin is a point on its own box.

    Panels do NOT share a y-axis. Sub-basin runoff spans a wide range, and the
    question each panel answers is "how far outside ITS OWN record does this
    event sit", which is a within-panel comparison.

    Parameters
    ----------
    distributions : dict
        ``{panel_label: {box_label: 1-D array of yearly values}}``. Panel order is
        the outer dict's order; the notebook orders sub-basins by elevation.
    storyline_values : dict
        ``{panel_label: {storyline_label: {box_label: value}}}``. Each point is
        drawn above its own box, so a comparison is never across land covers by
        accident. A box_label absent from a panel's boxes is skipped.
    caveat : str, optional
        Stamped on the figure in crimson, for a limitation a reader must not miss.
    """
    panel_labels = list(distributions)
    n_col = min(ncol, len(panel_labels))
    n_row = int(np.ceil(len(panel_labels) / n_col))
    storyline_labels = sorted({name
                               for panel in storyline_values.values()
                               for name in panel})
    colour_of = _series_colours(storyline_labels, colors)
    # One marker per storyline as well as one colour: the points sit on top of
    # each other on a narrow box, and shape survives that better than hue alone.
    marker_of = _series_markers(storyline_labels)

    # The legend wraps to fit the figure's width rather than always sitting on one
    # row: with five storylines and long labels, a single row overruns both edges of
    # a two-panel figure. About 2.6 inches per entry is what the labels need.
    legend_ncol = max(1, min(len(storyline_labels), int((4.2 * n_col) // 2.6)))
    legend_rows = int(np.ceil(len(storyline_labels) / legend_ncol))

    # Margins in INCHES, converted below. A fixed fraction reserves space in
    # proportion to the figure, but the suptitle, the rotated box labels and the
    # legend are all a fixed physical size, so a fraction that looks right on the
    # nine-panel grid leaves the two-panel one with its title on top of its panels.
    top_inches = 0.70                        # suptitle plus panel titles
    bottom_inches = 0.45 + 0.30 * legend_rows  # rotated box labels plus the legend
    fig_width, fig_height = 4.2 * n_col, 3.2 * n_row + top_inches + bottom_inches

    fig, axes = plt.subplots(n_row, n_col, figsize=(fig_width, fig_height),
                             squeeze=False)
    flat_axes = [ax for row in axes for ax in row]

    for ax, panel_label in zip(flat_axes, panel_labels):
        boxes = distributions[panel_label]
        box_labels = list(boxes)
        # Drop non-finite years rather than letting matplotlib raise on them.
        data = [np.asarray(boxes[name], dtype="float64") for name in box_labels]
        data = [values[np.isfinite(values)] for values in data]
        ax.boxplot(data, tick_labels=box_labels, widths=0.5)

        for storyline_label, per_box in storyline_values.get(panel_label, {}).items():
            for box_label, value in per_box.items():
                if box_label not in box_labels or not np.isfinite(value):
                    continue
                ax.scatter(box_labels.index(box_label) + 1, value,
                           s=45, zorder=3, color=colour_of[storyline_label],
                           marker=marker_of[storyline_label],
                           edgecolor="black", linewidth=0.4)

        ax.set_title(panel_label, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(axis="x", labelsize=7, rotation=20)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    # Trailing empty panels when the count does not fill the grid.
    for ax in flat_axes[len(panel_labels):]:
        ax.set_visible(False)

    fig.legend(handles=[Line2D([], [], linestyle="none",
                               marker=marker_of[label], color=colour_of[label],
                               markeredgecolor="black", markeredgewidth=0.4,
                               label=label)
                        for label in storyline_labels],
               loc="lower center", ncol=legend_ncol, fontsize=8, frameon=False)
    if caveat:
        _caveat_stamp(fig, caveat, fig_height)
    fig.suptitle(title, y=1 - 0.26 / fig_height)
    fig.subplots_adjust(left=0.75 / fig_width, right=1 - 0.15 / fig_width,
                        top=1 - top_inches / fig_height,
                        bottom=bottom_inches / fig_height,
                        wspace=0.30, hspace=0.55)
    return _save(fig, save_path)


def plot_two_factor_scatter(points, x_column, y_column, colour_column,
                            marker_column, save_path=None,
                            title="Change against an explanatory variable",
                            xlabel="explanatory variable", ylabel="change (%)",
                            colors=None, markers=None, colour_order=None,
                            marker_order=None, colour_title=None,
                            marker_title=None, reference_line=0.0, alpha=1.0,
                            caveat=None):
    """Scatter carrying TWO categories at once: one as colour, one as shape.

    Section 13's figure. Every point is one (event, sub-basin, land cover)
    comparison, and two of those three need to be readable off the figure: colour
    says WHERE (which sub-basin) and shape says WHICH LAND COVER. The event is
    recoverable from the x-axis on the event-scale measures, and from the CSV
    otherwise, so it is deliberately not a third encoding.

    Two legends, one per factor, because a combined legend of 9 x 2 entries would
    be longer than the figure is tall.

    Parameters
    ----------
    points : pandas.DataFrame
        Tidy, one row per point. Only the four named columns are read.
    x_column, y_column : str
        Columns to plot. y is a percentage change here, but nothing enforces that.
    colour_column, marker_column : str
        Categorical columns driving the two encodings.
    colour_order, marker_order : sequence, optional
        Category order, which fixes which colour and which shape each category
        gets. Pass the notebook's own order (sub-basins by elevation, land covers
        as configured); without it the order is whatever the data happens to hold.
    colors, markers : sequence or dict, optional
        Palette and marker cycle, from config.yaml. Cycled if a category runs past
        the end of either.
    colour_title, marker_title : str, optional
        Legend headings. Default to the column names, which are usually the
        table's names rather than a reader's.

    Returns
    -------
    matplotlib.figure.Figure
    """
    colour_values = (list(colour_order) if colour_order is not None
                     else list(dict.fromkeys(points[colour_column])))
    marker_values = (list(marker_order) if marker_order is not None
                     else list(dict.fromkeys(points[marker_column])))
    colour_of = _series_colours(colour_values, colors)
    marker_of = _series_markers(marker_values, markers)

    fig_height = 5.5
    fig, ax = plt.subplots(figsize=(9, fig_height))
    if reference_line is not None:
        ax.axhline(reference_line, color="k", linestyle="--", linewidth=0.8,
                   alpha=0.6)

    # One scatter call per (colour, shape) combination: matplotlib takes a single
    # marker per call, so a per-point shape has to be drawn group by group.
    for colour_value in colour_values:
        for marker_value in marker_values:
            group = points[(points[colour_column] == colour_value)
                           & (points[marker_column] == marker_value)]
            if group.empty:
                continue
            ax.scatter(group[x_column], group[y_column], s=55,
                       color=colour_of[colour_value],
                       marker=marker_of[marker_value], alpha=alpha,
                       edgecolor="black", linewidth=0.4, zorder=3)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    # Colour legend inside the axes, shape legend below it. `add_artist` is what
    # keeps the first one: a second `ax.legend` call would otherwise replace it.
    colour_handles = [Line2D([], [], linestyle="none", marker="o",
                             color=colour_of[value], markeredgecolor="black",
                             markeredgewidth=0.4, label=str(value))
                      for value in colour_values]
    marker_handles = [Line2D([], [], linestyle="none", marker=marker_of[value],
                             color="#555555", markeredgecolor="black",
                             markeredgewidth=0.4, label=str(value))
                      for value in marker_values]
    colour_legend = ax.legend(handles=colour_handles,
                              title=colour_title or colour_column,
                              fontsize=8, title_fontsize=8, loc="upper left",
                              bbox_to_anchor=(1.01, 1.0), frameon=False)
    ax.add_artist(colour_legend)
    ax.legend(handles=marker_handles, title=marker_title or marker_column,
              fontsize=8, title_fontsize=8, loc="lower left",
              bbox_to_anchor=(1.01, 0.0), frameon=False)

    fig.tight_layout()
    if caveat:
        fig.subplots_adjust(top=1 - 1.05 / fig_height)
        _caveat_stamp(fig, caveat, fig_height)
    return _save(fig, save_path)


def plot_change_scatter(series, save_path=None,
                        title="Change against an explanatory variable",
                        xlabel="explanatory variable", ylabel="change (%)",
                        colors=None, markers=None, annotate=None,
                        reference_line=0.0, alpha=1.0, caveat=None):
    """Scatter of a change against something that might explain it, one series per group.

    Deliberately general in its x-axis, because notebook 02 asks the same shape of
    question three times and the answer should be read the same way each time:

    * section 7c, change against SUB-BASIN MEAN ELEVATION, one series per storyline
      and one point per sub-basin. Does the land-cover effect have a topographic
      signature?
    * section 13, change against a measure of EVENT MAGNITUDE, one series per land
      cover and one point per sub-basin per event. Does the benefit hold as events
      grow?
    * the same question at catchment scale, one point per event.

    In all of them, a consistent ordering across series is evidence and a scatter
    that reorders from series to series is not.

    Parameters
    ----------
    series : dict
        ``{series_label: (x_values, y_values)}``, both 1-D and the same length,
        with the points in a consistent order across series.
    colors, markers : sequence or dict, optional
        Palette and marker cycle, or fixed label maps from :func:`series_colours`
        and :func:`series_markers`. Colour is the primary encoding; shape is there
        so seven series, or a hundred-odd overlapping points, stay separable.
    annotate : sequence of str, optional
        Point labels, in that same order. When given, the points of the FIRST
        series are labelled; repeating the labels on every series would be
        unreadable, and the x positions are shared anyway.
    reference_line : float or None
        Horizontal line, e.g. 0 to mark "no change". None to omit.
    alpha : float
        Point opacity. Below 1 for a crowded figure, where overlapping points
        would otherwise read as one.
    caveat : str, optional
        Stamped on the figure in crimson, for a limitation a reader must not miss
        when the PNG is read away from the notebook.
    """
    labels = list(series)
    colour_of = _series_colours(labels, colors)
    marker_of = _series_markers(labels, markers)

    fig_height = 5.0
    fig, ax = plt.subplots(figsize=(8, fig_height))
    if reference_line is not None:
        ax.axhline(reference_line, color="k", linestyle="--", linewidth=0.8,
                   alpha=0.6)

    for label in labels:
        x_values, y_values = series[label]
        ax.scatter(x_values, y_values, s=55, color=colour_of[label], label=label,
                   marker=marker_of[label], alpha=alpha,
                   edgecolor="black", linewidth=0.4, zorder=3)

    if annotate is not None and labels:
        x_values, y_values = series[labels[0]]
        for x, y, name in zip(x_values, y_values, annotate):
            ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, 4),
                        fontsize=7, color="#555555")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    # After tight_layout, and with the axes pulled down to make room: stamped at the
    # default height the banner would sit over the top of the data.
    if caveat:
        fig.subplots_adjust(top=1 - 1.05 / fig_height)
        _caveat_stamp(fig, caveat, fig_height)
    return _save(fig, save_path)


def plot_subcatchment_timeseries_grid(series_by_basin, save_path=None, title=None,
                                      ylabel="value", ncol=3, colors=None,
                                      share_y=True, caveat=None):
    """Grid of event-relative series, one panel per sub-basin, one line per land cover.

    The per-sub-basin counterpart of :func:`plot_event_timeseries`, for ONE
    variable at a time. There, each panel is a different variable over the whole
    catchment; here, each panel is the same variable in a different place.

    Panels DO share a y-axis by default, unlike
    :func:`plot_subcatchment_historical_grid`. The question here is a comparison
    BETWEEN panels ("which basin responds hardest, and where do the land covers
    separate"), and per-panel scaling would make nine basins spanning a factor of
    ten look alike. Set ``share_y=False`` where the small basins would otherwise
    vanish.

    Parameters
    ----------
    series_by_basin : dict
        ``{basin_label: {series_label: 1-D DataArray carrying a days_from_t0
        coordinate}}``. Panel order is the outer dict's order (the notebook passes
        elevation order); line order and colour come from the inner dict.
    ylabel : str
        Variable name and units, e.g. ``"Runoff [mm/day]"``. Drawn on the left
        column only.
    caveat : str, optional
        Stamped on the figure in crimson.

    Returns
    -------
    matplotlib.figure.Figure
    """
    panel_labels = list(series_by_basin)
    n_col = min(ncol, len(panel_labels))
    n_row = int(np.ceil(len(panel_labels) / n_col))
    # Series order from the first panel, so every panel colours a land cover the
    # same way even if one basin is missing a series.
    series_labels = list(series_by_basin[panel_labels[0]])
    colour_of = _series_colours(series_labels, colors)
    # Dash pattern as well as colour: the two restoration covers track each other to
    # within a line width in most basins, and whichever is drawn second hides the
    # other completely on a plain solid line.
    style_of = _cycle_over(series_labels, None, _SERIES_LINESTYLES)

    # Margins in INCHES, converted below, for the same reason as the historical
    # grid: suptitle, legend and axis labels are a fixed physical size, so a
    # fraction that suits a nine-panel figure crushes a two-panel one.
    top_inches = 0.70
    bottom_inches = 0.75
    fig_width, fig_height = 3.0 * n_col, 2.2 * n_row + top_inches + bottom_inches

    fig, axes = plt.subplots(n_row, n_col, figsize=(fig_width, fig_height),
                             squeeze=False, sharex=True, sharey=share_y)
    flat_axes = [ax for row in axes for ax in row]

    for index, (ax, panel_label) in enumerate(zip(flat_axes, panel_labels)):
        for series_label, series in series_by_basin[panel_label].items():
            ax.plot(series["days_from_t0"], series.values, linewidth=1.2,
                    color=colour_of.get(series_label),
                    linestyle=style_of[series_label], label=series_label)
        # t0 is the rainfall peak, so day 0 is the anchor every panel shares.
        ax.axvline(0, color="k", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_title(panel_label, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8)
        if index % n_col == 0:
            ax.set_ylabel(ylabel, fontsize=8)
        if index >= len(panel_labels) - n_col:
            ax.set_xlabel("Days from t0", fontsize=8)
            # `sharex` hides tick labels on every row but the grid's last. When the
            # basin count does not fill the grid those last axes are hidden below,
            # taking the only tick labels with them, so put them back here.
            ax.tick_params(labelbottom=True)

    # Trailing empty panels when the basin count does not fill the grid.
    for ax in flat_axes[len(panel_labels):]:
        ax.set_visible(False)

    fig.legend(handles=[Line2D([], [], color=colour_of[label],
                               linestyle=style_of[label], label=label)
                        for label in series_labels],
               loc="lower center", ncol=len(series_labels), fontsize=8,
               frameon=False)
    if caveat:
        _caveat_stamp(fig, caveat, fig_height)
    fig.suptitle(title, y=1 - 0.26 / fig_height)
    fig.subplots_adjust(left=0.85 / fig_width, right=1 - 0.15 / fig_width,
                        top=1 - top_inches / fig_height,
                        bottom=bottom_inches / fig_height,
                        wspace=0.25, hspace=0.45)
    return _save(fig, save_path)
