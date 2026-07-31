"""
plotting.py — every figure, one function per figure type.

Each function takes prepared data, returns a matplotlib ``Figure``, and (when
given a ``save_path``) writes it to outputs/figures. Keep this module linear and
readable: a scientist should be able to change a colour or an axis label without
reading the whole file. matplotlib is the deliverable; hvplot (in the notebook)
is a bonus.

Spatial maps use cartopy for a proper lon/lat aspect and gridlines, but do NOT
add downloaded Natural Earth features (coastlines etc.) so figures render offline
and headless. The Morondava polygon itself is the geographic reference.
"""
from __future__ import annotations

from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap


def _save(fig, save_path):
    """Write the figure to save_path (creating parent dirs) and return it.

    We deliberately avoid ``bbox_inches="tight"``: it mis-crops cartopy GeoAxes
    that carry gridline labels and a colorbar (collapsing the map to the
    colorbar). Layout is handled per-figure instead (constrained / tight_layout).
    """
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def _map_axes(fig, *subplot_spec, tick_step=None):
    """A PlateCarree axis with labelled gridlines and no downloaded features.

    ``subplot_spec`` is forwarded to ``fig.add_subplot`` — either a 3-digit int
    (e.g. ``111``) or separate ``(nrow, ncol, index)`` arguments.

    ``tick_step`` (degrees) forces a coarser gridline spacing. Cartopy's automatic
    locator is chosen for a full-width figure; in a narrow small-multiple panel it
    produces labels that run into each other.
    """
    ax = fig.add_subplot(*subplot_spec, projection=ccrs.PlateCarree())
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="grey", alpha=0.5)
    gl.top_labels = gl.right_labels = False
    if tick_step is not None:
        gl.xlocator = mticker.MultipleLocator(tick_step)
        gl.ylocator = mticker.MultipleLocator(tick_step)
    return ax


def _add_hub(ax, gdf, color="red"):
    """Outline the Morondava hub polygon on a map axis."""
    ax.add_geometries(gdf.geometry, crs=ccrs.PlateCarree(),
                      facecolor="none", edgecolor=color, linewidth=1.6)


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
def plot_boundary_over_grid(field2d, gdf, save_path=None,
                            title="Morondava hub over the model grid",
                            cmap="viridis"):
    """Show a 2-D field with the hub polygon overlaid — a clip sanity check.

    ``field2d`` is a 2-D DataArray with 2-D ``latitude``/``longitude`` coords
    (e.g. rainfall on t0, clipped or a local subset). Cells are drawn with
    ``shading="nearest"`` so each grid box is visible, and cell edges are outlined
    so you can count which boxes fall inside the polygon.
    """
    fig = plt.figure(figsize=(7.5, 6))
    ax = _map_axes(fig, 111)
    mesh = ax.pcolormesh(
        field2d["longitude"], field2d["latitude"], field2d,
        transform=ccrs.PlateCarree(), shading="nearest", cmap=cmap,
        edgecolors="white", linewidth=0.3,
    )
    _add_hub(ax, gdf)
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
                          title="Event-relative hydrological response"):
    """Stacked panels of catchment series vs days-from-t0, one line per scenario.

    ``panels`` is an ordered list of ``(variable_label, series_by_scenario)``,
    where ``series_by_scenario`` maps a scenario label to a 1-D DataArray carrying
    a ``days_from_t0`` coordinate. A dashed vertical line marks t0 (day 0). Every
    panel shares the same x-axis so rainfall, runoff, soil moisture and ET line up.
    """
    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(9, 2.4 * n), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (var_label, series_by_scenario) in zip(axes, panels):
        for scenario_label, series in series_by_scenario.items():
            ax.plot(series["days_from_t0"], series.values, label=scenario_label,
                    linewidth=1.4)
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
def plot_spatial_change_map(change_field, gdf, save_path=None, title=None,
                            cmap="RdBu_r", units=""):
    """Map a (scenario - baseline) field over the hub with a diverging colour scale.

    The colour scale is symmetric about zero so increases and decreases are
    comparable. ``change_field`` is a 2-D DataArray (dims y, x) with 2-D lat/lon.
    """
    fig = plt.figure(figsize=(7.5, 6))
    ax = _map_axes(fig, 111)
    vmax = float(np.nanmax(np.abs(change_field))) or 1.0
    mesh = ax.pcolormesh(
        change_field["longitude"], change_field["latitude"], change_field,
        transform=ccrs.PlateCarree(), shading="nearest", cmap=cmap,
        vmin=-vmax, vmax=vmax,
    )
    _add_hub(ax, gdf, color="black")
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
# A deliberately plain, colour-blind-safe set: orange / blue / grey are
# distinguishable under all common forms of colour vision deficiency.
_CATEGORY_COLORS = ["#E69F00", "#56B4E9", "#999999", "#009E73", "#CC79A7"]


def plot_categorical_maps(fields_by_title, category_labels, gdf, save_path=None,
                          title=None, colors=None):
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
    gdf : geopandas.GeoDataFrame
        The Morondava hub, outlined on every panel for geographic reference.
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
        _add_hub(ax, gdf, color="black")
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
# 5d. Regional orientation map: land cover + modelled change
# ---------------------------------------------------------------------------
def plot_regional_land_cover_and_change(
        land_cover, classes, change_fields, gdf,
        save_path=None, title=None, units="mm/day", ocean_color="#AFC8DC",
        land_cover_label="Land cover", backdrop_alpha=0.45,
        change_cmap="RdBu_r", extent=None):
    """Regional land cover, with each scenario's modelled change drawn over it.

    The orientation figure: it answers "where is this catchment, what is the
    landscape around it, and where does the model say the runoff changes?" in one
    view. The leftmost panel is the land cover at full strength with its legend;
    each remaining panel repeats it faded as a backdrop and draws one scenario's
    change field over the model domain. The hub polygon is outlined on every panel.

    Parameters
    ----------
    land_cover : xarray.DataArray
        2-D array of class codes with ``latitude``/``longitude`` coordinates;
        ``0`` = no data (ocean). See ``io.open_land_cover_map``.
    classes : pandas.DataFrame
        Columns ``code``, ``class_name``, ``colour`` (hex RGB). See
        ``io.load_land_cover_classes``. Only classes actually PRESENT in this map
        get a legend entry — the table covers every scenario, so listing all of
        them would fill the legend with classes that are not on the page.
    change_fields : dict
        Scenario label -> 2-D DataArray of change (e.g. scenario minus baseline
        peak runoff), on the model grid. Drawn opaque over the backdrop, on a
        diverging scale shared across ALL panels so scenarios are comparable.
        Pass an empty dict for a land-cover-only figure.
    gdf : geopandas.GeoDataFrame
        The hub polygon, outlined on every panel.
    backdrop_alpha : float
        Opacity of the land cover behind a change field. Low enough that the data
        reads first, high enough to keep the coastline legible.
    extent : sequence of float, optional
        Map view as ``[lon_min, lon_max, lat_min, lat_max]``, shared by every
        panel. Without it the panels frame on the whole land-cover raster.

    Returns
    -------
    matplotlib.figure.Figure
    """
    labels = list(change_fields)
    n_panels = 1 + len(labels)

    # Build a colour lookup indexed BY CODE, so slot k is the colour of code k and
    # the colormap can be indexed with the raw raster values. Slot 0 is no-data.
    highest_code = int(classes["code"].max())
    colors = [ocean_color] + ["#dddddd"] * highest_code
    for code, colour in zip(classes["code"], classes["colour"]):
        colors[int(code)] = colour if str(colour).startswith("#") else f"#{colour}"
    cmap = ListedColormap(colors)
    # Boundaries on the half-integers so code k lands squarely in the k-th band.
    norm = BoundaryNorm(np.arange(-0.5, highest_code + 1.5), len(colors))
    dominant_types = land_cover      # keep the drawing code below one clear name

    # A single symmetric scale across every scenario — panels are only comparable
    # if they share it, and symmetric so an increase and a decrease read equally.
    if labels:
        change_max = max(float(np.nanmax(np.abs(f))) for f in change_fields.values())
        change_max = change_max or 1.0

    # Size the panels to the MAP's aspect ratio so a tall region does not get
    # squashed into a square axis (Madagascar is far taller than it is wide).
    if extent is not None:
        lon_span, lat_span = extent[1] - extent[0], extent[3] - extent[2]
    else:
        lon_span = float(dominant_types["longitude"].max() - dominant_types["longitude"].min())
        lat_span = float(dominant_types["latitude"].max() - dominant_types["latitude"].min())
    panel_height = 6.4
    panel_width = max(2.6, panel_height * lon_span / max(lat_span, 1e-6))

    fig_width, fig_height = panel_width * n_panels, panel_height
    fig = plt.figure(figsize=(fig_width, fig_height), layout="constrained")

    for i in range(n_panels):
        ax = _map_axes(fig, 1, n_panels, i + 1, tick_step=3)
        is_land_cover_panel = (i == 0)
        ax.pcolormesh(
            dominant_types["longitude"], dominant_types["latitude"], dominant_types,
            transform=ccrs.PlateCarree(), shading="nearest", cmap=cmap, norm=norm,
            alpha=1.0 if is_land_cover_panel else backdrop_alpha,
        )
        if is_land_cover_panel:
            panel_title = land_cover_label
        else:
            field = change_fields[labels[i - 1]]
            mesh = ax.pcolormesh(
                field["longitude"], field["latitude"], field,
                transform=ccrs.PlateCarree(), shading="nearest", cmap=change_cmap,
                vmin=-change_max, vmax=change_max,
            )
            panel_title = labels[i - 1]
        _add_hub(ax, gdf, color="black")
        # Every panel shares one view, so the hub stays in the same geographic
        # context rather than each panel zooming to its own data.
        if extent is not None:
            ax.set_extent(list(extent), crs=ccrs.PlateCarree())
        else:
            _set_extent_from(ax, dominant_types, margin=0.0)
        # Panel labels are drawn INSIDE the axes rather than with ax.set_title().
        # A cartopy GeoAxes at a fixed aspect inside a constrained layout reports
        # no usable title position (the title artist ends up with a NaN bounding
        # box) and the title silently never renders — no error, just a missing
        # label. Placing the text in axes coordinates sidesteps that entirely, and
        # the top of this view is open ocean, so nothing is obscured.
        ax.text(0.5, 0.985, panel_title, transform=ax.transAxes,
                ha="center", va="top", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="none", alpha=0.75))

    if labels:
        fig.colorbar(mesh, ax=fig.axes, shrink=0.55, pad=0.02,
                     label=f"change vs baseline [{units}]")

    # Legend only for the classes that actually occur. The class table spans every
    # scenario (27 classes), of which a given map uses ~14; listing the absent ones
    # would make the legend harder to read and imply they are on the page.
    code_to_name = dict(zip(classes["code"].astype(int), classes["class_name"]))
    present = sorted(int(v) for v in np.unique(dominant_types) if v > 0)
    handles = [mpatches.Patch(facecolor=colors[code], edgecolor="black",
                              linewidth=0.4, label=code_to_name.get(code, f"code {code}"))
               for code in present]

    # `loc="outside lower center"` makes constrained layout RESERVE room for the
    # legend and shrink the axes to fit. Do not go back to reserving margins by
    # hand with `layout_engine.set(rect=...)`: with cartopy axes at a fixed aspect
    # that silently collapses the axes boxes, and the per-panel titles then get
    # positions of NaN and never draw at all.
    #
    # Two columns, not more: UNLCCS class names are long ("Mosaic natural
    # vegetation (Tree, shrub, herbaceous cover) (>50%) / cropland (<50%)") and a
    # wider legend simply runs off both edges of the figure.
    # Extra vertical padding before the legend. Cartopy draws its gridline labels
    # OUTSIDE the axes bounding box, so constrained layout does not know they are
    # there and butts the legend straight up against the longitude labels.
    # h_pad is safe to set here; `rect` is not (see the panel-label note above).
    fig.get_layout_engine().set(h_pad=0.12)
    fig.legend(handles=handles, loc="outside lower center", ncol=2,
               frameon=False, fontsize=7.5)
    if title:
        fig.suptitle(title)
    return _save(fig, save_path)


# ---------------------------------------------------------------------------
# 6. PFT / land-cover fraction maps
# ---------------------------------------------------------------------------
def plot_pft_fraction_maps(fields_by_scenario, gdf, save_path=None,
                           title="Land-cover fraction by scenario", cmap="YlGn"):
    """Small-multiples of a surface-type fraction field, one map per scenario.

    ``fields_by_scenario`` maps a scenario label to a 2-D fraction DataArray (0-1)
    with 2-D lat/lon. All panels share one 0-1 colour scale so scenarios are
    directly comparable.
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
        _add_hub(ax, gdf, color="black")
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
def plot_pft_fraction_change_maps(changes_by_scenario, gdf, save_path=None,
                                  title="Land-cover fraction change vs baseline",
                                  cmap="BrBG"):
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
        _add_hub(ax, gdf, color="black")
        _set_extent_from(ax, field)
        _panel_label(ax, label)
    _layout_map_grid(fig, mesh, "fraction change vs baseline", nrow=nrow)
    fig.suptitle(title)
    return _save(fig, save_path)
