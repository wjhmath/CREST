#!/usr/bin/env python3

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import (
    LinearSegmentedColormap,
    Normalize,
)

# ============================================================
# utilities
# ============================================================

def load_module(path):

    spec = importlib.util.spec_from_file_location(
        "base_v5",
        path,
    )

    module = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(
        module
    )

    return module


def short_pathway(text):

    x = str(text)

    replacements = {
        "HRI heme response [R]":
            "HRI heme resp.",

        "Neutrophil degran. [R]":
            "Neutrophil degran.",

        "OXPHOS [G]":
            "OXPHOS",

        "OXPHOS [H]":
            "OXPHOS",

        "Electron transport / ATP [R]":
            "Electron transport",

        "Pancreas beta cells [H]":
            "Pancreas β cells",

        "Complex I assembly [G]":
            "Complex I assembly",

        "Insulin secretion reg. [R]":
            "Insulin secretion",
    }

    return replacements.get(
        x,
        x.replace(" [R]", "")
         .replace(" [G]", "")
         .replace(" [H]", "")
    )


# ============================================================
# Move panel-e heatmap color bar to the LEFT
# ============================================================

def improve_panel_e(fig):

    if getattr(
        fig,
        "_figure4_e_v8_done",
        False,
    ):
        return

    heat = None
    old_bar = None

    # Identify e heatmap from its marker labels.
    for ax in fig.axes:

        labels = [
            t.get_text()
            for t in ax.get_yticklabels()
        ]

        if (
            ax.images
            and
            "ABCC8" in labels
            and
            "DDIT3" in labels
        ):
            heat = ax

        title = (
            ax.get_title()
            if hasattr(
                ax,
                "get_title"
            )
            else ""
        )

        if (
            isinstance(title, str)
            and
            "gene z-score"
            in title.lower()
        ):
            old_bar = ax

    if heat is None:
        return

    if old_bar is not None:
        old_bar.set_visible(
            False
        )

    pos = heat.get_position().bounds

    # Slim vertical bar in the natural gap left of e.
    cax = fig.add_axes([
        pos[0] - 0.0170,
        pos[1] + 0.18 * pos[3],
        0.0062,
        0.55 * pos[3],
    ])

    im = heat.images[0]

    cb = fig.colorbar(
        mpl.cm.ScalarMappable(
            norm=im.norm,
            cmap=im.cmap,
        ),
        cax=cax,
        orientation="vertical",
        ticks=[
            -1.0,
            0.0,
            2.5,
        ],
    )

    cb.outline.set_visible(
        False
    )

    cb.ax.yaxis.set_ticks_position(
        "left"
    )

    cb.ax.tick_params(
        labelsize=4.8,
        length=1.0,
        pad=0.8,
    )

    cax.set_title(
        "z",
        fontsize=4.8,
        pad=1.0,
    )

    fig._figure4_e_v8_done = True


# ============================================================
# Entire new bottom row
#
# IMPORTANT:
# Total figure = 132 mm original + 28 mm extension
#              = 160 mm.
#
# The upper part of this row deliberately occupies unused
# white space in the original 132-mm V3 figure.
# ============================================================

def compact_bottom(
    base,
    fig,
    S,
    group,
    rows,
    genes,
    H,
    Q,
    gene_fc,
    height,
):

    COL = base.COL

    def axmm(
        x,
        y,
        w,
        h,
    ):
        return fig.add_axes([
            x / 180.0,
            y / height,
            w / 180.0,
            h / height,
        ])

    def title(
        x,
        letter,
        text,
    ):

        fig.text(
            (x - 4.0) / 180.0,
            37.6 / height,
            letter,
            fontsize=8.7,
            weight="bold",
            ha="left",
            va="center",
        )

        fig.text(
            x / 180.0,
            37.6 / height,
            text,
            fontsize=6.4,
            ha="left",
            va="center",
        )

    # ========================================================
    # f — two compact violin panels
    # ========================================================

    title(
        7.5,
        "f",
        "β programs",
    )

    groups = [
        "Other beta",
        "R3",
        "R12",
    ]

    lo = (
        float(
            np.floor(
                np.nanmin(S)
            )
        )
        -
        0.15
    )

    hi = (
        float(
            np.ceil(
                np.nanmax(S)
            )
        )
        +
        0.15
    )

    for k, (
        name,
        x,
    ) in enumerate([
        (
            "β identity",
            7.0,
        ),
        (
            "UPR",
            25.0,
        ),
    ]):

        ax = axmm(
            x,
            10.0,
            15.0,
            23.5,
        )

        for j, g in enumerate(
            groups
        ):

            values = S[
                group == g,
                k,
            ]

            violin = ax.violinplot(
                [values],
                positions=[j],
                widths=0.78,
                points=100,
                bw_method=0.25,
                showextrema=False,
            )

            for body in (
                violin["bodies"]
            ):

                body.set_facecolor(
                    COL[g]
                )

                body.set_edgecolor(
                    COL[g]
                )

                body.set_alpha(
                    0.86
                )

                body.set_linewidth(
                    0.30
                )

            q1, median, q3 = np.quantile(
                values,
                [
                    0.25,
                    0.50,
                    0.75,
                ],
            )

            ax.plot(
                [j, j],
                [q1, q3],
                color="#323536",
                lw=0.70,
                zorder=5,
            )

            ax.scatter(
                j,
                median,
                s=4.5,
                c="white",
                edgecolors="#323536",
                linewidths=0.30,
                zorder=6,
            )

        ax.set_xlim(
            -0.55,
            2.55,
        )

        ax.set_ylim(
            lo,
            hi,
        )

        ax.set_xticks(
            [0, 1, 2]
        )

        ax.set_xticklabels(
            [
                "Other β",
                "R3",
                "R12",
            ],
            rotation=42,
            ha="right",
            fontsize=5.0,
        )

        ax.set_title(
            name,
            fontsize=5.9,
            pad=2.5,
        )

        ax.tick_params(
            axis="y",
            labelsize=5.0,
            length=1.8,
            width=0.45,
            pad=1.0,
        )

        ax.tick_params(
            axis="x",
            length=0,
            pad=1.5,
        )

        for side in [
            "top",
            "right",
        ]:
            ax.spines[
                side
            ].set_visible(
                False
            )

        for side in [
            "left",
            "bottom",
        ]:
            ax.spines[
                side
            ].set_color(
                "#74787B"
            )

            ax.spines[
                side
            ].set_linewidth(
                0.45
            )

        if k == 0:

            ax.set_ylabel(
                "z score",
                fontsize=5.4,
                labelpad=1.3,
            )

        else:

            ax.tick_params(
                axis="y",
                labelleft=False,
            )

    # ========================================================
    # g — signed pathway lollipop
    #
    # This fills space much better than a 2-column heatmap.
    # Up = positive / berry.
    # Down = negative / teal.
    # ========================================================

    title(
        51.0,
        "g",
        "Pathways",
    )

    axg = axmm(
        70.0,
        10.0,
        22.5,
        23.5,
    )

    n = len(rows)

    significance = (
        -np.log10(
            np.maximum(
                rows["q"]
                .to_numpy(float),
                1e-300,
            )
        )
    )

    direction = (
        rows["direction"]
        .astype(str)
        .to_numpy()
    )

    signed = np.where(
        direction == "Up",
        significance,
        -significance,
    )

    y = np.arange(
        n
    )

    qmax = max(
        3.0,
        float(
            np.ceil(
                np.max(
                    np.abs(
                        signed
                    )
                )
            )
        ),
    )

    for i, (
        value,
        direct,
    ) in enumerate(
        zip(
            signed,
            direction,
        )
    ):

        color = (
            COL["R12"]
            if direct == "Up"
            else COL["R3"]
        )

        axg.plot(
            [
                0,
                value,
            ],
            [
                i,
                i,
            ],
            color=color,
            lw=1.15,
            alpha=0.90,
        )

        axg.scatter(
            value,
            i,
            s=14,
            c=color,
            linewidths=0,
            zorder=3,
        )

    labels = [
        short_pathway(
            text
        )
        for text
        in rows[
            "display_label"
        ].tolist()
    ]

    axg.set_yticks(
        y
    )

    axg.set_yticklabels(
        labels,
        fontsize=4.85,
    )

    axg.set_ylim(
        n - 0.5,
        -0.5,
    )

    axg.set_xlim(
        -qmax * 1.08,
        qmax * 1.08,
    )

    axg.axvline(
        0,
        color="#B8BCBE",
        lw=0.50,
    )

    axg.tick_params(
        axis="y",
        length=0,
        pad=2,
    )

    axg.tick_params(
        axis="x",
        labelsize=4.8,
        length=1.5,
        pad=1.2,
    )

    axg.xaxis.set_major_locator(
        mpl.ticker.MaxNLocator(
            nbins=4,
        )
    )

    axg.set_xlabel(
        r"signed $-\log_{10}$ FDR",
        fontsize=4.9,
        labelpad=1.4,
    )

    for side in [
        "top",
        "right",
        "left",
    ]:
        axg.spines[
            side
        ].set_visible(
            False
        )

    axg.spines[
        "bottom"
    ].set_color(
        "#7C8082"
    )

    axg.spines[
        "bottom"
    ].set_linewidth(
        0.45
    )

    # Tiny direction guide; no large legend/colorbar.
    axg.text(
        0.01,
        1.015,
        "Down",
        transform=axg.transAxes,
        fontsize=4.6,
        color=COL["R3"],
        ha="left",
        va="bottom",
    )

    axg.text(
        0.99,
        1.015,
        "Up",
        transform=axg.transAxes,
        fontsize=4.6,
        color=COL["R12"],
        ha="right",
        va="bottom",
    )

    # ========================================================
    # h — pathway-linked DE genes
    # Same row order as g.
    # ========================================================

    title(
        99.0,
        "h",
        "Supporting genes",
    )

    cmap = (
        LinearSegmentedColormap
        .from_list(
            "support_fc",
            [
                "#155B80",
                "#278FB1",
                "#83CAD8",
                "#E5EFEB",
                "#FFF0A6",
            ],
        )
    )

    cmap.set_bad(
        "#ECEEEF"
    )

    axh = axmm(
        99.0,
        10.0,
        75.0,
        23.5,
    )

    image = axh.imshow(
        np.ma.masked_invalid(
            H
        ),
        cmap=cmap,
        vmin=-3,
        vmax=3,
        aspect="auto",
        interpolation="nearest",
    )

    axh.set_yticks([])

    axh.set_xticks(
        range(
            len(
                genes
            )
        )
    )

    axh.set_xticklabels(
        genes,
        rotation=68,
        ha="right",
        rotation_mode="anchor",
        fontsize=4.55,
        fontstyle="italic",
    )

    axh.tick_params(
        length=0,
        pad=1.3,
    )

    axh.set_xticks(
        np.arange(
            -0.5,
            len(
                genes
            ),
            1,
        ),
        minor=True,
    )

    axh.set_yticks(
        np.arange(
            -0.5,
            n,
            1,
        ),
        minor=True,
    )

    axh.grid(
        which="minor",
        color="white",
        lw=0.32,
    )

    axh.tick_params(
        which="minor",
        length=0,
    )

    for spine in (
        axh.spines.values()
    ):
        spine.set_visible(
            False
        )


    # Direction strip
    # Draw a real horizontal annotation strip anchored to axh.
    # This avoids the slanted artifact from figure-level lines.
    strip_y = 1.015
    strip_h = 0.028
    n_genes = len(genes)

    for j, fc in enumerate(gene_fc):

        sign = np.sign(fc)

        if sign == 0:
            continue

        color = (
            COL["R12"]
            if sign > 0
            else COL["R3"]
        )

        rect = Rectangle(
            (
                j / n_genes,
                strip_y,
            ),
            1.0 / n_genes,
            strip_h,
            transform=axh.transAxes,
            facecolor=color,
            edgecolor="none",
            clip_on=False,
            zorder=5,
        )

        axh.add_patch(rect)

    # Very slim vertical log2FC scale at far right.
    cax = axmm(
        175.6,
        14.0,
        0.95,
        13.0,
    )

    cb = fig.colorbar(
        image,
        cax=cax,
        orientation="vertical",
        ticks=[
            -3,
            0,
            3,
        ],
        extend="both",
    )

    cb.outline.set_visible(
        False
    )

    cb.ax.yaxis.set_ticks_position(
        "left"
    )

    cb.ax.tick_params(
        labelsize=4.4,
        length=1.0,
        pad=0.7,
    )

    cax.set_title(
        r"$\log_2$FC",
        fontsize=4.4,
        pad=1.2,
    )

    return {
        "layout":
            "compact_v8",

        "figure_height_mm":
            160,

        "bottom_story":
            "state -> pathway -> genes",

        "g_style":
            "signed enrichment lollipop",

        "h_style":
            "pathway-linked DE gene matrix",
    }


# ============================================================
# Main wrapper
# ============================================================


def align_panel_e_to_d(fig):
    """Align panel-e group strip to panel-d colored block strip.

    The heatmap, its legend and the vertical z colorbar move
    together. Width and height remain unchanged.
    """

    if getattr(
        fig,
        "_panel_e_aligned_v84",
        False,
    ):
        return

    fig.canvas.draw()

    # --------------------------------------------------------
    # Locate panel-e heatmap from its marker labels
    # --------------------------------------------------------

    heat = None

    for axis in fig.axes:

        labels = {
            tick.get_text().strip()
            for tick in axis.get_yticklabels()
            if tick.get_text().strip()
        }

        if (
            axis.images
            and
            {"ABCC8", "DDIT3", "EDEM1"} <= labels
        ):
            heat = axis
            break

    # a-c previews and other auxiliary figures do not contain e.
    if heat is None:
        return


    # --------------------------------------------------------
    # Locate panel-d horizontal block strip
    # --------------------------------------------------------

    groups = {}

    for artist in fig.artists:

        if not isinstance(
            artist,
            Line2D,
        ):
            continue

        x = np.asarray(
            artist.get_xdata(),
            dtype=float,
        )

        y = np.asarray(
            artist.get_ydata(),
            dtype=float,
        )

        if (
            len(x) < 2
            or len(y) < 2
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
            or np.ptp(y) > 1e-9
        ):
            continue

        span = float(
            np.ptp(x)
        )

        # d color blocks are several short horizontal segments
        # across the left/middle section of the manuscript.
        if not (
            0.015 <= span <= 0.20
            and 0.02 <= np.min(x)
            and np.max(x) <= 0.76
            and 0.35 <= y[0] <= 0.90
        ):
            continue

        key = round(
            float(y[0]),
            6,
        )

        item = groups.setdefault(
            key,
            {
                "count": 0,
                "span": 0.0,
                "values": [],
            },
        )

        item["count"] += 1
        item["span"] += span
        item["values"].append(
            float(y[0])
        )


    candidates = [
        value
        for value in groups.values()
        if value["count"] >= 4
    ]

    if not candidates:

        raise RuntimeError(
            "Cannot identify panel-d colored block strip"
        )


    target = max(
        candidates,
        key=lambda value: (
            value["count"],
            value["span"],
        ),
    )

    target_y = float(
        np.mean(
            target["values"]
        )
    )


    # --------------------------------------------------------
    # Locate the Other-beta / R3 / R12 strip above e
    # --------------------------------------------------------

    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()

    rectangles = []

    for patch in heat.patches:

        if patch.get_clip_on():
            continue

        bbox = patch.get_window_extent(
            renderer
        )

        lower, upper = inverse.transform([
            [bbox.x0, bbox.y0],
            [bbox.x1, bbox.y1],
        ])

        width = float(
            upper[0] - lower[0]
        )

        height = float(
            upper[1] - lower[1]
        )

        if (
            width > 0.005
            and height < 0.025
        ):
            rectangles.append(
                {
                    "lower": lower,
                    "upper": upper,
                    "center_y":
                        float(
                            (
                                lower[1]
                                +
                                upper[1]
                            )
                            / 2
                        ),
                }
            )


    if not rectangles:

        raise RuntimeError(
            "Cannot identify panel-e group strip"
        )


    heat_top = float(
        heat.get_position().y1
    )

    strip = min(
        rectangles,
        key=lambda item:
            abs(
                item["center_y"]
                -
                heat_top
            ),
    )

    current_y = strip[
        "center_y"
    ]

    delta = (
        target_y
        -
        current_y
    )

    height_mm = (
        fig.get_size_inches()[1]
        *
        25.4
    )

    delta_mm = (
        delta
        *
        height_mm
    )

    if abs(delta_mm) > 10.0:

        raise RuntimeError(
            "Implausible e-panel movement: "
            f"{delta_mm:.3f} mm"
        )


    # --------------------------------------------------------
    # Move e heatmap without changing dimensions
    # --------------------------------------------------------

    old = (
        heat.get_position()
        .frozen()
    )

    heat.set_position([
        old.x0,
        old.y0 + delta,
        old.width,
        old.height,
    ])


    # --------------------------------------------------------
    # Move the left-side vertical z colorbar with e
    # --------------------------------------------------------

    for axis in fig.axes:

        if axis is heat:
            continue

        position = (
            axis.get_position()
            .frozen()
        )

        title = (
            axis.get_title()
            .strip()
            .lower()
        )

        is_zbar = (
            title == "z"
            and position.width < 0.020
            and position.x1 <= old.x0 + 0.015
            and position.y1 > old.y0
            and position.y0 < old.y1
        )

        if is_zbar:

            axis.set_position([
                position.x0,
                position.y0 + delta,
                position.width,
                position.height,
            ])


    # --------------------------------------------------------
    # QA
    # --------------------------------------------------------

    fig.canvas.draw()

    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()

    new_centers = []

    for patch in heat.patches:

        if patch.get_clip_on():
            continue

        bbox = patch.get_window_extent(
            renderer
        )

        lower, upper = inverse.transform([
            [bbox.x0, bbox.y0],
            [bbox.x1, bbox.y1],
        ])

        width = float(
            upper[0] - lower[0]
        )

        height = float(
            upper[1] - lower[1]
        )

        if (
            width > 0.005
            and height < 0.025
        ):
            new_centers.append(
                float(
                    (
                        lower[1]
                        +
                        upper[1]
                    )
                    / 2
                )
            )


    new_y = min(
        new_centers,
        key=lambda value:
            abs(
                value
                -
                target_y
            ),
    )

    residual_mm = (
        (
            new_y
            -
            target_y
        )
        *
        height_mm
    )

    if abs(residual_mm) > 0.25:

        raise RuntimeError(
            "Panel-e alignment residual too large: "
            f"{residual_mm:.3f} mm"
        )


    # Legend must stay separate from the heatmap.
    legend = heat.get_legend()

    if legend is not None:

        legend_box = legend.get_window_extent(
            renderer
        )

        heat_box = heat.get_window_extent(
            renderer
        )

        if legend_box.overlaps(
            heat_box
        ):

            raise RuntimeError(
                "Panel-e legend overlaps the heatmap"
            )


    if heat.get_position().y1 > 0.965:

        raise RuntimeError(
            "Panel e is too close to the top canvas boundary"
        )


    fig._panel_e_aligned_v84 = True

    fig._panel_e_alignment_v84 = {
        "shift_mm":
            float(
                delta_mm
            ),

        "residual_mm":
            float(
                residual_mm
            ),

        "width_unchanged":
            True,

        "height_unchanged":
            True,
    }

    print(
        "[E ALIGN]",
        f"shift={delta_mm:.3f} mm,",
        f"residual={residual_mm:.3f} mm",
        flush=True,
    )



def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--v5-script",
        required=True,
    )

    parser.add_argument(
        "--base",
        required=True,
    )

    parser.add_argument(
        "--analysis",
        required=True,
    )

    parser.add_argument(
        "--out",
        required=True,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
    )

    args = parser.parse_args()

    base = load_module(
        args.v5_script
    )

    # ========================================================
    # Key change:
    # 132 + 28 = 160 mm
    # instead of 132 + 44/57 mm.
    # ========================================================

    base.EXTRA = 30.0

    original_export = (
        base.export
    )

    # ========================================================
    # Bottom row override
    # ========================================================

    base.bottom = (
        lambda
        fig,
        S,
        group,
        rows,
        genes,
        H,
        Q,
        gene_fc,
        height:
        compact_bottom(
            base,
            fig,
            S,
            group,
            rows,
            genes,
            H,
            Q,
            gene_fc,
            height,
        )
    )

    # ========================================================

    # --------------------------------------------------------
    # Runtime panel-letter alignment.
    # This does not depend on source formatting such as
    # title(7.5, "f", ...).
    # --------------------------------------------------------

    _bottom_v83 = base.bottom

    def _bottom_v83_aligned(
        *bottom_args,
        **bottom_kwargs,
    ):
        result = _bottom_v83(
            *bottom_args,
            **bottom_kwargs,
        )

        if bottom_args:
            figure = bottom_args[0]
        else:
            figure = bottom_kwargs.get("fig")

        if figure is not None:
            reference_x = None

            for item in figure.texts:
                if item.get_text().strip() == "d":
                    reference_x = item.get_position()[0]
                    break

            if reference_x is not None:
                for item in figure.texts:
                    if item.get_text().strip() == "f":
                        item.set_x(reference_x)

        return result

    base.bottom = _bottom_v83_aligned


    # Export override
    # ========================================================

    def wrapped_export(
        fig,
        path,
        dpi,
    ):

        name = Path(
            path
        ).name

        # Improve e exactly once,
        # BEFORE expansion.
        improve_panel_e(
            fig
        )
        align_panel_e_to_d(fig)

        if name in {
            "Figure4_Pancreas_AH_v5",
            "Figure4_AE_preserved",
        }:
            # Preserve the exact filenames expected by the
            # V5 internal QA. Rename/copy only AFTER base.main().
            return original_export(
                fig,
                path,
                dpi,
            )

        # The standalone FGH canvas is NOT a manuscript figure.
        # Do not let its artificial short height break the run.
        if (
            name
            ==
            "Figure4_FGH_v5"
        ):

            plt.close(
                fig
            )

            return {
                "standalone_FGH":
                    "skipped; inspect full figure"
            }

        return original_export(
            fig,
            path,
            dpi,
        )

    base.export = (
        wrapped_export
    )

    # Forward to V5 read-only workflow.
    sys.argv = [
        str(
            args.v5_script
        ),
        "--base",
        args.base,
        "--analysis",
        args.analysis,
        "--out",
        args.out,
        "--dpi",
        str(
            args.dpi
        ),
    ]

    base.main()

    # --------------------------------------------------------
    # V5 internal QA has now passed.
    # Copy the validated compact layout to V8 filenames.
    # --------------------------------------------------------

    figure_dir = (
        Path(args.out)
        /
        "figures"
    )

    for extension in [
        "png",
        "pdf",
        "svg",
    ]:
        source = (
            figure_dir
            /
            f"Figure4_Pancreas_AH_v5.{extension}"
        )

        target = (
            figure_dir
            /
            f"Figure4_Pancreas_AH_v82.{extension}"
        )

        if not source.is_file():
            raise FileNotFoundError(
                source
            )

        shutil.copy2(
            source,
            target,
        )

        ae_source = (
            figure_dir
            /
            f"Figure4_AE_preserved.{extension}"
        )

        ae_target = (
            figure_dir
            /
            f"Figure4_AE_v82.{extension}"
        )

        if ae_source.is_file():
            shutil.copy2(
                ae_source,
                ae_target,
            )

    print("")
    print(
        "[FINAL V8]",
        figure_dir
        /
        "Figure4_Pancreas_AH_v82.png",
    )


if __name__ == "__main__":
    main()
