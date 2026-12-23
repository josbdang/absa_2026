"""Figures 1 and 2 of the manuscript: two schematics, drawn with pure matplotlib patches.

Run: .venv/Scripts/python.exe analysis/plotting/make_schematics.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from style import EXPLAINER_COLORS, EXPLAINER_LABELS, apply_style

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
PROJECT_ROOT = ANALYSIS.parent
PDF_DIR = ANALYSIS / "figures" / "pdf"
PNG_DIR = ANALYSIS / "figures" / "png"
MANUSCRIPT_DIR = PROJECT_ROOT / "manuscript" / "figures"

NEUTRAL_EDGE = "#222222"
NEUTRAL_FILL = "#FFFFFF"
BAND_FILL = "#F2F2F2"
CONTROL_COLOR = EXPLAINER_COLORS["random"]

PRINT_WIDTH_IN = 5.1528
TARGET_WIDTH_F0B_IN = 6.48
TARGET_WIDTH_F0_IN = 5.906
HEIGHT_CEILING_IN = 7.0

FS_FLOOR = 7.0
FS_SMALL = 7.0
FS_BODY = 7.1
FS_BODY2 = 7.0
FS_SUBHEAD = 7.6
FS_HEADER = 8.0
FS_TITLE = 9.0


def save_exact(fig, stem: str, w_in: float, h_in: float) -> None:
    """Save at *exactly* (w_in, h_in) inches -- no bbox_inches='tight' crop.
    """
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = PDF_DIR / f"{stem}.pdf"
    png_path = PNG_DIR / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    shutil.copyfile(pdf_path, MANUSCRIPT_DIR / f"{stem}.pdf")
    print(f"wrote {pdf_path} ({w_in:.4f}in x {h_in:.4f}in), {png_path}, "
          f"and copied to {MANUSCRIPT_DIR / (stem + '.pdf')}")


def box(
    ax,
    cx,
    cy,
    w,
    h,
    text,
    fc=NEUTRAL_FILL,
    ec=NEUTRAL_EDGE,
    lw=1.1,
    ls="-",
    hatch=None,
    fontsize=FS_BODY,
    fontweight="normal",
    text_color="black",
    zorder=3,
    linespacing=1.25,
    style="round,pad=0.028,rounding_size=0.05",
):
    b = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle=style,
        linewidth=lw,
        linestyle=ls,
        edgecolor=ec,
        facecolor=fc,
        hatch=hatch,
        zorder=zorder,
    )
    ax.add_patch(b)
    if text:
        ax.text(
            cx,
            cy,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=fontweight,
            color=text_color,
            zorder=zorder + 1,
            linespacing=linespacing,
        )
    return b


def arrow(ax, p0, p1, color="black", lw=1.0, ls="-", rad=0.0, mutation_scale=7.0, zorder=2, shrink=2):
    a = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=shrink,
        shrinkB=shrink,
        zorder=zorder,
    )
    ax.add_patch(a)
    return a


def padlock(ax, cx, cy, size=0.20, locked=True, color="black", lw=1.3, zorder=6):
    """A minimal schematic padlock: closed shackle = sealed, swung-open shackle = opened."""
    body_w, body_h = size, size * 0.72
    ax.add_patch(
        Rectangle(
            (cx - body_w / 2, cy - body_h / 2),
            body_w,
            body_h,
            facecolor=color,
            edgecolor=color,
            zorder=zorder,
        )
    )
    ax.add_patch(Rectangle((cx - 0.05 * size, cy - 0.02 * size), 0.10 * size, 0.16 * size,
                            facecolor="white", edgecolor="none", zorder=zorder + 1))
    if locked:
        ax.add_patch(
            Arc((cx, cy + body_h / 2), size * 0.82, size * 0.95, theta1=0, theta2=180,
                linewidth=lw, color=color, zorder=zorder)
        )
    else:
        ax.add_patch(
            Arc((cx + size * 0.22, cy + body_h / 2 + size * 0.06), size * 0.82, size * 0.95,
                theta1=25, theta2=205, linewidth=lw, color=color, zorder=zorder)
        )


def minus_node(ax, cx, cy, r=0.11, color="black", zorder=6):
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=color, linewidth=1.1,
                         zorder=zorder))
    ax.text(cx, cy, "$-$", ha="center", va="center", fontsize=8, zorder=zorder + 1)


class Cursor:
    """Places elements top-down along y, in inches, so band heights are named once."""

    def __init__(self, top: float):
        self.y = top

    def take(self, h: float) -> float:
        """Reserve height h below the cursor; return the centre y of that band."""
        cy = self.y - h / 2
        self.y -= h
        return cy

    def gap(self, g: float) -> None:
        self.y -= g


def fig1_protocol_overview() -> None:
    apply_style()
    W = PRINT_WIDTH_IN
    H = 5.07
    SCALE = TARGET_WIDTH_F0_IN / W

    fig = plt.figure(figsize=(TARGET_WIDTH_F0_IN, H * SCALE))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    n = 4
    box_w, box_gap = 1.06, 0.12
    total_w = n * box_w + (n - 1) * box_gap
    start = (W - total_w) / 2 + box_w / 2
    round_x = [start + i * (box_w + box_gap) for i in range(n)]
    trainval_x = (round_x[0] + round_x[1]) / 2
    sealed_x = (round_x[2] + round_x[3]) / 2
    corpus_box_w = box_w + box_gap + box_w

    cur = Cursor(H - 0.07)

    title_cy = cur.take(0.42)
    box(ax, W / 2, title_cy, 3.55, 0.42, "EduRABSA release\n(quadruple-annotated reviews)",
        fontsize=FS_TITLE, fontweight="bold")

    cur.gap(0.14)
    padlock_cy = cur.take(0.20)
    cur.gap(0.09)
    row2_h = 0.44
    row2_cy = cur.take(row2_h)

    box(ax, trainval_x, row2_cy, corpus_box_w, row2_h, "Train + Validation (open)",
        fontsize=FS_BODY)
    box(ax, sealed_x, row2_cy, corpus_box_w, row2_h,
        "Held-out test split\n(opened once per stage)",
        fontsize=FS_BODY2, fontweight="bold", lw=1.6, hatch="//")
    padlock_x = sealed_x + corpus_box_w / 2 - 0.28
    padlock(ax, padlock_x, padlock_cy, size=0.20, locked=True)

    arrow(ax, (W / 2, title_cy - 0.21), (trainval_x, row2_cy + row2_h / 2), rad=-0.12)
    arrow(ax, (W / 2, title_cy - 0.21), (sealed_x - 0.15, row2_cy + row2_h / 2), rad=0.10)
    ax.text(0.09, title_cy, "corpus", fontsize=FS_SMALL, style="italic", rotation=90,
            va="center", ha="center")

    cur.gap(0.12)
    bus_y = cur.y
    ax.plot([round_x[0], sealed_x], [bus_y, bus_y], color=NEUTRAL_EDGE, lw=1.0,
            ls=(0, (3, 2)), zorder=2)
    arrow(ax, (sealed_x, row2_cy - row2_h / 2), (sealed_x, bus_y), color=NEUTRAL_EDGE,
          lw=1.0, ls=(0, (3, 2)), mutation_scale=1)
    ax.text(trainval_x, bus_y - 0.11, "test-split openings", fontsize=FS_SMALL, style="italic",
            va="center", ha="center")

    cur.gap(0.24)
    seal_mark_cy = cur.take(0.18)
    for x in round_x[:3]:
        ax.plot([x, x], [bus_y, seal_mark_cy + 0.09], color=NEUTRAL_EDGE, lw=1.0,
                ls=(0, (3, 2)), zorder=2)
        padlock(ax, x, seal_mark_cy, size=0.18, locked=False)

    cur.gap(0.08)

    round_headers = ["Encoder\ncomparison", "Explanation\naudit", "Generalisation\nstage",
                      "External\nreplication"]
    round_bodies = [
        "encoder $\\times$ loss\n$\\rightarrow$ frozen checkpoint",
        "explainer arms\n$\\rightarrow$ faithfulness\n& agreement",
        "strata, data,\nLLM, ordering\n$\\rightarrow$ generalisation",
        "OATS corpus,\nsame protocol\n$\\rightarrow$ replication",
    ]
    round_h = 0.92
    round_cy = cur.take(round_h)
    for x, header, bodytext in zip(round_x, round_headers, round_bodies):
        box(ax, x, round_cy, box_w, round_h, "")
        ax.text(x, round_cy + round_h / 2 - 0.19, header, ha="center", va="center",
                fontsize=FS_HEADER, fontweight="bold", zorder=4, linespacing=1.15)
        ax.text(x, round_cy - 0.16, bodytext, ha="center", va="center", fontsize=FS_BODY2,
                zorder=4, linespacing=1.30)

    for x0, x1 in zip(round_x[:-1], round_x[1:]):
        arrow(ax, (x0 + box_w / 2, round_cy), (x1 - box_w / 2, round_cy), lw=1.0)

    ax.text(0.09, round_cy, "study\nstages", fontsize=FS_SMALL, style="italic",
            rotation=90, va="center", ha="center")

    oats_x = round_x[3]
    oats_padlock_cy = round_cy + round_h / 2 + 0.17
    ax.plot([oats_x, oats_x], [round_cy + round_h / 2, oats_padlock_cy - 0.09],
            color=NEUTRAL_EDGE, lw=1.0, zorder=2)
    padlock(ax, oats_x, oats_padlock_cy, size=0.18, locked=False)
    ax.text(oats_x + 0.20, oats_padlock_cy, "own test split", fontsize=FS_SMALL, style="italic",
            ha="left", va="center", color="#444444")

    cur.gap(0.30)
    chain_h = 0.40
    chain_cy = cur.take(chain_h)
    chain_texts = ["Pre-specified\nprediction", "Confirmatory\nanalysis", "Adjudication\nrule",
                   "Scoped\nverdict"]
    for x, text in zip(round_x, chain_texts):
        box(ax, x, chain_cy, box_w, chain_h, text, fontsize=FS_BODY)
    for x0, x1 in zip(round_x[:-1], round_x[1:]):
        arrow(ax, (x0 + box_w / 2, chain_cy), (x1 - box_w / 2, chain_cy), lw=1.0)

    for x in round_x:
        arrow(ax, (x, round_cy - round_h / 2), (round_x[0], chain_cy + chain_h / 2 + 0.05),
              lw=0.7, color="#777777", ls=(0, (2, 2)), rad=0.0, mutation_scale=5.0)
    ax.text(0.09, chain_cy, "prediction →\nverdict", fontsize=FS_SMALL, style="italic",
            rotation=90, va="center", ha="center")

    cur.gap(0.14)
    verdict_h = 0.40
    verdict_cy = cur.take(verdict_h)
    arrow(ax, (round_x[3], chain_cy - chain_h / 2), (round_x[3], verdict_cy + verdict_h / 2),
          lw=1.0)
    verdict_words = ("confirmed · refuted-as-specified · equivalent ·\n"
                      "inert-in-regime · inconclusive · partial")
    box(ax, W / 2, verdict_cy, total_w, verdict_h, verdict_words, fc=BAND_FILL,
        fontsize=FS_SMALL)

    cur.gap(0.18)
    legend_x0 = round_x[0] - box_w / 2
    legend_rows = [
        (None, "held-out test split"),
        ("padlock_open", "a test split opens (EduRABSA and OATS are separate splits)"),
        ("grey_dash", "a stage's pre-specified predictions enter adjudication"),
    ]
    for kind, label in legend_rows:
        row_cy = cur.take(0.24)
        if kind is None:
            ax.add_patch(Rectangle((legend_x0, row_cy - 0.09), 0.20, 0.18, facecolor="white",
                                    edgecolor=NEUTRAL_EDGE, hatch="//", lw=1.2))
        elif kind == "padlock_open":
            padlock(ax, legend_x0 + 0.10, row_cy, size=0.16, locked=False)
        elif kind == "grey_dash":
            ax.plot([legend_x0, legend_x0 + 0.24], [row_cy, row_cy], color="#777777", lw=0.9,
                    ls=(0, (2, 2)))
        ax.text(legend_x0 + 0.34, row_cy, label, fontsize=FS_SMALL, va="center", ha="left")

    content_bottom = cur.y
    print(f"fig1 content_bottom = {content_bottom:.4f}in (H={H}in, reference frame)")
    assert content_bottom >= -0.02, f"Figure 1 content overflowed the canvas by {-content_bottom:.3f}in"
    printed_h = H * SCALE
    assert printed_h <= HEIGHT_CEILING_IN, (
        f"Figure 1 printed height {printed_h:.3f}in exceeds the {HEIGHT_CEILING_IN}in ceiling"
    )

    save_exact(fig, "f0_protocol_overview", TARGET_WIDTH_F0_IN, printed_h)
    plt.close(fig)


def tint(hex_color: str, white_frac: float = 0.80) -> str:
    """Blend hex_color toward white by white_frac (0 = unchanged, 1 = white).
    """
    import matplotlib.colors as mcolors

    r, g, b = mcolors.to_rgb(hex_color)
    r = r + (1 - r) * white_frac
    g = g + (1 - g) * white_frac
    b = b + (1 - b) * white_frac
    return mcolors.to_hex((r, g, b))


def hline(ax, y, x0, x1, color="#444444", lw=0.8, ls="-", zorder=2):
    """A plain (arrowless) horizontal connector segment -- a bus bar, not a box edge."""
    ax.plot([x0, x1], [y, y], color=color, lw=lw, ls=ls, zorder=zorder, solid_capstyle="projecting")


def vline(ax, x, y0, y1, color="#444444", lw=0.8, ls="-", zorder=2):
    """A plain (arrowless) vertical connector segment -- a bus bar, not a box edge."""
    ax.plot([x, x], [y0, y1], color=color, lw=lw, ls=ls, zorder=zorder, solid_capstyle="projecting")


def fig2_measurement_instrument() -> None:
    apply_style()
    W = TARGET_WIDTH_F0B_IN
    FS_PILL = 8.5
    FS_BODY = 8.5
    FS_HDR = 9.0
    FS_FINAL = 9.0
    LINE_COLOR = "#444444"
    LW_CONN = 0.8
    H = 5.26

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    PAD = 0.028
    PPAD = 0.02
    n = 3
    pill_w, pill_h, pill_gap = 1.34, 0.32, 0.14
    total_pills_w = n * pill_w + (n - 1) * pill_gap
    p_start = (W - total_pills_w) / 2 + pill_w / 2
    src_order = ["shap", "lime", "ig"]
    pill_x = {k: p_start + i * (pill_w + pill_gap) for i, k in enumerate(src_order)}

    lane_faith_x = W / 2 - 1.70
    lane_plaus_x = W / 2 + 1.70
    lane_w = 2.70
    pill_style = "round,pad=0.02,rounding_size=0.16"

    cur = Cursor(H - 0.08)

    pill_cy = cur.take(pill_h)
    for key in src_order:
        is_ctrl = key == "random"
        c = EXPLAINER_COLORS[key]
        box(ax, pill_x[key], pill_cy, pill_w, pill_h, EXPLAINER_LABELS[key],
            fc=tint(c, 0.85 if is_ctrl else 0.78), ec=c, lw=1.2,
            ls="--" if is_ctrl else "-", fontsize=FS_PILL, fontweight="bold",
            text_color="black", style=pill_style)

    pill_bottom = pill_cy - pill_h / 2 - PPAD
    cur.gap(0.08)
    bus1_y = cur.y
    for key in src_order:
        vline(ax, pill_x[key], pill_bottom, bus1_y, color=LINE_COLOR, lw=LW_CONN)
    hline(ax, bus1_y, pill_x[src_order[0]], pill_x[src_order[-1]], color=LINE_COLOR, lw=LW_CONN)

    cur.gap(0.12)
    merge_h = 0.40
    merge_cy = cur.take(merge_h)
    arrow(ax, (W / 2, bus1_y), (W / 2, merge_cy + merge_h / 2 + PAD), color=LINE_COLOR, lw=LW_CONN,
          mutation_scale=6.5, shrink=0)
    box(ax, W / 2, merge_cy, 4.05, merge_h,
        "Attribution vector → signed,\ndescending ranking of words", fontsize=FS_BODY)

    merge_bottom = merge_cy - merge_h / 2 - PAD
    cur.gap(0.08)
    header_h = 0.24
    header_cy = cur.take(header_h)
    cur.gap(0.08)
    bus2_y = cur.y
    vline(ax, W / 2, merge_bottom, bus2_y, color=LINE_COLOR, lw=LW_CONN)
    hline(ax, bus2_y, lane_faith_x, lane_plaus_x, color=LINE_COLOR, lw=LW_CONN)

    ax.text(lane_faith_x, header_cy, "Faithfulness (erasure)", fontsize=FS_HDR,
            fontweight="bold", style="italic", ha="center", va="center", color="black")
    ax.text(lane_plaus_x, header_cy, "Agreement with the annotated span", fontsize=FS_HDR,
            fontweight="bold", style="italic", ha="center", va="center", color="black")

    LANE_GAP = 0.20
    cur.gap(LANE_GAP)
    row1_top = cur.y
    row_h = 0.36
    row1_cy = cur.take(row_h)
    arrow(ax, (lane_faith_x, bus2_y), (lane_faith_x, row1_top + PAD), color=LINE_COLOR, lw=LW_CONN,
          mutation_scale=6.5, shrink=0)
    arrow(ax, (lane_plaus_x, bus2_y), (lane_plaus_x, row1_top + PAD), color=LINE_COLOR, lw=LW_CONN,
          mutation_scale=6.5, shrink=0)
    box(ax, lane_faith_x, row1_cy, lane_w, row_h, "Top-$k$\neligible words",
        fontsize=FS_BODY)

    cur.gap(LANE_GAP)
    row2_h = 0.38
    row2_cy = cur.take(row2_h)
    arrow(ax, (lane_faith_x, row1_cy - row_h / 2 - PAD), (lane_faith_x, row2_cy + row2_h / 2 + PAD),
          color=LINE_COLOR, lw=LW_CONN, mutation_scale=6.5, shrink=0)
    box(ax, lane_faith_x, row2_cy, lane_w, row2_h,
        "Erase top-$k$ by hard mask,\ndeletion or soft mask", fontsize=FS_BODY)

    cur.gap(LANE_GAP)
    row3_cy = cur.take(row_h)
    arrow(ax, (lane_faith_x, row2_cy - row2_h / 2 - PAD), (lane_faith_x, row3_cy + row_h / 2 + PAD),
          color=LINE_COLOR, lw=LW_CONN, mutation_scale=6.5, shrink=0)
    box(ax, lane_faith_x, row3_cy, lane_w, row_h,
        "Re-score the predicted\nclass probability", fontsize=FS_BODY)

    cur.gap(LANE_GAP)
    row4_h = 0.38
    row4_cy = cur.take(row4_h)
    arrow(ax, (lane_faith_x, row3_cy - row_h / 2 - PAD), (lane_faith_x, row4_cy + row4_h / 2 + PAD),
          color=LINE_COLOR, lw=LW_CONN, mutation_scale=6.5, shrink=0)
    box(ax, lane_faith_x, row4_cy, lane_w, row4_h,
        "Comprehensiveness,\nsufficiency, AOPC", fontsize=FS_BODY)

    cur.gap(LANE_GAP)
    row5_h = 0.52
    row5_cy = cur.take(row5_h)
    arrow(ax, (lane_faith_x, row4_cy - row4_h / 2 - PAD), (lane_faith_x, row5_cy + row5_h / 2 + PAD),
          color=LINE_COLOR, lw=LW_CONN, mutation_scale=6.5, shrink=0)
    arrow(ax, (lane_plaus_x, row4_cy - row4_h / 2 - PAD), (lane_plaus_x, row5_cy + row5_h / 2 + PAD),
          color=LINE_COLOR, lw=LW_CONN, mutation_scale=6.5, shrink=0)
    box(ax, lane_faith_x, row5_cy, lane_w, row5_h,
        "minus the model's random-\nerasure reference", fontsize=FS_BODY, fc=BAND_FILL)
    box(ax, lane_plaus_x, row5_cy, lane_w, row5_h,
        "minus the exact chance level g/n;\nheadroom-normalised $\\kappa$",
        fontsize=FS_BODY, fc=BAND_FILL)
    lanes_bottom = row5_cy - row5_h / 2 - PAD

    rowp1_cy = row1_cy
    box(ax, lane_plaus_x, rowp1_cy, lane_w, row_h, "Top-$k$ words\n($k$ = span length)",
        fontsize=FS_BODY)

    rowp2_h = row4_h
    rowp2_cy = row4_cy
    arrow(ax, (lane_plaus_x, rowp1_cy - row_h / 2 - PAD), (lane_plaus_x, rowp2_cy + rowp2_h / 2 + PAD),
          color=LINE_COLOR, lw=LW_CONN, mutation_scale=6.5, shrink=0)
    box(ax, lane_plaus_x, rowp2_cy, lane_w, rowp2_h,
        "Token-F₁ against the\nannotated span", fontsize=FS_BODY)

    cur.gap(0.10)
    bus3_y = cur.y
    vline(ax, lane_faith_x, lanes_bottom, bus3_y, color=LINE_COLOR, lw=LW_CONN)
    vline(ax, lane_plaus_x, lanes_bottom, bus3_y, color=LINE_COLOR, lw=LW_CONN)
    hline(ax, bus3_y, lane_faith_x, lane_plaus_x, color=LINE_COLOR, lw=LW_CONN)

    contrast_cy = None
    contrast_h = 0
    cur.gap(0.16)
    final_h = 0.44
    final_top = cur.y
    final_cy = cur.take(final_h)
    arrow(ax, (W / 2, bus3_y), (W / 2, final_top + 0.03), color=LINE_COLOR,
          lw=LW_CONN, mutation_scale=6.5, shrink=0)
    box(ax, W / 2, final_cy, 4.75, final_h,
        "Reported: margin over each reference,\nwith review-clustered intervals",
        fc=BAND_FILL, ec="#555555", lw=1.0, fontsize=FS_FINAL, fontweight="bold",
        style="round,pad=0.03,rounding_size=0.06")

    cur.gap(0.10)
    content_bottom = cur.y
    print(f"fig2 content_bottom = {content_bottom:.4f}in (H={H}in)")
    assert content_bottom >= -0.05, f"Figure 2 content overflowed the canvas by {-content_bottom:.3f}in"
    assert H <= HEIGHT_CEILING_IN, f"Figure 2 height {H}in exceeds the {HEIGHT_CEILING_IN}in ceiling"

    save_exact(fig, "f0b_measurement_instrument", W, H)
    plt.close(fig)


def main() -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    fig1_protocol_overview()
    fig2_measurement_instrument()


if __name__ == "__main__":
    main()
