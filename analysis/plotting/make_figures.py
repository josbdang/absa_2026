"""Run: .venv/Scripts/python.exe analysis/plotting/make_figures.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from style import (
    EXPLAINER_COLORS,
    EXPLAINER_LABELS,
    FLOOR_COLORS,
    FLOOR_LABELS,
    LOSS_COLORS,
    LOSS_LABELS,
    MODEL_COLORS,
    MODEL_LABELS,
    RANDOM_CONTROL_COLOR,
    apply_style,
    savefig,
)

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
PROJECT_ROOT = ANALYSIS.parent
TABLES = ANALYSIS / "tables"
PDF_DIR = ANALYSIS / "figures" / "pdf"
PNG_DIR = ANALYSIS / "figures" / "png"
MANUSCRIPT_DIR = PROJECT_ROOT / "manuscript" / "figures"

EXPLAINERS = ["shap", "lime", "ig"]


def T(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)


def save(fig, stem: str) -> None:
    savefig(fig, stem, PDF_DIR, PNG_DIR, MANUSCRIPT_DIR)


def pick(df: pd.DataFrame, **criteria) -> pd.Series:
    """Return the single row of df matching all column==value criteria.

    Raises ValueError if the match count is not exactly one.
    """
    mask = pd.Series(True, index=df.index)
    for col, val in criteria.items():
        mask &= df[col] == val
    sub = df[mask]
    if len(sub) != 1:
        ident_col = "arm" if "arm" in sub.columns else ("sub_label" if "sub_label" in sub.columns else None)
        idents = sub[ident_col].tolist() if ident_col is not None else sub.index.tolist()
        raise ValueError(f"pick({criteria}) matched {len(sub)} rows, expected exactly 1: {idents}")
    return sub.iloc[0]


def uidx(df: pd.DataFrame, keys: str | Iterable[str]) -> pd.DataFrame:
    """set_index(keys), asserting the resulting index has no duplicate labels.

    A duplicate label would make a later `.loc[key]` return a DataFrame instead of a
    Series and silently propagate an ambiguous selection downstream.
    """
    out = df.set_index(keys)
    if not out.index.is_unique:
        dupes = sorted(set(out.index[out.index.duplicated(keep=False)].tolist()))
        raise ValueError(f"uidx(keys={keys!r}) index not unique -- duplicate keys: {dupes}")
    return out


def only_row(df: pd.DataFrame, name: str = "") -> pd.Series:
    """Return the single row of a table expected to contain exactly one row."""
    if len(df) != 1:
        raise ValueError(f"only_row({name!r}) expected exactly 1 row, got {len(df)}")
    return df.iloc[0]


def fig1_encoder_benchmark() -> None:
    df = T("02_headline_benchmark.csv")

    def parse_loss(arm: str) -> str | None:
        if arm.endswith("__threshold"):
            return "threshold"
        if "_wce_" in arm:
            return "wce"
        if "_focal_g2_" in arm:
            return "focal"
        if "_ce_" in arm:
            return "ce"
        return None

    def parse_encoder(arm: str) -> str | None:
        for enc in MODEL_COLORS:
            if arm.startswith(enc):
                return enc
        return None

    asc_grid = df[(df["data_variant"] == "asc") & (df["aspect_input"] == "aspect")].copy()
    asc_grid["loss"] = asc_grid["arm"].map(parse_loss)
    asc_grid["encoder"] = asc_grid["arm"].map(parse_encoder)

    floor_rows = df[df["arm"].isin(FLOOR_COLORS.keys())]
    doclevel_overall = pick(df, data_variant="doclevel_overall")
    doclevel_blind = pick(df, arm="roberta-base_ce_text_pair_doclevel")
    encoder_order = ["distilbert-base-uncased", "bert-base-uncased", "roberta-base", "deberta-v3-base"]
    loss_order = ["ce", "wce", "focal", "threshold"]

    rows = []
    y = 0.0
    for arm in ["majority", "vader", "svm_tfidf"]:
        r = pick(floor_rows, arm=arm)
        rows.append(dict(y=y, label=FLOOR_LABELS[arm], label_color="#333333",
                          value=r.test_macro_f1_mean, std=r.test_macro_f1_std,
                          marker_color=FLOOR_COLORS[arm], marker="D", group="floor"))
        y += 1.0
    y += 0.8

    for enc in encoder_order:
        for loss in loss_order:
            r = pick(asc_grid, encoder=enc, loss=loss)
            rows.append(dict(
                y=y, label=f"{MODEL_LABELS[enc]} -- {LOSS_LABELS[loss]}", label_color=MODEL_COLORS[enc],
                value=r.test_macro_f1_mean, std=r.test_macro_f1_std,
                marker_color=LOSS_COLORS[loss], marker=("s" if loss == "threshold" else "o"), group="asc",
            ))
            y += 1.0
        y += 0.5

    y += 0.5
    r = doclevel_blind
    rows.append(dict(y=y, label=f"{MODEL_LABELS['roberta-base']} -- aspect withheld (same aspect sentiment task)",
                      label_color=MODEL_COLORS["roberta-base"], value=r.test_macro_f1_mean, std=r.test_macro_f1_std,
                      marker_color=LOSS_COLORS["ce"], marker="v", group="doclevel_asc"))
    y += 1.3
    break_y = y - 0.65
    r = doclevel_overall
    rows.append(dict(y=y, label=f"{MODEL_LABELS['roberta-base']} -- review-level overall sentiment\n(a different, easier task)",
                      label_color=MODEL_COLORS["roberta-base"], value=r.test_macro_f1_mean, std=r.test_macro_f1_std,
                      marker_color=LOSS_COLORS["ce"], marker="*", group="doclevel_overall"))

    fig, ax = plt.subplots(figsize=(6.2363, 8.6))
    for row in rows:
        ax.errorbar(row["value"], row["y"], xerr=row["std"], fmt=row["marker"],
                    color=row["marker_color"], markersize=(10 if row["marker"] == "*" else
                                                            (7 if row["marker"] == "v" else 6)),
                    markeredgecolor="black", markeredgewidth=0.4,
                    ecolor="black", elinewidth=0.8, capsize=2.5, zorder=3)

    ax.axhline(break_y, color="black", linestyle="--", linewidth=0.9, zorder=1)

    ax.set_yticks([r["y"] for r in rows])
    ax.set_yticklabels([r["label"] for r in rows])
    for tick, row in zip(ax.get_yticklabels(), rows):
        tick.set_color(row["label_color"])
        tick.set_fontsize(9.0)
    ax.set_xlabel("Test macro-F1 (mean $\\pm$ 1 sd across 5 seeds)")
    ax.set_xlim(0.15, 0.90)
    ax.invert_yaxis()

    loss_handles = [plt.Line2D([0], [0], marker="o", linestyle="", color=LOSS_COLORS[l],
                                markeredgecolor="black", markeredgewidth=0.4, label=LOSS_LABELS[l])
                     for l in loss_order]
    marker_handles = [
        plt.Line2D([0], [0], marker="D", linestyle="", color="#7F7F7F", markeredgecolor="black",
                   markeredgewidth=0.4, label="Floor (non-neural)"),
        plt.Line2D([0], [0], marker="v", linestyle="", color=LOSS_COLORS["ce"], markeredgecolor="black",
                   markeredgewidth=0.4, label="Aspect withheld"),
        plt.Line2D([0], [0], marker="*", linestyle="", color=LOSS_COLORS["ce"], markeredgecolor="black",
                   markeredgewidth=0.4, markersize=11, label="Review-level task (different question)"),
    ]
    leg1 = ax.legend(handles=loss_handles, loc="upper center", title="Colour = loss / rule",
                      frameon=False, fontsize=9.0, title_fontsize=9.0, ncol=2,
                      bbox_to_anchor=(0.5, -0.045))
    ax.add_artist(leg1)
    ax.legend(handles=marker_handles, loc="upper center", title="Marker = arm kind",
              frameon=False, fontsize=9.0, title_fontsize=9.0, ncol=1,
              bbox_to_anchor=(0.5, -0.155))

    fig.tight_layout()
    save(fig, "f1_encoder_benchmark")
    plt.close(fig)


def fig2_neutral_bottleneck() -> None:
    df = T("02_headline_benchmark.csv")
    encoder_order = ["bert-base-uncased", "roberta-base", "deberta-v3-base", "distilbert-base-uncased"]
    classes = [("test_f1_pos_mean", "test_f1_pos_std", "Positive"),
               ("test_f1_neg_mean", "test_f1_neg_std", "Negative"),
               ("test_f1_neutral_mean", "test_f1_neutral_std", "Neutral")]

    fig, ax = plt.subplots(figsize=(6.02, 3.6))
    n_enc = len(encoder_order)
    n_cls = len(classes)
    width = 0.24
    x = np.arange(n_cls)
    for i, enc in enumerate(encoder_order):
        r = pick(df, arm=f"{enc}_wce_text_pair")
        means = [r[c[0]] for c in classes]
        stds = [r[c[1]] for c in classes]
        offset = (i - (n_enc - 1) / 2) * width
        ax.bar(x + offset, means, width=width, yerr=stds, capsize=2.5,
               color=MODEL_COLORS[enc], edgecolor="black", linewidth=0.4,
               label=MODEL_LABELS[enc], error_kw=dict(elinewidth=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in classes])
    ax.set_ylabel("Test per-class F1 (best loss = weighted CE)")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout()
    save(fig, "f2_neutral_bottleneck")
    plt.close(fig)


def _explainer_points(df: pd.DataFrame, contrast: str, stratum: str | None = None) -> pd.DataFrame:
    sub = df[df["contrast"] == contrast]
    if stratum is not None:
        sub = sub[sub["stratum"] == stratum]
    return uidx(sub, "sub_label").loc[EXPLAINERS]


def fig3_faithfulness_over_random() -> None:
    ctrl = T("21_random_control_separation.csv")
    suff = T("23_sufficiency_vs_random.csv")
    soft = T("24_soft_masking_vs_random.csv")

    comp = _explainer_points(ctrl, "F1", "explicit")
    suf = _explainer_points(suff, "F1s", "explicit")
    sof = _explainer_points(soft, "F1soft", "explicit")

    panels = [
        ("(a)", comp, False, "Comprehensiveness $-$ random"),
        ("(b)", suf, True, "$-$(sufficiency $-$ random)"),
        ("(c)", sof, False, "Soft comprehensiveness $-$ random"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(5.7277, 2.9), sharey=True)
    for ax, (label, tab, flip, xlab) in zip(axes, panels):
        ypos = np.arange(len(EXPLAINERS))
        for i, exp in enumerate(EXPLAINERS):
            r = tab.loc[exp]
            point = -r.point if flip else r.point
            lo = -r.ci_hi if flip else r.ci_lo
            hi = -r.ci_lo if flip else r.ci_hi
            ax.errorbar(point, i, xerr=[[point - lo], [hi - point]], fmt="o",
                        color=EXPLAINER_COLORS[exp], markeredgecolor="black", markeredgewidth=0.4,
                        ecolor="black", elinewidth=1.0, capsize=3, markersize=6, zorder=3)
        ax.axvline(0, color=RANDOM_CONTROL_COLOR, linestyle="--", linewidth=1.2, zorder=1,
                   label="Random control (= 0)")
        ax.set_yticks(ypos)
        ax.set_yticklabels([EXPLAINER_LABELS[e] for e in EXPLAINERS])
        ax.set_title(label, loc="left", fontsize=9.5)
        ax.set_xlabel(xlab, fontsize=9.0)
        if flip:
            ax.text(0.02, 0.98, "higher =\nmore sufficient\nthan random", transform=ax.transAxes,
                    fontsize=9.0, style="italic", ha="left", va="top")
        ax.invert_yaxis()
        ax.margins(y=0.35)

    axes[-1].legend(frameon=False, fontsize=9.0, loc="lower right")
    fig.tight_layout()
    save(fig, "f3_faithfulness_over_random")
    plt.close(fig)


def fig4_control_figure() -> None:
    t = T("108_exact_chance_agreement.csv")
    t = t[(t["footing"] == "aspect_excluded") & (t["method"].isin(["shap", "lime", "ig500"]))]
    key = {"shap": "shap", "lime": "lime", "ig500": "ig"}
    methods = ["shap", "lime", "ig500"]
    strata = ["explicit", "implicit"]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.48, 3.30))
    x = np.arange(len(strata))
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        col = EXPLAINER_COLORS[key[m]]
        off = (i - 1) * width
        fs = [pick(t, method=m, stratum=st).mean_F for st in strata]
        axa.bar(x + off, fs, width=width, color=col, edgecolor="black", linewidth=0.4,
                label=EXPLAINER_LABELS[key[m]])
        rows = [pick(t, method=m, stratum=st) for st in strata]
        ks = [r.kappa_exact for r in rows]
        lo = [r.kappa_exact - r.ci_lo for r in rows]
        hi = [r.ci_hi - r.kappa_exact for r in rows]
        axb.errorbar(x + off, ks, yerr=[lo, hi], fmt="o", color=col, markeredgecolor="black",
                     markeredgewidth=0.4, ecolor="black", elinewidth=1.0, capsize=3, markersize=6.5,
                     zorder=3, label=EXPLAINER_LABELS[key[m]])
    for j, st in enumerate(strata):
        ch = t[t.stratum == st].mean_exact_chance
        assert ch.max() - ch.min() < 1e-9, st
        axa.hlines(ch.iloc[0], j - 0.4, j + 0.4, color="black", linestyle="--", linewidth=1.3, zorder=4,
                   label="Exact chance level" if j == 0 else None)
    axa.set_xticks(x)
    axa.set_xticklabels(["Explicit aspect", "Implicit aspect"])
    axa.set_ylabel("Token-F1 at gold length")
    axa.set_title("(a)", loc="left", fontsize=9.5)
    axa.set_ylim(0, 0.52)
    axa.legend(frameon=False, fontsize=9.0, loc="upper left")
    axb.axhline(0, color="black", linewidth=0.6, zorder=1)
    axb.set_xticks(x)
    axb.set_xticklabels(["Explicit aspect", "Implicit aspect"])
    axb.set_ylabel(r"Headroom-normalised excess, $\kappa$")
    axb.set_title("(b)", loc="left", fontsize=9.5)
    axb.set_xlim(-0.6, 1.6)
    axb.legend(frameon=False, fontsize=9.0, loc="upper right")
    fig.tight_layout()
    save(fig, "f4_control_figure")
    plt.close(fig)


def fig5_faithfulness_vs_plausibility() -> None:
    from matplotlib.lines import Line2D
    t71 = T("71_implicit_and_spearman.csv")
    t71 = t71[(t71.family == "C1_spearman") & (t71.variant == "instance_level")
              & (t71.stratum == "explicit")]
    t109 = T("109_ig500_spearman.csv")
    t109 = t109[(t109.family == "C1_spearman") & (t109.variant == "instance_level")
                & (t109.stratum == "explicit") & (t109.explainer == "ig")]
    t71 = pd.concat([t71[t71.explainer != "ig"], t109[t71.columns.intersection(t109.columns)]], ignore_index=True)

    fig, ax = plt.subplots(figsize=(6.48, 3.0))
    variants = [("full", "o", 0.17, "All instances"), ("unique_input", "D", -0.17, "Unique inputs")]
    for i, exp in enumerate(EXPLAINERS):
        for ref, mk, dy, _ in variants:
            r = pick(t71, explainer=exp, ref_set=ref)
            filled = ref == "full"
            ax.errorbar(r.point, i + dy, xerr=[[r.point - r.ci_lo], [r.ci_hi - r.point]], fmt=mk,
                        color=EXPLAINER_COLORS[exp], markerfacecolor=EXPLAINER_COLORS[exp] if filled else "white",
                        markeredgecolor=EXPLAINER_COLORS[exp] if not filled else "black",
                        markeredgewidth=1.4 if not filled else 0.5,
                        ecolor="black", elinewidth=1.0, capsize=3, markersize=7, zorder=3)
    ax.axvline(0.5, color="black", linestyle="--", linewidth=1.0, zorder=1)
    ax.text(0.495, 2.62, "$\\rho$ = 0.5", ha="right", va="bottom", fontsize=9.0)
    ax.set_yticks(range(len(EXPLAINERS)))
    ax.set_yticklabels([EXPLAINER_LABELS[e] for e in EXPLAINERS])
    ax.set_xlabel("Instance-level Spearman $\\rho$ (span agreement vs. faithfulness)")
    ax.invert_yaxis()
    ax.set_ylim(2.95, -0.55)
    ax.set_xlim(0, 0.6)
    handles = [Line2D([], [], marker=mk, linestyle="none", markersize=7, color="0.35",
                      markerfacecolor="0.35" if ref == "full" else "white", markeredgewidth=1.4 if ref != "full" else 0.5,
                      markeredgecolor="0.35" if ref != "full" else "black", label=lab)
               for ref, mk, _, lab in variants]
    ax.legend(handles=handles, frameon=False, fontsize=9.0, loc="lower left")

    fig.tight_layout()
    save(fig, "f5_faithfulness_vs_plausibility")
    plt.close(fig)


def fig6_operator_robustness() -> None:
    o1 = T("35_operator_robustness_delete.csv")
    f2_mask = uidx(T("25_pairwise_comprehensiveness.csv"), "sub_label")
    o1i = uidx(o1, "sub_label")

    pairs = ["shap-lime", "shap-ig", "lime-ig"]
    pair_colors = {"shap-lime": "#7570B3", "shap-ig": "#D95F02", "lime-ig": "#1B9E77"}
    rank_mask = {"lime": 1, "shap": 2, "ig": 3}
    rank_delete = {"lime": 1, "shap": 2, "ig": 3}

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(5.855, 3.4))

    for exp in EXPLAINERS:
        axa.plot([0, 1], [rank_mask[exp], rank_delete[exp]], marker="o", markersize=8,
                 color=EXPLAINER_COLORS[exp], markeredgecolor="black", markeredgewidth=0.5,
                 linewidth=2.2, label=EXPLAINER_LABELS[exp])
    axa.set_xticks([0, 1])
    axa.set_xticklabels(["Mask", "Delete"])
    axa.set_yticks([1, 2, 3])
    axa.set_yticklabels(["1 (highest)", "2", "3 (lowest)"])
    axa.set_ylabel("Rank by comprehensiveness")
    axa.set_title("(a)", loc="left", fontsize=9.5)
    axa.set_xlim(-0.25, 1.25)
    axa.invert_yaxis()
    axa.legend(frameon=False, fontsize=9.0, loc="lower right")

    for pr in pairs:
        m = f2_mask.loc[pr]
        d = o1i.loc[pr]
        axb.errorbar(0, m.point, yerr=[[m.point - m.ci_lo], [m.ci_hi - m.point]], fmt="o",
                     color=pair_colors[pr], markeredgecolor="black", markeredgewidth=0.4,
                     ecolor="black", elinewidth=1.0, capsize=3, markersize=6, zorder=3)
        axb.errorbar(1, d.point, yerr=[[d.point - d.ci_lo], [d.ci_hi - d.point]], fmt="o",
                     color=pair_colors[pr], markeredgecolor="black", markeredgewidth=0.4,
                     ecolor="black", elinewidth=1.0, capsize=3, markersize=6, zorder=3,
                     label=pr.upper())
        axb.plot([0, 1], [m.point, d.point], color=pair_colors[pr], linewidth=1.4, zorder=2)
    axb.axhline(0, color="black", linewidth=0.7, zorder=1)
    axb.set_xticks([0, 1])
    axb.set_xticklabels(["Mask", "Delete"])
    axb.set_xlim(-0.3, 1.3)
    axb.set_ylabel("Pairwise comprehensiveness difference")
    axb.set_title("(b)", loc="left", fontsize=9.5)
    axb.legend(frameon=False, fontsize=9.0, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)

    fig.tight_layout()
    save(fig, "f6_operator_robustness")
    plt.close(fig)


def fig7_agreement_over_control() -> None:
    a1 = T("32_agreement_minus_control.csv")
    floor = T("32b_random_random_floor.csv")
    raw = T("33_raw_agreement.csv")

    pairs = ["shap-lime", "shap-ig", "lime-ig"]
    metrics = [("feature_agreement_minus_mean_with_random", "Feature agreement"),
               ("kendall_tau_b_minus_mean_with_random", "Kendall's $\\tau_b$")]
    a1i = uidx(a1, ["group", "sub_label"])

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.03, 3.3))

    n_m = len(metrics)
    width = 0.8 / n_m
    x = np.arange(len(pairs))
    metric_colors = ["#0072B2", "#D55E00"]
    for i, (col, mlabel) in enumerate(metrics):
        means, los, his = [], [], []
        for p in pairs:
            r = a1i.loc[(col, p)]
            means.append(r.point)
            los.append(r.point - r.ci_lo)
            his.append(r.ci_hi - r.point)
        offset = (i - (n_m - 1) / 2) * width
        axa.bar(x + offset, means, width=width, yerr=[los, his], capsize=2.5, color=metric_colors[i],
                edgecolor="black", linewidth=0.4, label=mlabel, error_kw=dict(elinewidth=0.8))
    axa.axhline(0, color=RANDOM_CONTROL_COLOR, linestyle="--", linewidth=1.2,
               label="Random control (= 0)")
    axa.set_xticks(x)
    axa.set_xticklabels([p.upper() for p in pairs], fontsize=9.0)
    axa.set_ylabel("Agreement minus mean agreement with random")
    axa.set_title("(a)", loc="left", fontsize=9.5)
    axa.legend(frameon=False, fontsize=9.0, loc="upper right")

    floor_note = only_row(floor, "32b_random_random_floor.csv")["note"]
    import re
    m = re.search(r"kendall_tau_b_mean=np\.float64\(([-0-9.eE]+)\)", floor_note)
    floor_tau = float(m.group(1))

    rawi = uidx(raw, ["group", "sub_label"])
    means, los, his = [], [], []
    for p in pairs:
        r = rawi.loc[("raw_mean_kendall_tau_b", p)]
        means.append(r.point)
        los.append(r.point - r.ci_lo)
        his.append(r.ci_hi - r.point)
    axb.bar(x, means, width=0.5, yerr=[los, his], capsize=3, color="#0072B2", edgecolor="black",
            linewidth=0.4, error_kw=dict(elinewidth=0.9))
    axb.axhline(floor_tau, color=RANDOM_CONTROL_COLOR, linestyle="--", linewidth=1.4,
               label=f"Random$-$random floor ({floor_tau:.4f})")
    axb.set_xticks(x)
    axb.set_xticklabels([p.upper() for p in pairs], fontsize=9.0)
    axb.set_ylabel("Raw Kendall's $\\tau_b$")
    axb.set_title("(b)", loc="left", fontsize=9.5)
    axb.legend(frameon=False, fontsize=9.0, loc="upper right")

    fig.tight_layout()
    save(fig, "f7_agreement_over_control")
    plt.close(fig)


def fig8_per_category() -> None:
    df = T("37c_per_category_over_control.csv")
    dfi = uidx(df, ["category", "explainer"])

    _all = df[df["explainer"] == "shap"].sort_values("n_instances", ascending=False)
    print("f8 dropped (n<30):", [(r.category, int(r.n_instances)) for r in _all.itertuples() if r.n_instances < 30])
    cats = _all[_all["n_instances"] >= 30]["category"].tolist()

    fig, ax = plt.subplots(figsize=(4.6, 7.0))
    n_e = len(EXPLAINERS)
    width = 0.8 / n_e
    y = np.arange(len(cats))
    for i, exp in enumerate(EXPLAINERS):
        vals = [dfi.loc[(c, exp)].diff_mean_minus_random for c in cats]
        colors = [EXPLAINER_COLORS[exp] if dfi.loc[(c, exp)].admitted else "#DDDDDD" for c in cats]
        offset = (i - (n_e - 1) / 2) * width
        bars = ax.barh(y + offset, vals, height=width, color=colors, edgecolor="black", linewidth=0.3,
                       label=EXPLAINER_LABELS[exp])
        for idx, c in enumerate(cats):
            if not dfi.loc[(c, exp)].admitted:
                bars[idx].set_hatch("///")

    labels = [f"{c}  (n={int(dfi.loc[(c, 'shap')].n_instances)}"
              f"{'' if dfi.loc[(c, 'shap')].admitted else ', n<30'})" for c in cats]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Comprehensiveness (hard, explicit stratum)\nminus category-matched random control")
    from matplotlib.patches import Patch
    handles, labs = ax.get_legend_handles_labels()
    ax.legend(handles, labs, frameon=False, fontsize=9.0, loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=3)

    fig.tight_layout()
    save(fig, "f8_per_category")
    plt.close(fig)


def fig9_implicit_vs_explicit() -> None:
    df = T("15b_implicit_vs_explicit_gap.csv")
    excluded = {"majority", "svm_tfidf", "vader", "roberta-base_ce_text_pair_doclevel"}
    df = df[~df["arm"].isin(excluded)]
    df = df[~df["arm"].str.contains("threshold")]
    assert len(df) == 12, f"expected the 12 trained ASC arms, got {len(df)}"

    def parse_encoder(arm: str) -> str:
        for enc in MODEL_COLORS:
            if arm.startswith(enc):
                return enc
        raise ValueError(arm)

    def parse_loss(arm: str) -> str:
        if "_wce_" in arm:
            return "wce"
        if "_focal_g2_" in arm:
            return "focal"
        return "ce"

    marker_by_loss = {"ce": "o", "wce": "s", "focal": "^"}

    fig, ax = plt.subplots(figsize=(6.03, 4.2))
    for _, r in df.iterrows():
        enc = parse_encoder(r.arm)
        loss = parse_loss(r.arm)
        ax.plot([0, 1], [r.macro_f1_explicit, r.macro_f1_implicit], color=MODEL_COLORS[enc],
                linewidth=1.1, alpha=0.85, zorder=2,
                marker=marker_by_loss[loss], markersize=6, markeredgecolor="black", markeredgewidth=0.3)

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Explicit aspect", "Implicit aspect"])
    ax.set_ylabel("Test macro-F1")
    ax.set_xlim(-0.2, 1.2)

    model_handles = [plt.Line2D([0], [0], color=MODEL_COLORS[e], linewidth=2, label=MODEL_LABELS[e])
                     for e in ["bert-base-uncased", "roberta-base", "deberta-v3-base", "distilbert-base-uncased"]]
    loss_handles = [plt.Line2D([0], [0], marker=marker_by_loss[l], linestyle="", color="black",
                               label=LOSS_LABELS[l]) for l in ["ce", "wce", "focal"]]
    leg1 = ax.legend(handles=model_handles, loc="lower left", frameon=False, fontsize=9.0, title="Encoder",
                     title_fontsize=9.0)
    ax.add_artist(leg1)
    ax.legend(handles=loss_handles, loc="lower left", frameon=False, fontsize=9.0, title="Loss (marker)",
              title_fontsize=9.0, bbox_to_anchor=(0.30, 0.0))

    fig.tight_layout()
    save(fig, "f9_implicit_vs_explicit")
    plt.close(fig)


def main() -> None:
    apply_style()
    fig1_encoder_benchmark()
    fig2_neutral_bottleneck()
    fig3_faithfulness_over_random()
    fig4_control_figure()
    fig5_faithfulness_vs_plausibility()
    fig6_operator_robustness()
    fig7_agreement_over_control()
    fig8_per_category()
    fig9_implicit_vs_explicit()


if __name__ == "__main__":
    main()
