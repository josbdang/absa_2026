"""Sources: nothing here reads a results file. This module is pure presentation.
"""

from __future__ import annotations

import matplotlib as mpl

MODEL_COLORS: dict[str, str] = {
    "bert-base-uncased": "#0072B2",
    "roberta-base": "#D55E00",
    "deberta-v3-base": "#009E73",
    "distilbert-base-uncased": "#CC79A7",
}

MODEL_LABELS: dict[str, str] = {
    "bert-base-uncased": "BERT",
    "roberta-base": "RoBERTa",
    "deberta-v3-base": "DeBERTa-v3",
    "distilbert-base-uncased": "DistilBERT",
}

EXPLAINER_COLORS: dict[str, str] = {
    "shap": "#E69F00",
    "lime": "#56B4E9",
    "ig": "#332288",
    "random": "#999999",
}

EXPLAINER_LABELS: dict[str, str] = {
    "shap": "SHAP",
    "lime": "LIME",
    "ig": "IG",
    "random": "Random control",
}

LOSS_COLORS: dict[str, str] = {
    "ce": "#0072B2",
    "wce": "#D55E00",
    "focal": "#009E73",
    "threshold": "#CC79A7",
}

LOSS_LABELS: dict[str, str] = {
    "ce": "Cross-entropy",
    "wce": "Weighted CE",
    "focal": "Focal",
    "threshold": "Post-hoc threshold rule",
}

FLOOR_COLORS: dict[str, str] = {
    "svm_tfidf": "#7F7F7F",
    "vader": "#A6A6A6",
    "majority": "#4D4D4D",
}

FLOOR_LABELS: dict[str, str] = {
    "svm_tfidf": "SVM (TF-IDF)",
    "vader": "VADER",
    "majority": "Majority class",
}

MARKERS: dict[str, str] = {
    "asc": "o",
    "asc_aspect_blind": "v",
    "doclevel_overall": "*",
    "floor": "D",
}

MARKER_SIZES: dict[str, float] = {
    "asc": 5.5,
    "asc_aspect_blind": 7.0,
    "doclevel_overall": 10.0,
    "floor": 6.0,
}

RANDOM_CONTROL_COLOR = EXPLAINER_COLORS["random"]

FONT_FAMILY = ["Times New Roman", "DejaVu Serif"]


def apply_style() -> None:
    """Set the shared Matplotlib rcParams. Call once at the top of every figure script."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": FONT_FAMILY,
            "font.size": 10,
            "mathtext.fontset": "stix",
            "axes.labelsize": 11,
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "axes.grid": False,
        }
    )


def savefig(fig, stem: str, pdf_dir, png_dir, manuscript_dir) -> None:
    """Save a figure as vector PDF (primary) + 300 dpi PNG, and copy the PDF into manuscript/."""
    import shutil
    from pathlib import Path

    pdf_dir = Path(pdf_dir)
    png_dir = Path(png_dir)
    manuscript_dir = Path(manuscript_dir)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    manuscript_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = pdf_dir / f"{stem}.pdf"
    png_path = png_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    shutil.copyfile(pdf_path, manuscript_dir / f"{stem}.pdf")
    print(f"wrote {pdf_path}, {png_path}, and copied to {manuscript_dir / (stem + '.pdf')}")
