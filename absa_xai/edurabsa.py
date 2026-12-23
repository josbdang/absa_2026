from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Iterator

LABEL2ID = {"Pos": 0, "Neg": 1, "Neu": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

_SENTIMENT_MAP = {
    "positive": "Pos", "pos": "Pos",
    "negative": "Neg", "neg": "Neg",
    "neutral": "Neu", "neu": "Neu",
}

_NULL_TOKENS = {"null", "none", "nil", ""}

RAW_FILES = {
    "train_val": "Train_validation_Merged_ASQE_N4000.json",
    "dev_test": "DEV_TEST_Merged_ASQE_N2500.json",
}


def normalise_sentiment(value: Any) -> str | None:
    """Map either vocabulary to Pos/Neg/Neu. Returns None if unusable -- never guesses."""
    if value is None:
        return None
    return _SENTIMENT_MAP.get(str(value).strip().lower())


def is_implicit(aspect: Any) -> bool:
    """True when the aspect has no span in the text (EduRABSA writes 'null' or '')."""
    return aspect is None or str(aspect).strip().lower() in _NULL_TOKENS


def normalise_text(text: str) -> str:
    """For duplicate detection only. Never fed to a model."""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"\s+", " ", t).strip()


@dataclass
class Quadruplet:
    """One (review text, aspect term) -> polarity instance, plus its metadata."""
    review_id: str
    quad_index: int | str
    text: str
    aspect: str | None
    opinion: str | None
    category: str | None
    sentiment: str
    review_type: str | None
    overall_sentiment: str | None
    split_file: str
    aspect_in_text: bool = False
    opinion_in_text: bool = False

    @property
    def instance_id(self) -> str:
        return f"{self.split_file}:{self.review_id}:{self.quad_index}"

    @property
    def is_implicit_aspect(self) -> bool:
        return self.aspect is None

    @property
    def has_rationale(self) -> bool:
        return self.opinion is not None


@dataclass
class LoadReport:
    """Every exclusion is counted with a reason. These counts go into the paper."""
    source: str = ""
    reviews_total: int = 0
    reviews_with_zero_quadruplets: int = 0
    reviews_empty_overall_sentiment: int = 0
    quadruplets_seen: int = 0
    quadruplets_kept: int = 0
    dropped_no_sentiment: int = 0
    dropped_empty_text: int = 0
    implicit_aspect: int = 0
    implicit_opinion: int = 0
    implicit_both: int = 0
    aspect_not_substring: int = 0
    opinion_not_substring: int = 0
    sentiment_counts: dict[str, int] = field(default_factory=dict)
    review_type_counts: dict[str, int] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _iter_records(payload: Any) -> Iterator[tuple[str, dict]]:
    if isinstance(payload, dict):
        for key, rec in payload.items():
            if isinstance(rec, dict):
                yield str(rec.get("id", key)), rec
    elif isinstance(payload, list):
        for i, rec in enumerate(payload):
            if isinstance(rec, dict):
                yield str(rec.get("id", i)), rec
    else:
        raise ValueError(f"Unexpected top-level JSON type: {type(payload).__name__}")


def load_file(path: str | Path) -> tuple[list[Quadruplet], LoadReport]:
    """Parse one raw ASQE JSON file into quadruplet instances plus an audit report."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    rep = LoadReport(source=path.name)
    out: list[Quadruplet] = []
    sentiments: Counter[str] = Counter()
    rtypes: Counter[str] = Counter()
    cats: Counter[str] = Counter()

    for review_id, rec in _iter_records(payload):
        rep.reviews_total += 1

        text = str(rec.get("text", "") or "").strip()
        overall = normalise_sentiment(rec.get("overall_sentiment"))
        if not str(rec.get("overall_sentiment", "") or "").strip():
            rep.reviews_empty_overall_sentiment += 1

        rtype = rec.get("type")
        rtype = str(rtype).strip() if rtype else None
        if rtype:
            rtypes[rtype] += 1

        quads = rec.get("Quadruplets") or rec.get("quadruplets") or []
        if not quads:
            rep.reviews_with_zero_quadruplets += 1
            continue

        norm_text = normalise_text(text)
        for qi, q in enumerate(quads):
            rep.quadruplets_seen += 1

            sentiment = normalise_sentiment(q.get("sentiment"))
            if sentiment is None:
                rep.dropped_no_sentiment += 1
                continue
            if not text:
                rep.dropped_empty_text += 1
                continue

            raw_aspect = q.get("aspect")
            raw_opinion = q.get("opinion")
            aspect = None if is_implicit(raw_aspect) else str(raw_aspect).strip()
            opinion = None if is_implicit(raw_opinion) else str(raw_opinion).strip()

            if aspect is None:
                rep.implicit_aspect += 1
            if opinion is None:
                rep.implicit_opinion += 1
            if aspect is None and opinion is None:
                rep.implicit_both += 1

            aspect_in = bool(aspect) and normalise_text(aspect) in norm_text
            opinion_in = bool(opinion) and normalise_text(opinion) in norm_text
            if aspect is not None and not aspect_in:
                rep.aspect_not_substring += 1
            if opinion is not None and not opinion_in:
                rep.opinion_not_substring += 1

            category = q.get("category")
            category = str(category).strip() if category else None
            if category:
                cats[category] += 1

            sentiments[sentiment] += 1
            out.append(
                Quadruplet(
                    review_id=review_id,
                    quad_index=qi,
                    text=text,
                    aspect=aspect,
                    opinion=opinion,
                    category=category,
                    sentiment=sentiment,
                    review_type=rtype,
                    overall_sentiment=overall,
                    split_file=path.stem,
                    aspect_in_text=aspect_in,
                    opinion_in_text=opinion_in,
                )
            )

    rep.quadruplets_kept = len(out)
    rep.sentiment_counts = dict(sentiments)
    rep.review_type_counts = dict(rtypes)
    rep.category_counts = dict(cats)
    return out, rep


def load_corpus(raw_dir: str | Path,
                splits: tuple[str, ...] | None = None
                ) -> tuple[dict[str, list[Quadruplet]], dict[str, LoadReport]]:
    """Load the requested raw files. Default: both, as it always has.

    The DEFAULT IS UNCHANGED (both files), deliberately. Making it `train_val`
    would have silently changed `data_pipeline` and `doclevel`, which build the
    test split and must read it; a default that quietly breaks the two callers
    that need the file is worse than an explicit argument at the four that do
    not. `qc.g12_raw_source_readers` reads this argument statically and refuses
    any unrestricted call from a module that is not declared.

    Returns {'train_val': [...], 'dev_test': [...]} (or the requested subset) and
    their reports.
    """
    raw_dir = Path(raw_dir)
    want = tuple(RAW_FILES) if splits is None else tuple(splits)
    unknown = [s for s in want if s not in RAW_FILES]
    if unknown:
        raise KeyError(f"unknown raw split(s) {unknown}; known: {sorted(RAW_FILES)}")
    quads: dict[str, list[Quadruplet]] = {}
    reports: dict[str, LoadReport] = {}
    for key in want:
        fname = RAW_FILES[key]
        matches = list(raw_dir.rglob(fname))
        if not matches:
            raise FileNotFoundError(
                f"{fname} not found under {raw_dir}. Run scripts/fetch_data.py first "
                f"(Zenodo record 18500517)."
            )
        quads[key], reports[key] = load_file(matches[0])
    return quads, reports


def group_by_review(quads: list[Quadruplet]) -> dict[str, list[Quadruplet]]:
    """
    Group by review. G1 depends on this: splits are made over REVIEWS, so that all
    quadruplets of one review land in exactly one split and the review text cannot
    leak across a boundary.
    """
    groups: dict[str, list[Quadruplet]] = {}
    for q in quads:
        groups.setdefault(f"{q.split_file}:{q.review_id}", []).append(q)
    return groups
