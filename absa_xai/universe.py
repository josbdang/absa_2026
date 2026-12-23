"""WHAT THIS MODULE IS NOT
    No metric on an observed attribution lives here except the tie/rank
    bookkeeping that the per-instance scorer needs; the metrics themselves are
    `faithfulness.token_f1 / iou_f1 / rationale_auprc` and the expectations are
    `chance.*`, so nothing is implemented twice.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from absa_xai import chance as CH
from absa_xai.encoding import (SPAN_ABSENT, _char_to_word, locate_span,
                              whitespace_words)

TARGET_EXCLUSION_RULES = ("all_whole_word", "first")
UNIVERSES = ("eligible", "eligible_first", "all_word")
UNIVERSE_RULE = {"eligible": "all_whole_word", "eligible_first": "first",
                 "all_word": None}
MATCH_RULE_VERSION = "all_whole_word/v1: lower(); strip non-alnum at word edges; " \
                     "full contiguous word sequence; union of matches"


def normalise_word(w: str) -> str:
    """Lower-case, then strip every leading/trailing character that is not
    alphanumeric (`str.isalnum()`). Internal punctuation is kept, so "course's"
    stays "course's" and "course-related" stays "course-related"."""
    s = str(w).lower()
    lo, hi = 0, len(s)
    while lo < hi and not s[lo].isalnum():
        lo += 1
    while hi > lo and not s[hi - 1].isalnum():
        hi -= 1
    return s[lo:hi]


def target_positions_all_whole_word(text: str, aspect: str | None
                                    ) -> tuple[list[int], dict[str, Any]]:
    """
    (sorted word positions excluded, metadata) under the all_whole_word rule.

    Metadata: `n_matches` (number of matched occurrences, overlapping matches
    counted separately), `n_aspect_words`, and `aspect_has_word_form` -- False when
    every aspect word normalises to the empty string (an aspect annotated as pure
    punctuation, e.g. "."); such an aspect matches nothing and the fact is recorded
    rather than matched against every punctuation-only word of the review.
    """
    words = str(text).split()
    if not aspect or not str(aspect).strip():
        return [], {"n_matches": 0, "n_aspect_words": 0, "aspect_has_word_form": None,
                    "rule": MATCH_RULE_VERSION}
    asp = [normalise_word(a) for a in str(aspect).split()]
    if not any(asp):
        return [], {"n_matches": 0, "n_aspect_words": len(asp),
                    "aspect_has_word_form": False, "rule": MATCH_RULE_VERSION}
    norm = [normalise_word(w) for w in words]
    L = len(asp)
    hits: set[int] = set()
    n_matches = 0
    for i in range(0, len(norm) - L + 1):
        if norm[i:i + L] == asp:
            n_matches += 1
            hits.update(range(i, i + L))
    return sorted(hits), {"n_matches": n_matches, "n_aspect_words": L,
                          "aspect_has_word_form": True, "rule": MATCH_RULE_VERSION}


def target_positions_first(text: str, aspect: str | None
                           ) -> tuple[list[int], dict[str, Any]]:
    if not aspect:
        return [], {"first_mode": SPAN_ABSENT, "first_n_occurrences": 0}
    m = locate_span(text, aspect)
    if not m.found:
        return [], {"first_mode": m.mode, "first_n_occurrences": m.n_occurrences}
    pos = _char_to_word(whitespace_words(text), m.start, m.end)
    return sorted(pos), {"first_mode": m.mode, "first_n_occurrences": m.n_occurrences}


def target_positions(text: str, aspect: str | None, rule: str
                     ) -> tuple[list[int], dict[str, Any]]:
    if rule == "all_whole_word":
        return target_positions_all_whole_word(text, aspect)
    if rule == "first":
        return target_positions_first(text, aspect)
    raise ValueError(f"unknown target_exclusion rule {rule!r}; expected "
                     f"{TARGET_EXCLUSION_RULES}")


def maskable_positions(n_words: int, excluded: Iterable[int]) -> list[int]:
    drop = set(int(i) for i in excluded)
    return [i for i in range(int(n_words)) if i not in drop]


def b_equals_one(k: int, g: int, m: int, n: int) -> bool:
    """
    B = 2kg / (n(k+m)) equals 1 exactly when m = n = g (then k = n).
    Proof: with k = min(m, n) and g <= min(m, n). If m <= n then k = m and
    B = 2mg/(n(2m)) = g/n <= m/n <= 1, with equality iff g = m = n. If m > n then
    k = n and B = 2g/(n + m) <= 2n/(n + m) < 1. Decided on integers, never on a
    float comparison.
    """
    return m > 0 and n > 0 and m == n == g


def visibility_status(gold: Sequence[int], visible: set[int]) -> str:
    """'no_gold' | 'full' | 'partial' | 'none' -- the gold span against the visible
    review words (truncation only; independent of the target rule)."""
    if not gold:
        return "no_gold"
    v = sum(1 for g in gold if g in visible)
    return "full" if v == len(gold) else ("none" if v == 0 else "partial")


def universe_record(gold: Sequence[int], universe: Sequence[int]) -> dict[str, Any]:
    U = set(int(i) for i in universe)
    n = len(U)
    m = len(gold)
    g = sum(1 for x in gold if int(x) in U)
    k = min(m, n)
    rec: dict[str, Any] = {"n": n, "m": m, "g": g, "k": k,
                           "m_zero": int(m == 0), "n_zero": int(n == 0),
                           "g_zero": int(g == 0), "g_lt_m": int(g < m)}
    rec["B"] = CH.expected_token_f1(k, g, m, n) if (m and n) else None
    rec["B_eq_1"] = int(b_equals_one(k, g, m, n))
    kg = min(g, n)
    rec["k_g"] = kg
    rec["B_g"] = CH.expected_token_f1_g_denominator(kg, g, n) if (g and n) else None
    rec["E_iou"] = CH.expected_iou(k, g, m, n) if (m and n) else None
    rec["E_ap"] = CH.expected_ap(n, g) if (n >= 2 and 0 < g < n) else None
    return rec


def build_universes(text: str, aspect: str | None, visible: set[int],
                    gold: Sequence[int]) -> dict[str, Any]:
    n_words = len(str(text).split())
    awm, awm_meta = target_positions_all_whole_word(text, aspect)
    fst, fst_meta = target_positions_first(text, aspect)
    vis = set(int(i) for i in visible)
    out: dict[str, Any] = {
        "target": {"all_whole_word": awm, "first": fst, **awm_meta, **fst_meta,
                   "n_excluded_all_whole_word": len(awm), "n_excluded_first": len(fst),
                   "awm_empty_first_nonempty": int(not awm and bool(fst)),
                   "first_subset_of_awm": int(set(fst) <= set(awm))},
        "n_words": n_words, "n_visible": len(vis),
        "invisible_positions": [i for i in range(n_words) if i not in vis],
        "visibility_status": visibility_status(gold, vis),
        "universes": {},
    }
    for name in UNIVERSES:
        rule = UNIVERSE_RULE[name]
        excl = set(awm if rule == "all_whole_word" else fst if rule == "first" else [])
        U = [i for i in range(n_words) if i in vis and i not in excl]
        rec = universe_record(gold, U)
        rec["excluded_target_positions"] = sorted(i for i in excl if i in vis)
        rec["positions"] = U
        out["universes"][name] = rec
    return out


def boundary_tie(scores: Sequence[float], candidates: Sequence[int], selected: Sequence[int],
                 gold_in: Sequence[int] = ()) -> dict[str, Any]:
    """    `selected` is `explain.top_k(scores, k, candidates)` (signed, descending,
    position tie-break). v = the lowest selected score; t = candidates scoring
    exactly v; r = selected scoring v; h = gold candidates scoring v;
    x_above = gold among the selected with score > v. `boundary_tie` = 1 when the
    block straddles the boundary (t > r). The tie-aware expected overlap under a
    uniformly random tie-break is x_above + r*h/t (E[X_tie] = r h / t).
    """
    sel = [int(i) for i in selected]
    if not sel:
        return {"tie_t": 0, "tie_r": 0, "tie_h": 0, "boundary_tie": 0,
                "x_above": 0, "x_tie_aware": 0.0}
    s = np.asarray(scores, dtype=np.float64)
    v = float(min(s[i] for i in sel))
    cand = [int(i) for i in candidates]
    G = set(int(g) for g in gold_in)
    t = sum(1 for i in cand if s[i] == v)
    r = sum(1 for i in sel if s[i] == v)
    h = sum(1 for i in cand if s[i] == v and i in G)
    x_above = sum(1 for i in sel if s[i] > v and i in G)
    return {"tie_t": t, "tie_r": r, "tie_h": h, "boundary_tie": int(t > r),
            "x_above": x_above, "x_tie_aware": x_above + (r * h / t if t else 0.0)}


def ranks_in(scores: Sequence[float], candidates: Sequence[int],
             targets: Sequence[int]) -> list[int]:
    """1-based rank of each target position within `candidates` under the
    project's top-k order (signed descending, ties by position)."""
    s = np.asarray(scores, dtype=np.float64)
    order = sorted((int(i) for i in candidates), key=lambda i: (-s[i], i))
    pos = {i: r + 1 for r, i in enumerate(order)}
    return [pos[int(t)] for t in targets if int(t) in pos]
