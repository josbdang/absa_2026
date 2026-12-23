from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence, cast

import numpy as np

from absa_xai import explain as EX
from absa_xai import metrics as M
from absa_xai.encoding import (SPAN_ABSENT, SPAN_BOUNDARY, SpanMatch,
                             gold_word_mask, gold_word_mask_detail,
                             locate_span)
from absa_xai.explain import Attribution, WordSpace

OPERATORS = ("mask", "delete")
AXES = ("comprehensiveness", "sufficiency")

REQUIRED_CONTROL = "random"


def assert_random_control_present(explainers: Sequence[str]) -> None:
    """
    Every faithfulness sweep carries the random-attribution control.
    """
    if REQUIRED_CONTROL not in explainers:
        raise ValueError(
            f"the mandatory {REQUIRED_CONTROL!r} attribution control is not in "
            f"{list(explainers)}. Every "
            f"faithfulness sweep carries it, and it must traverse the IDENTICAL "
            f"pipeline (same dispatch, same gates, same metrics) or it is a "
            f"control of a different pipeline.")


def assert_within_model(model_ids: Sequence[str], what: str = "AOPC") -> None:
    ids = sorted({str(m) for m in model_ids if m is not None})
    if len(ids) > 1:
        raise ValueError(
            f"REFUSING to compute {what} across models {ids}. Raw AOPC is "
            f"model-sensitive (Edin et al. ACL 2025), so this "
            f"contrast is not interpretable. Either restrict it to one model or "
            f"implement NAOPC -- which the explanation audit deliberately does not (it is new code "
            f"on the critical path of the headline axis, for a comparison this "
            f"round does not need).")


def k_schedule(n_maskable: int, fractions: Sequence[float]) -> list[dict[str, Any]]:
    """
    [(fraction, k, binding flags)] for one instance.

    `k` is floored at 1 and CAPPED AT `n_maskable`. The cap matters: without it
    the top fraction silently reintroduces the k >= n_maskable degeneracy the
    fractional scale was chosen to avoid, and every explainer would score
    identically there while the table showed four different rows.
    """
    n_maskable = int(n_maskable)
    rows: list[dict[str, Any]] = []
    for frac in fractions:
        frac = float(frac)
        if not (0.0 < frac <= 1.0):
            raise ValueError(f"k fraction {frac} is not in (0, 1]")
        if n_maskable <= 0:
            rows.append({"k_frac": frac, "k": 0, "n_maskable": 0,
                         "k_ge_n_maskable": 1, "k_was_capped": 0,
                         "k_was_floored": 0, "no_candidates": 1})
            continue
        raw = int(round(frac * n_maskable))
        k = min(max(1, raw), n_maskable)
        rows.append({"k_frac": frac, "k": int(k), "n_maskable": n_maskable,
                     "k_ge_n_maskable": int(k >= n_maskable),
                     "k_was_capped": int(raw > n_maskable),
                     "k_was_floored": int(raw < 1),
                     "no_candidates": 0})
    return rows


def comprehensiveness(p_full: float, p_masked: float) -> float:
    """
    p(y_hat | x) - p(y_hat | x with the top-k words removed).

    HIGHER is more faithful: removing what the explanation calls important should
    cost the model its confidence. It is SIGNED on purpose. A negative value says
    the removed words were arguing AGAINST the predicted class, which is a real
    and reportable failure mode; wrapping it in abs() would score that explainer
    as if it had succeeded, and would do so most often for the random control.
    """
    return float(p_full - p_masked)


def sufficiency(p_full: float, p_kept: float) -> float:
    """
    p(y_hat | x) - p(y_hat | only the top-k words kept).

    LOWER is more faithful (ERASER's convention): if the top-k really is the
    evidence, keeping only it should reproduce the original confidence, giving a
    difference near zero.
    """
    return float(p_full - p_kept)


def aopc(values: Sequence[float | None]) -> float | None:
    """    None if any value is None (an undefined cell must not be averaged as zero) or
    if the schedule is empty.
    """
    vals = list(values)
    if not vals or any(v is None for v in vals):
        return None
    return float(np.mean([float(v) for v in vals if v is not None]))


def soft_masking_probs(scores: np.ndarray, candidates: Sequence[int]) -> np.ndarray:
    """
    Attribution scores -> per-candidate masking weight q in [0, 1].

    Min-max over the CANDIDATE set (never over all words: the aspect span is not
    maskable and letting it set the range would rescale every other word by a
    quantity the metric never perturbs). A constant vector maps to all-zeros
    rather than to a division by zero, and the caller sees that as a degenerate
    attribution through G7b, which is where degeneracy is reported.

    Signed, not absolute: q ranks by "argues for the predicted class", which is
    the same ordering `top_k` uses. Using |a| here would make the soft and hard
    variants rank by different quantities and their disagreement would be an
    artefact of this function.
    """
    idx = np.asarray(list(candidates), dtype=int)
    if idx.size == 0:
        return np.zeros(0, dtype=np.float64)
    a = np.asarray(scores, dtype=np.float64)[idx]
    if not np.isfinite(a).all():
        raise ValueError("soft_masking_probs: non-finite attribution scores")
    lo, hi = float(a.min()), float(a.max())
    if hi - lo <= 0.0:
        return np.zeros(idx.size, dtype=np.float64)
    return (a - lo) / (hi - lo)


def soft_draw_masks(q: np.ndarray, kind: str, n_draws: int, rng) -> list[np.ndarray]:
    """
    `n_draws` independent Bernoulli masks over the candidate set.

      soft comprehensiveness -- mask with probability q (important words go)
      soft sufficiency       -- mask with probability 1 - q (unimportant words go)

    Each returns a boolean array over the candidate positions: True = mask.
    """
    if kind not in AXES:
        raise ValueError(f"unknown soft axis {kind!r}; expected {AXES}")
    q = np.asarray(q, dtype=np.float64)
    mask_p = q if kind == "comprehensiveness" else 1.0 - q
    return [rng.random(q.shape) < mask_p for _ in range(int(n_draws))]


CONTROL_DRAW_SEP = "#"


def base_explainer(name: str) -> str:
    """`random#3` -> `random`; anything else unchanged."""
    return str(name).split(CONTROL_DRAW_SEP, 1)[0]


def draw_index(name: str) -> int | None:
    """The draw index encoded in a name, or None when the name carries none."""
    parts = str(name).split(CONTROL_DRAW_SEP, 1)
    if len(parts) != 2 or not parts[1].isdigit():
        return None
    return int(parts[1])


def draw_name(name: str, i: int) -> str:
    return f"{name}{CONTROL_DRAW_SEP}{int(i)}"


def expand_control_draws(attrs: "Mapping[str, Attribution | Sequence[Attribution]]"
                         ) -> dict[str, Attribution]:
    """
    {name: Attribution} or {name: [Attribution, ...]} -> one key per draw.
    """
    out: dict[str, Attribution] = {}
    for name, val in attrs.items():
        if isinstance(val, (list, tuple)):
            seq = list(val)
            if not seq:
                raise ValueError(f"explainer {name!r} was given zero draws")
            if len(seq) == 1:
                out[str(name)] = seq[0]
                continue
            for i, a in enumerate(seq):
                out[draw_name(str(name), i)] = a
        else:
            out[str(name)] = cast("Attribution", val)
    return out


def collapse_draws(rows: Sequence[dict[str, Any]], id_keys: Sequence[str],
                   sd_keys: Sequence[str] = ()) -> list[dict[str, Any]]:
    """
    Average the repeated control draws back into one row per cell.

    Grouping is by (`explainer` reduced to its base name, *id_keys*). Within a
    group every column is handled by ONE rule, and the rule is deliberately dumb
    so that it cannot silently do something clever:

    `n_draws` is always written. For each key in `sd_keys` an extra
    `<key>_draw_sd` column carries the across-draw standard deviation -- the
    quantity that says how much of the control's number is its own noise.

    Rows whose explainer carries no draw suffix pass through with `n_draws = 1`
    and `<key>_draw_sd = 0.0`, so a downstream reader never has to branch.
    """
    groups: dict[tuple, list[dict[str, Any]]] = {}
    order: list[tuple] = []
    for r in rows:
        base = base_explainer(r.get("explainer", ""))
        key = (base,) + tuple(str(r.get(k)) for k in id_keys)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(r)
    not_alarming = {"explainer"} | {str(k) for k in id_keys}
    out: list[dict[str, Any]] = []
    for key in order:
        members = groups[key]
        first = members[0]
        merged: dict[str, Any] = {}
        disagreed: list[str] = []
        for col in first:
            vals = [m.get(col) for m in members]
            if all(v == vals[0] for v in vals):
                merged[col] = vals[0]
                continue
            defined = [v for v in vals if isinstance(v, (int, float))
                       and not isinstance(v, bool)]
            if len(defined) + sum(1 for v in vals if v is None) == len(vals):
                merged[col] = float(np.mean(defined)) if defined else None
                merged[f"n_{col}_defined_draws"] = len(defined)
            else:
                merged[col] = vals[0]
                if col not in not_alarming:
                    disagreed.append(col)
        merged["explainer"] = key[0]
        merged["n_draws"] = len(members)
        for col in sd_keys:
            vals = [m.get(col) for m in members]
            defined = [float(v) for v in vals if isinstance(v, (int, float))
                       and not isinstance(v, bool)]
            merged[f"{col}_draw_sd"] = (
                float(np.std(defined, ddof=1)) if len(defined) > 1 else 0.0)
        if disagreed:
            merged["draws_disagreed_non_numeric"] = ";".join(sorted(set(disagreed)))
        out.append(merged)
    return out


def collapse_agreement_draws(rows: Sequence[dict[str, Any]],
                             id_keys: Sequence[str],
                             sd_keys: Sequence[str] = ()) -> list[dict[str, Any]]:
    """
    `collapse_draws` for the agreement rows, whose identity is a PAIR.
    """
    norm: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        a, b = base_explainer(d.get("explainer_a", "")), base_explainer(
            d.get("explainer_b", ""))
        d["explainer_a"], d["explainer_b"] = a, b
        d["pair"] = f"{a}|{b}"
        d["is_control_pair"] = int(a == REQUIRED_CONTROL and b == REQUIRED_CONTROL)
        d["explainer"] = d["pair"]
        norm.append(d)
    out = collapse_draws(norm, id_keys, sd_keys=sd_keys)
    for r in out:
        r.pop("explainer", None)
    return out


def candidate_words(clf, inst, space: WordSpace, cfg: dict[str, Any]) -> list[int]:
    from absa_xai import universe as U

    rule = cfg.get("target_exclusion")
    if rule is None:
        return EX.maskable_words(clf, inst, space, bool(cfg.get("exclude_aspect", True)))
    if "exclude_aspect" in cfg and bool(cfg["exclude_aspect"]) != (rule != "none"):
        raise ValueError(f"config contradicts itself: exclude_aspect="
                         f"{cfg['exclude_aspect']!r} with target_exclusion={rule!r}")
    if rule == "first":
        return EX.maskable_words(clf, inst, space, True)
    if rule == "all_whole_word":
        pos, _ = U.target_positions_all_whole_word(inst.text, inst.aspect)
        return U.maskable_positions(len(space), pos)
    if rule == "none":
        return list(range(len(space)))
    raise ValueError(f"unknown target_exclusion {rule!r}; expected "
                     f"{U.TARGET_EXCLUSION_RULES + ('none',)}")


@dataclass
class InstancePlan:
    """One instance's renderings, before any forward pass. Kept as data so the
    batching is inspectable and so a test can check WHAT would be sent to the
    model without owning a GPU."""
    instance_id: str
    texts: list[str]
    rows: list[dict[str, Any]]
    p_full_index: int


def build_plan(clf, inst, attrs: dict[str, Attribution], cfg: dict[str, Any]
               ) -> InstancePlan:
    """
    Every perturbed rendering this instance needs, across every explainer, k and
    axis -- built ONCE and scored in ONE batched forward call.

    Why it is built as a plan rather than scored inline: a naive implementation
    calls the model per (explainer, k, axis, operator), which at four explainers
    x four fractions x two axes x two operators is 64 single-row forwards per
    instance and about a 25x slowdown against the batched form. It also makes the
    cost model untestable, because nothing can enumerate the work without doing
    it.
    """
    space = WordSpace.build(inst.text)
    fractions = list(cfg["k_fractions"])
    operators = list(cfg.get("operators", ["mask"]))
    by_absolute = bool(cfg.get("rank_by_absolute", False))
    n_soft = int(cfg.get("soft_draws", 0))
    soft_seed = int(cfg.get("soft_seed", 20260901))
    mask_token = cfg.get("mask_token") or clf.mask_token

    cand = candidate_words(clf, inst, space, cfg)
    non_cand = [i for i in range(len(space)) if i not in set(cand)]

    texts: list[str] = [inst.text]
    rows: list[dict[str, Any]] = [{"role": "full"}]

    for expl, attr in sorted(attrs.items()):
        scores = attr.array()
        for op in operators:
            for ks in k_schedule(len(cand), fractions):
                k = int(ks["k"])
                sel = EX.top_k(scores, k, cand, by_absolute=by_absolute) if k else []
                base = {"explainer": expl, "operator": op, "role": "hard",
                        "by_absolute": int(by_absolute), **ks}
                if op == "mask":
                    t_comp = space.render_mask(sel, mask_token)
                    t_suff = space.render_keep_only(sorted(set(sel) | set(non_cand)),
                                                   mask_token)
                else:
                    t_comp = space.render_delete(sel)
                    drop = [i for i in cand if i not in set(sel)]
                    t_suff = space.render_delete(drop)
                texts.append(t_comp)
                rows.append({**base, "axis": "comprehensiveness",
                             "n_selected": len(sel)})
                texts.append(t_suff)
                rows.append({**base, "axis": "sufficiency", "n_selected": len(sel)})

        if n_soft > 0 and cand:
            q = soft_masking_probs(scores, cand)
            for axis in AXES:
                rng = np.random.default_rng(
                    EX.derive_seed(soft_seed, inst.instance_id, expl, axis))
                for d, m in enumerate(soft_draw_masks(q, axis, n_soft, rng)):
                    drop = [c for c, flag in zip(cand, m) if flag]
                    texts.append(space.render_mask(drop, mask_token))
                    rows.append({"explainer": expl, "operator": "mask",
                                 "role": "soft", "axis": axis, "draw": d,
                                 "n_selected": len(drop),
                                 "n_maskable": len(cand)})
    return InstancePlan(instance_id=inst.instance_id, texts=texts, rows=rows,
                        p_full_index=0)


def score_instance(clf, inst,
                   attrs: "Mapping[str, Attribution | Sequence[Attribution]]",
                   cfg: dict[str, Any]
                   ) -> dict[str, Any]:
    """
    Faithfulness, agreement and plausibility for ONE instance, all explainers.
    """
    attrs = expand_control_draws(attrs)
    assert_random_control_present(sorted({base_explainer(n) for n in attrs}))
    space = WordSpace.build(inst.text)
    aspect_match = (locate_span(inst.text, inst.aspect) if inst.aspect
                    else SpanMatch(-1, -1, SPAN_ABSENT, 0, 0))
    span_cols = {"aspect_span_match_mode": aspect_match.mode,
                 "aspect_span_n_occurrences": aspect_match.n_occurrences,
                 "aspect_span_word_boundary": int(
                     aspect_match.mode == SPAN_BOUNDARY)}
    cand = candidate_words(clf, inst, space, cfg)
    plan = build_plan(clf, inst, attrs, cfg)

    probs = clf.probs(plan.texts, inst.aspect)
    pred = int(next(iter(attrs.values())).pred)
    for a in attrs.values():
        if int(a.pred) != pred:
            raise RuntimeError(
                f"{inst.instance_id}: attributions disagree about the predicted "
                f"class ({sorted({int(x.pred) for x in attrs.values()})}). They "
                f"must all explain the same prediction of the same model, or the "
                f"comparison between explainers is a comparison between targets.")
    p_full = float(probs[plan.p_full_index][pred])

    base_ids = list(clf.view(inst.text, inst.aspect, align_words=False).input_ids)
    binding: list[dict[str, Any]] = []

    faith: list[dict[str, Any]] = []
    soft_acc: dict[tuple, list[float]] = {}
    for row, p in zip(plan.rows, probs):
        if row["role"] == "full":
            continue
        pk = float(p[pred])
        if row["role"] == "hard":
            val = (comprehensiveness(p_full, pk) if row["axis"] == "comprehensiveness"
                   else sufficiency(p_full, pk))
            faith.append({"instance_id": inst.instance_id, "explainer": row["explainer"],
                          "operator": row["operator"], "axis": row["axis"],
                          "kind": "hard", "k_frac": row["k_frac"], "k": row["k"],
                          "n_words": len(space), "n_maskable": row["n_maskable"],
                          "n_selected": row["n_selected"],
                          "p_full": p_full, "p_perturbed": pk,
                          "value": None if row.get("no_candidates") else val,
                          "k_ge_n_maskable": row["k_ge_n_maskable"],
                          "no_candidates": row.get("no_candidates", 0),
                          "is_implicit": int(inst.is_implicit_aspect)})
        else:
            soft_acc.setdefault(
                (row["explainer"], row["axis"]), []).append(
                    comprehensiveness(p_full, pk) if row["axis"] == "comprehensiveness"
                    else sufficiency(p_full, pk))

    for (expl, axis), vals in sorted(soft_acc.items()):
        faith.append({"instance_id": inst.instance_id, "explainer": expl,
                      "operator": "mask", "axis": axis, "kind": "soft",
                      "k_frac": None, "k": None, "n_words": len(space),
                      "n_maskable": len(cand), "n_selected": None,
                      "p_full": p_full, "p_perturbed": None,
                      "value": float(np.mean(vals)),
                      "soft_draws": len(vals),
                      "soft_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                      "k_ge_n_maskable": 0, "no_candidates": int(not cand),
                      "is_implicit": int(inst.is_implicit_aspect)})

    for row, text in zip(plan.rows, plan.texts):
        if row["role"] != "hard" or row.get("axis") != "comprehensiveness":
            continue
        new_ids = list(clf.view(text, inst.aspect, align_words=False).input_ids)
        binding.append({"instance_id": inst.instance_id,
                        "explainer": row["explainer"], "operator": row["operator"],
                        "k_frac": row["k_frac"], "k": row["k"],
                        "n_maskable": row["n_maskable"],
                        "changed": int(new_ids != base_ids),
                        "k_ge_n_maskable": row["k_ge_n_maskable"],
                        "no_candidates": row.get("no_candidates", 0),
                        "is_implicit": int(inst.is_implicit_aspect)})

    for expl in sorted(attrs):
        for op in sorted({r["operator"] for r in faith if r["kind"] == "hard"}):
            for axis in AXES:
                sel = [r for r in faith if r["kind"] == "hard"
                       and r["explainer"] == expl and r["operator"] == op
                       and r["axis"] == axis]
                sel.sort(key=lambda r: r["k_frac"])
                nondeg = [r for r in sel if not r["k_ge_n_maskable"]]
                common = {"instance_id": inst.instance_id, "explainer": expl,
                          "operator": op, "axis": axis,
                          "k_frac": None, "k": None, "n_words": len(space),
                          "n_maskable": len(cand), "n_selected": None,
                          "p_full": p_full, "p_perturbed": None,
                          "n_k": len(sel),
                          "n_k_degenerate": sum(r["k_ge_n_maskable"] for r in sel),
                          "n_k_defined": sum(r["value"] is not None for r in sel),
                          "k_ge_n_maskable": 0, "no_candidates": int(not cand),
                          "is_implicit": int(inst.is_implicit_aspect)}
                faith.append({**common, "kind": "aopc",
                              "value": aopc([r["value"] for r in sel])})
                faith.append({**common, "kind": "aopc_nondegenerate",
                              "n_k": len(nondeg),
                              "value": aopc([r["value"] for r in nondeg])
                              if nondeg else None})

    agreement = agreement_rows(inst.instance_id, attrs, cand,
                               list(cfg["k_fractions"]),
                               by_absolute=bool(cfg.get("rank_by_absolute", False)),
                               is_implicit=inst.is_implicit_aspect)
    plaus = plausibility_rows(inst, attrs, cand, list(cfg["k_fractions"]),
                              by_absolute=bool(cfg.get("rank_by_absolute", False)))

    n_draws = {base_explainer(n): 0 for n in attrs}
    for n in attrs:
        n_draws[base_explainer(n)] += 1
    faith = collapse_draws(faith, ["operator", "axis", "kind", "k_frac"],
                           sd_keys=["value"])
    faith = [{**r, **span_cols} for r in faith]
    binding = collapse_draws(binding, ["operator", "k_frac"], sd_keys=["changed"])
    plaus = collapse_draws(plaus, ["evaluated_set", "k_rule", "k_frac"],
                           sd_keys=["token_f1", "auprc"])
    agreement = collapse_agreement_draws(
        agreement, ["explainer_a", "explainer_b", "k_frac"],
        sd_keys=["feature_agreement", "top_k_jaccard", "kendall_tau_b"])
    return {"faithfulness": faith, "agreement": agreement, "plausibility": plaus,
            "binding": binding,
            "meta": {"instance_id": inst.instance_id, "pred": pred,
                     "p_full": p_full, "n_words": len(space),
                     "n_maskable": len(cand),
                     "n_forward_rows": len(plan.texts),
                     "n_draws": n_draws,
                     "is_implicit": int(inst.is_implicit_aspect)}}


def _ranks(order: Sequence[int]) -> dict[int, int]:
    """word index -> its position in the top-k list (0 = most important)."""
    return {int(i): r for r, i in enumerate(order)}


def feature_agreement(top_a: Sequence[int], top_b: Sequence[int]) -> float:
    """|top_k(A) & top_k(B)| / k -- Krishna et al.'s first metric."""
    k = max(len(top_a), len(top_b))
    if k == 0:
        return float("nan")
    return len(set(map(int, top_a)) & set(map(int, top_b))) / k


def rank_agreement(top_a: Sequence[int], top_b: Sequence[int]) -> float:
    """Fraction of the k positions where BOTH the feature and its rank agree."""
    k = max(len(top_a), len(top_b))
    if k == 0:
        return float("nan")
    ra, rb = _ranks(top_a), _ranks(top_b)
    return sum(1 for i in ra if i in rb and ra[i] == rb[i]) / k


def sign_agreement(scores_a: np.ndarray, scores_b: np.ndarray,
                   top_a: Sequence[int], top_b: Sequence[int]) -> float:
    """
    Of the features in BOTH top-k sets, the fraction on which the two explainers
    agree about the DIRECTION of the effect, as a fraction of k.
    """
    k = max(len(top_a), len(top_b))
    if k == 0:
        return float("nan")
    both = set(map(int, top_a)) & set(map(int, top_b))
    a, b = np.asarray(scores_a, float), np.asarray(scores_b, float)
    return sum(1 for i in both if np.sign(a[i]) == np.sign(b[i])) / k


def signed_rank_agreement(scores_a: np.ndarray, scores_b: np.ndarray,
                          top_a: Sequence[int], top_b: Sequence[int]) -> float:
    """Same feature, same rank AND same sign -- the strictest of the four."""
    k = max(len(top_a), len(top_b))
    if k == 0:
        return float("nan")
    ra, rb = _ranks(top_a), _ranks(top_b)
    a, b = np.asarray(scores_a, float), np.asarray(scores_b, float)
    return sum(1 for i in ra
               if i in rb and ra[i] == rb[i] and np.sign(a[i]) == np.sign(b[i])) / k


def feature_agreement_chance(k: int, n_candidates: int) -> float | None:
    """
    E[feature agreement] for two INDEPENDENT uniform top-k sets = k / n.
    """
    if n_candidates <= 0 or k <= 0:
        return None
    return min(1.0, float(k) / float(n_candidates))


def agreement_rows(instance_id: str, attrs: dict[str, Attribution],
                   candidates: Sequence[int], fractions: Sequence[float],
                   *, by_absolute: bool = False,
                   is_implicit: bool = False) -> list[dict[str, Any]]:
    """    The random pairs are not decoration: they are the null the other pairs are
    read against. "SHAP and LIME agree at tau = 0.31" means nothing until it is
    set beside "SHAP and random agree at tau = 0.02" on the same instances with
    the same k, and the only way to guarantee the same instances and the same k
    is to compute them in the same loop.
    """
    names = sorted(attrs)
    cand = list(candidates)
    rows: list[dict[str, Any]] = []
    ks = k_schedule(len(cand), fractions)
    for i, a_name in enumerate(names):
        for b_name in names[i + 1:]:
            A, B = attrs[a_name].array(), attrs[b_name].array()
            sub_a = A[cand] if cand else np.zeros(0)
            sub_b = B[cand] if cand else np.zeros(0)
            tau = M.kendall_tau(sub_a, sub_b) if len(cand) >= 2 else float("nan")
            rho = M.spearman(sub_a, sub_b) if len(cand) >= 2 else float("nan")
            for kk in ks:
                k = int(kk["k"])
                ta = EX.top_k(A, k, cand, by_absolute=by_absolute) if k else []
                tb = EX.top_k(B, k, cand, by_absolute=by_absolute) if k else []
                rows.append({
                    "instance_id": instance_id, "pair": f"{a_name}|{b_name}",
                    "explainer_a": a_name, "explainer_b": b_name,
                    "involves_random": int(REQUIRED_CONTROL in (
                        base_explainer(a_name), base_explainer(b_name))),
                    "k_frac": kk["k_frac"], "k": k, "n_candidates": len(cand),
                    "feature_agreement": feature_agreement(ta, tb),
                    "rank_agreement": rank_agreement(ta, tb),
                    "sign_agreement": sign_agreement(A, B, ta, tb),
                    "signed_rank_agreement": signed_rank_agreement(A, B, ta, tb),
                    "top_k_jaccard": M.top_k_jaccard(ta, tb),
                    "feature_agreement_chance": feature_agreement_chance(k, len(cand)),
                    "kendall_tau_b": tau, "spearman_rho": rho,
                    "is_implicit": int(is_implicit),
                })
    return rows


def gold_rationale_words(inst) -> list[int]:
    """
    The whitespace-word indices of the annotated `opinion` span.
    """
    return gold_rationale_detail(inst)[0]


def gold_rationale_detail(inst):
    """
    `gold_rationale_words` plus the `SpanMatch` that produced it.
    """
    return gold_word_mask_detail(inst.text, getattr(inst, "opinion", None))


def token_f1(pred: Sequence[int], gold: Sequence[int]) -> float | None:
    """Word-level F1 of a predicted rationale against the gold rationale."""
    P, G = set(map(int, pred)), set(map(int, gold))
    if not G:
        return None
    if not P:
        return 0.0
    tp = len(P & G)
    if tp == 0:
        return 0.0
    prec, rec = tp / len(P), tp / len(G)
    return 2 * prec * rec / (prec + rec)


def iou_f1(pred: Sequence[int], gold: Sequence[int]) -> float | None:
    """|P & G| / |P u G| -- ERASER's IOU, at word level over one instance."""
    P, G = set(map(int, pred)), set(map(int, gold))
    if not G:
        return None
    if not (P | G):
        return None
    return len(P & G) / len(P | G)


def rationale_auprc(scores: np.ndarray, gold: Sequence[int],
                    evaluated: Sequence[int]) -> float | None:
    idx = list(map(int, evaluated))
    if len(idx) < 2:
        return None
    y = np.array([1 if i in set(map(int, gold)) else 0 for i in idx], dtype=int)
    if y.sum() == 0 or y.sum() == len(y):
        return None
    s = np.asarray(scores, dtype=np.float64)[idx]
    if not np.isfinite(s).all():
        raise ValueError("rationale_auprc: non-finite attribution scores")
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, s))


def plausibility_rows(inst, attrs: dict[str, Attribution],
                      candidates: Sequence[int], fractions: Sequence[float],
                      *, by_absolute: bool = False) -> list[dict[str, Any]]:
    """
    Plausibility for every explainer, including `random`.

    `n_gold` and `n_gold_in_set` are recorded on every row: a plausibility score
    on a rationale that lies outside the evaluated set is a score the explainer
    could not have earned, and a reader must be able to see how often that
    happens rather than infer it.

    ONE ASYMMETRY, STATED RATHER THAN LEFT IMPLICIT: the fractional k schedule is
    derived from the size of the MASKABLE set in both evaluation sets, so that a
    given k means the same number of words in the `all_words` rows as in the
    `maskable` rows and the two are comparable cell for cell. The alternative --
    deriving k from each set's own size -- would make the `all_words` k larger by
    the width of the aspect span and the two sets would not be comparable, which
    is the only reason both are reported.
    """
    space = WordSpace.build(inst.text)
    gold, gold_match = gold_rationale_detail(inst)
    has_annotation = int(bool(str(getattr(inst, "opinion", "") or "").strip()))
    cand = list(candidates)
    rows: list[dict[str, Any]] = []
    ks = k_schedule(len(cand), fractions)
    for name in sorted(attrs):
        A = attrs[name].array()
        for set_name, evaluated in (("all_words", list(range(len(space)))),
                                    ("maskable", cand)):
            gold_in = [g for g in gold if g in set(evaluated)]
            k_gold = len(gold_in)
            top_gold_len = (EX.top_k(A, k_gold, evaluated, by_absolute=by_absolute)
                            if k_gold else [])
            base = {"instance_id": inst.instance_id, "explainer": name,
                    "evaluated_set": set_name, "n_evaluated": len(evaluated),
                    "n_words": len(space), "n_gold": len(gold),
                    "n_gold_in_set": len(gold_in),
                    "has_gold": int(bool(gold)),
                    "has_gold_annotation": has_annotation,
                    "gold_annotated_not_locatable": int(
                        bool(has_annotation) and not gold),
                    "gold_span_match_mode": gold_match.mode,
                    "gold_span_word_boundary": int(gold_match.mode == "word_boundary"),
                    "opinion_occurrences": gold_match.n_occurrences,
                    "is_implicit": int(inst.is_implicit_aspect)}
            rows.append({**base, "k_frac": None, "k": k_gold, "k_rule": "gold_length",
                         "token_f1": token_f1(top_gold_len, gold_in),
                         "iou_f1": iou_f1(top_gold_len, gold_in),
                         "auprc": rationale_auprc(A, gold_in, evaluated)})
            for kk in ks:
                k = int(kk["k"])
                top = EX.top_k(A, k, evaluated, by_absolute=by_absolute) if k else []
                rows.append({**base, "k_frac": kk["k_frac"], "k": k,
                             "k_rule": "fraction_of_maskable",
                             "token_f1": token_f1(top, gold_in),
                             "iou_f1": iou_f1(top, gold_in),
                             "auprc": None})
    return rows


def strata_of(row: dict[str, Any]) -> list[str]:
    return ["all", "implicit" if row.get("is_implicit") else "explicit"]


def summarise(rows: Iterable[dict[str, Any]], group_keys: Sequence[str],
              value_key: str = "value", min_n: int = 30) -> list[dict[str, Any]]:
    """
    Mean, sd and n per (stratum, *group_keys), with `admitted` printed rather
    than the group dropped.

    None values are COUNTED, not averaged: `n_defined` and `n_undefined` are
    separate columns, so a cell whose quantity is structurally undefined on most
    of its instances cannot look like a cell that measured a small number.
    """
    buckets: dict[tuple, list[float]] = {}
    undef: dict[tuple, int] = {}
    for r in rows:
        for stratum in strata_of(r):
            key = (stratum,) + tuple(r.get(k) for k in group_keys)
            v = r.get(value_key)
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                undef[key] = undef.get(key, 0) + 1
            else:
                buckets.setdefault(key, []).append(float(v))
    out: list[dict[str, Any]] = []
    for key in sorted(set(buckets) | set(undef), key=lambda t: tuple(map(str, t))):
        vals = buckets.get(key, [])
        row = {"stratum": key[0]}
        row.update({k: key[i + 1] for i, k in enumerate(group_keys)})
        row.update({
            "n_defined": len(vals), "n_undefined": undef.get(key, 0),
            "mean": float(np.mean(vals)) if vals else None,
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
            "median": float(np.median(vals)) if vals else None,
            "admitted": int(len(vals) >= int(min_n)), "min_group_n": int(min_n),
        })
        out.append(row)
    return out


def separation_from_random(summary_rows: Sequence[dict[str, Any]],
                           key: Sequence[str] = ("stratum", "axis", "operator",
                                                 "kind", "k_frac"),
                           ) -> list[dict[str, Any]]:
    """
    Explainer mean minus the random control's mean, cell by cell.
    """
    ctrl = {tuple(r.get(k) for k in key): r
            for r in summary_rows if r.get("explainer") == REQUIRED_CONTROL}
    out = []
    for r in summary_rows:
        if r.get("explainer") == REQUIRED_CONTROL:
            out.append({**r, "is_control": 1,
                        "random_mean": r.get("mean"),
                        "delta_vs_random": 0.0 if r.get("mean") is not None else None,
                        "random_cell_found": 1})
            continue
        c = ctrl.get(tuple(r.get(k) for k in key))
        out.append({**r, "is_control": 0,
                    "random_mean": None if c is None else c.get("mean"),
                    "delta_vs_random":
                        None if (c is None or c.get("mean") is None
                                 or r.get("mean") is None)
                        else float(r["mean"] - c["mean"]),
                    "random_cell_found": int(c is not None)})
    return out
