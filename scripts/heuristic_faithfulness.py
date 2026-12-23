"""Heuristic baselines (lexicon, position) under the explanation audit's erasure scorer."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts", ROOT / "analysis" / "reference_agreement"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from absa_xai import explain as EX
from absa_xai import faithfulness as FA
from absa_xai import provenance
from absa_xai import qc as QC
from absa_xai import round as R
from absa_xai import seal as SEAL
from absa_xai.dataset import load_split
from absa_xai.encoding import (_char_to_word, locate_span,
                              whitespace_words)

import _common as C
import explanation_audit as D

CFG_PATH = ROOT / "absa_xai" / "config" / "heuristic_faithfulness.yaml"
DRIVER_PATH = "scripts/heuristic_faithfulness.py"
EXPLAINERS = ("shap", "lime", "ig")
CONTROL = FA.REQUIRED_CONTROL
AXES = FA.AXES
DONE_MARKER = "DONE"

ROW_FILES = (("binding", "binding.csv"),
             ("meta", "instance_meta.csv"),
             ("faithfulness", "faithfulness.csv"))
assert ROW_FILES[-1][0] == D.RESUME_KEY_FAMILY


def load_configs(path: Path = CFG_PATH) -> tuple[dict, dict]:
    cfg = R.load_config(path)
    src_path = ROOT / cfg["source_round"]["config"]
    src = R.load_config(src_path)
    got, want = provenance.config_hash(src), str(cfg["source_round"]["config_hash"])
    if got != want:
        raise SystemExit(
            f"REFUSING: {src_path.name} hashes to {got}, but the explanation audit's stored rows were "
            f"written under config_hash {want}. must score on the explanation audit's settings, "
            f"and a moved source config means they are no longer known to be the explanation audit's.")
    return cfg, src


def scoring_cfg(cfg: dict, src: dict) -> dict:
    fc = dict(src["faithfulness"])
    ov = dict(cfg["heuristic_faithfulness"]["scoring_overrides"])
    unknown = sorted(set(ov) - {"operators", "soft_draws"})
    if unknown:
        raise SystemExit(f"REFUSING: scoring override(s) {unknown} would change the explanation audit's "
                         f"measurement, not merely remove work does not need")
    if fc.get("primary_operator") != "mask" or "mask" not in fc.get("operators", []):
        raise SystemExit("REFUSING: the explanation audit's primary operator is not `mask`")
    if list(ov.get("operators", ["mask"])) != ["mask"] or int(ov.get("soft_draws", 0)) != 0:
        raise SystemExit("REFUSING: the heuristic run is hard masking only (operators [mask], soft 0)")
    fc.update(ov)
    return fc


def build_stamp(cfg: dict) -> dict:
    """G4 provenance on every row: config/code hash, seed, timestamp, this driver."""
    hc = cfg["heuristic_faithfulness"]
    stamp = dict(provenance.stamp(cfg, seed=int(hc["tie_seed"])))
    stamp["driver_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    stamp["driver_path"] = DRIVER_PATH
    stamp["source_config_hash"] = str(cfg["source_round"]["config_hash"])
    stamp["code_hash_scope"] = "absa_xai/**/*.py ONLY -- driver_sha256 covers this script"
    return stamp


def write_env(out: Path, cfg: dict, extra: dict) -> Path:
    """One env snapshot per invocation, never overwritten (resume keeps history)."""
    snap = provenance.env_snapshot()
    snap.update({"config_hash": provenance.config_hash(cfg),
                 "code_hash": provenance.code_hash(), **extra})
    try:
        import torch
        snap["determinism_note"] = (
            "inference only; the model has no RNG at eval; tie draws are seeded per "
            "(instance, heuristic, draw); batch composition can move float32 "
            "probabilities at the ~1e-6 level, which the reproduction check measures")
        snap["torch_deterministic_algorithms"] = bool(
            torch.are_deterministic_algorithms_enabled())
    except ImportError:
        pass
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    p = out / f"env_{ts}.json"
    p.write_text(json.dumps(snap, indent=2, default=str), encoding="utf-8")
    return p


HEURISTICS = ("proximity", "lexicon_vader")


def aspect_word_ids(text: str, aspect: str | None) -> list[int]:
    """The aspect's word ids exactly as the agreement baselines located them
    (`extract_test_spans.py`: locate_span, then char -> whitespace word)."""
    if not aspect:
        return []
    m = locate_span(text, aspect)
    if not m.found:
        return []
    return [int(i) for i in _char_to_word(whitespace_words(text), m.start, m.end)]


def raw_heuristic_scores(name: str, words: Sequence[str], aspect_ids: Sequence[int],
                         lex: dict[str, float]) -> np.ndarray:
    """The baseline's raw score vector over ALL words (higher = more important).

    proximity: `_common.proximity_scores(include_aspect=False)`, the aspect-excluded
    footing t04 uses as primary; with no located aspect (every implicit instance)
    it returns None and the ranking is all-tied, i.e. the random control.
    lexicon_vader: `_common.lexicon_scores`, |mean valence|, 0 off-lexicon.
    """
    if name == "proximity":
        s = C.proximity_scores(len(words), aspect_ids, include_aspect=False)
        return np.zeros(len(words), dtype=np.float64) if s is None else s
    if name == "lexicon_vader":
        return C.lexicon_scores(words, lex)
    raise KeyError(f"unknown heuristic {name!r}; known {HEURISTICS}")


def break_ties(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A vector with the SAME order between distinct scores and a uniformly random
    order inside every tie.

    dense rank (0, 1, 2, ... over the distinct values, ascending) + 0.5 * U[0, 1):
    two distinct values are at least 1 apart in dense rank and the jitter is below
    0.5, so no jitter can cross a distinct-value gap; inside a tie the order is
    that of i.i.d. uniforms, i.e. a uniform random permutation. `top_k` then picks
    the same strictly-above words as before and a uniform subset of the tie.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.size and not np.isfinite(s).all():
        raise ValueError("break_ties: non-finite heuristic score")
    dense = np.searchsorted(np.unique(s), s).astype(np.float64)
    return dense + 0.5 * rng.random(s.shape[0])


def tie_draw_seed(base_seed: int, instance_id: str, heuristic: str, draw: int) -> int:
    """Per-(instance, heuristic, draw) seed, blake2b-derived (survives processes)."""
    return EX.derive_seed(int(base_seed), str(instance_id), str(heuristic),
                          "tie_draw", str(int(draw)))


def heuristic_attributions(instance_id: str, words: Sequence[str],
                           aspect_ids: Sequence[int], name: str,
                           lex: dict[str, float], pred: int, pred_prob: float,
                           base_seed: int, n_draws: int) -> list[EX.Attribution]:
    raw = raw_heuristic_scores(name, words, aspect_ids, lex)
    out: list[EX.Attribution] = []
    for d in range(int(n_draws)):
        sd = tie_draw_seed(base_seed, instance_id, name, d)
        s = break_ties(raw, np.random.default_rng(sd))
        out.append(EX.Attribution(
            instance_id=instance_id, explainer=name, seed=sd, n_words=len(words),
            scores=[float(x) for x in s], pred=int(pred), pred_prob=float(pred_prob),
            elapsed_s=0.0, n_forward_rows=0, aligned=True,
            align_note="model-free heuristic; ties broken by a seeded uniform draw",
            meta={"heuristic": name, "tie_draw": d}))
    return out


def tie_telemetry(raw: np.ndarray, cand: Sequence[int],
                  fractions: Sequence[float]) -> dict[str, Any]:
    """G7 for a heuristic: is the ranking informative, and how often does the top-k
    set at each k depend on the tie-break (the k-th score is shared by more
    candidates than there are slots left)?"""
    c = np.asarray(raw, dtype=np.float64)[list(cand)] if len(cand) else np.zeros(0)
    n_distinct = int(len(np.unique(c)))
    out: dict[str, Any] = {"n_distinct": n_distinct,
                           "nondegenerate": int(n_distinct > 1)}
    order = np.sort(c)[::-1]
    for ks in FA.k_schedule(len(cand), fractions):
        k = int(ks["k"])
        key = f"tie_at_k_{ks['k_frac']}"
        if k <= 0:
            out[key] = None
            continue
        t = order[k - 1]
        n_above, n_tied = int((c > t).sum()), int((c == t).sum())
        out[key] = int(n_tied > k - n_above)
    return out


def stored_attributions(entry: dict[str, Any], instance_id: str) -> dict[str, Any]:
    def mk(name: str, arr: np.ndarray, d: int) -> EX.Attribution:
        return EX.Attribution(
            instance_id=instance_id, explainer=name, seed=-1,
            n_words=int(entry["n_words"]), scores=[float(x) for x in arr],
            pred=int(entry["pred"]), pred_prob=float(entry["pred_prob"]),
            elapsed_s=0.0, n_forward_rows=0, aligned=True,
            align_note="The explanation audit stored attribution (attributions.jsonl)",
            meta={"source": "r3_stored", "attr_draw": d})
    out: dict[str, Any] = {e: mk(e, entry[e], 0) for e in EXPLAINERS}
    out[CONTROL] = [mk(CONTROL, a, d) for d, a in enumerate(entry["random"])]
    return out


def score_one(clf, inst, base_attrs: dict[str, Any], pred_ref: int,
              pred_prob_ref: float, fcfg: dict, hc: dict, lex: dict[str, float],
              role_of_base: str) -> dict[str, list[dict[str, Any]]]:
    """Heuristics + `base_attrs` through ONE `score_instance` call.
    """
    space = EX.WordSpace.build(inst.text)
    cand = EX.maskable_words(clf, inst, space, bool(fcfg.get("exclude_aspect", True)))
    asp = aspect_word_ids(inst.text, inst.aspect)
    attrs = dict(base_attrs)
    meta: dict[str, Any] = {}
    for h in hc["heuristics"]:
        attrs[h] = heuristic_attributions(
            inst.instance_id, space.words, asp, h, lex, pred_ref, pred_prob_ref,
            int(hc["tie_seed"]), int(hc["tie_draws"]))
        tel = tie_telemetry(raw_heuristic_scores(h, space.words, asp, lex), cand,
                            fcfg["k_fractions"])
        meta.update({f"{h}__{k}": v for k, v in tel.items()})
    sc = FA.score_instance(clf, inst, attrs, fcfg)
    pred_now, probs_now = clf.predict_one(inst.text, inst.aspect)
    stratum = "implicit" if inst.is_implicit_aspect else "explicit"
    tag = {"stratum": stratum, "review_id": inst.review_id}

    def role(e: str) -> str:
        return "heuristic" if e in hc["heuristics"] else role_of_base

    faith = [{**r, **tag, "method_role": role(r["explainer"])}
             for r in sc["faithfulness"]
             if r["operator"] == "mask" and r["kind"] in ("hard", "aopc",
                                                         "aopc_nondegenerate")]
    bind = [{**r, **tag, "method_role": role(r["explainer"])} for r in sc["binding"]]
    excluded = set(range(len(space))) - set(cand)
    meta_row = {
        "instance_id": inst.instance_id, **tag,
        "n_words": len(space), "n_maskable": len(cand),
        "pred_ref": int(pred_ref), "pred_now": int(pred_now),
        "pred_prob_ref": float(pred_prob_ref),
        "p_full_now": float(probs_now[int(pred_ref)]),
        "abs_p_full_diff": abs(float(probs_now[int(pred_ref)]) - float(pred_prob_ref)),
        "aspect_located": int(bool(asp)),
        "aspect_ids_match_maskable": int(set(asp) == excluded),
        **meta,
    }
    return {"binding": bind, "meta": [meta_row], "faithfulness": faith}


def opening_identity(cfg: dict, src: dict) -> dict[str, Any]:
    return {"round_config": CFG_PATH.relative_to(ROOT).as_posix(),
            "round_config_hash": provenance.config_hash(cfg),
            "source_config_hash": provenance.config_hash(src),
            "harness": DRIVER_PATH,
            "harness_sha256": provenance.sha256_file(Path(__file__).resolve()),
            "common_sha256": provenance.sha256_file(Path(C.__file__).resolve()),
            "explanation_audit_sha256": provenance.sha256_file(Path(D.__file__).resolve())}






def pilot_out(cfg: dict) -> Path:
    return ROOT / cfg["heuristic_faithfulness"]["pilot"]["out_dir"]












def champion_paths(src: dict) -> dict[str, str]:
    ch = R.resolve_champion(src)
    ckpt = Path(ch["checkpoint"])
    preds = (ROOT / str(src["champion"]["records_dir"]) / "headline" / "preds"
             / f"{ch['arm']}_seed{ch['seed']}.csv")
    if not preds.exists():
        raise SystemExit(f"REFUSING: champion predictions not found at {preds}")
    return {"checkpoint": ckpt.relative_to(ROOT).as_posix(),
            "preds_csv": preds.relative_to(ROOT).as_posix()}




def pilot_instances(cfg: dict, n: int) -> list:
    import pandas as pd
    hc = cfg["heuristic_faithfulness"]
    smoke = set(pd.read_csv(ROOT / cfg["source_round"]["smoke_val_rows"],
                            usecols=["instance_id"]).instance_id)
    val = load_split(ROOT / "data" / "processed" / "val.csv")
    first = [i for i in val if i.instance_id in smoke]
    rest = [i for i in val if i.instance_id not in smoke]
    extra = D.explore_subsample(rest, max(0, n - len(first)),
                                int(hc["pilot"]["sample_seed"]))
    return first + list(extra)


def stage_score(args, cfg: dict, src: dict) -> int:
    hc = cfg["heuristic_faithfulness"]
    fcfg = scoring_cfg(cfg, src)
    sealed = args.split == "test"
    round_id = str(cfg["preregistration"]["round_id"])
    if sealed:
        if args.limit:
            print("REFUSING: --limit is for validation smoke runs only.", file=sys.stderr)
            return 2
    out = ROOT / (cfg["out_dir"] if sealed else hc["pilot"]["out_dir"])
    if sealed:
        R.refuse_write_into_closed_round(out, "the heuristic test run")
    elif (out / "rows").exists():
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        (out / "rows").rename(out / f"rows_superseded_{ts}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows").mkdir(exist_ok=True)
    stamp = build_stamp(cfg)
    lex = C.load_vader_lexicon()
    from importlib.metadata import version
    env_extra = {"driver_sha256": stamp["driver_sha256"],
                 "source_config_hash": stamp["source_config_hash"],
                 "vaderSentiment_version": version("vaderSentiment"),
                 "vader_lexicon_sha256": provenance.sha256_file(C.vader_lexicon_path()),
                 "split": args.split}
    print(f"=== heuristic faithfulness -- score, split {args.split} ===")
    print(f"  code_hash {stamp['code_hash']}  config_hash {stamp['config_hash']}  "
          f"driver {stamp['driver_sha256']}")
    print(f"  k_fractions {fcfg['k_fractions']}  operators {fcfg['operators']}  "
          f"exclude_aspect {fcfg['exclude_aspect']}  rank_by_absolute "
          f"{fcfg['rank_by_absolute']}  tie_draws {hc['tie_draws']}")
    print(f"  wrote {write_env(out, cfg, env_extra).name}")

    if not args.skip_qc:
        results, ok = QC.run(["G0", "G1", "G2", "G4", "G12"])
        for r in results:
            print(f"  [{r.status}] {r.gate}: {r.message}")
        if not ok:
            print("REFUSING TO START: a QC gate is red.", file=sys.stderr)
            return 2

    entries: dict[str, Any] = {}
    if sealed:
        for key in ("attributions", "faithfulness_rows"):
            p = ROOT / cfg["source_round"][key]
            if not p.exists():
                print(f"REFUSING: the explanation audit artefact missing: {p}", file=sys.stderr)
                return 2
        entries = C.load_attributions()
        if len(entries) != int(cfg["source_round"]["expected_n_test"]):
            print(f"REFUSING: the explanation audit stored attributions cover {len(entries)} instances, "
                  f"expected {cfg['source_round']['expected_n_test']}", file=sys.stderr)
            return 2
        print(f"  the explanation audit stored attributions: {len(entries)} instances")
    with SEAL.SealGuard():
        _, clf = D.load_champion(src)

    seal_action = "none -- validation run; the test split is not read"
    if sealed:
        g2 = QC.g2_test_seal(str(hc["seal_stage"]))
        print(f"  [{g2.status}] G2: {g2.message}")
        if g2.status != QC.GREEN:
            print("REFUSING: the test split is not built. Nothing was read.",
                  file=sys.stderr)
            return 2
        seal_action = "test split read"
        guard_cm = SEAL.open_one_family(
            "edurabsa",
            reason=(f"{hc['seal_stage']}: heuristic faithfulness on the test split, "
                    f"through the explanation audit's scorer and checkpoint"))
    else:
        guard_cm = SEAL.SealGuard()

    file_done = {key: D.done_ids(out / "rows" / fname) for key, fname in ROW_FILES}
    already = set.intersection(*file_done.values())
    t0 = time.time()
    with guard_cm as guard:
        if sealed:
            instances = load_split(ROOT / "data" / "processed" / "test.csv")
            ids = {i.instance_id for i in instances}
            if ids != set(entries):
                print(f"STOPPING: test ids and the explanation audit's stored ids differ "
                      f"({len(ids ^ set(entries))} symmetric difference). Pairing "
                      f"would be undefined.", file=sys.stderr)
                return 3
        else:
            n = int(args.limit or hc["pilot"]["n_instances"])
            instances = pilot_instances(cfg, n)
        n_impl = sum(1 for i in instances if i.is_implicit_aspect)
        print(f"  {args.split}: {len(instances)} instances ({len(instances) - n_impl} "
              f"explicit / {n_impl} implicit), "
              f"{len({i.review_id for i in instances})} reviews")
        if already:
            print(f"  RESUMING: {len(already)} instance(s) already in all row files")
        todo = [i for i in instances if i.instance_id not in already]
        rand_cfg = {"explainers": [CONTROL], "explainer_config": {},
                    "faithfulness": {"control_draws": src["faithfulness"]["control_draws"]}}
        for n_done, inst in enumerate(todo, 1):
            if sealed:
                e = entries[inst.instance_id]
                base = stored_attributions(e, inst.instance_id)
                pred_ref, prob_ref, role = int(e["pred"]), float(e["pred_prob"]), \
                    "rescored_r3"
            else:
                base = D.explain_all(clf, inst, rand_cfg, int(src["explainer_seed"]))
                a0 = base[CONTROL][0]
                pred_ref, prob_ref, role = int(a0.pred), float(a0.pred_prob), \
                    "regenerated_control"
            scored = score_one(clf, inst, base, pred_ref, prob_ref, fcfg, hc, lex, role)
            D.append_instance_rows(out / "rows", ROW_FILES, file_done, scored, {},
                                   stamp, inst.instance_id)
            if n_done % 250 == 0 or n_done == len(todo):
                el = time.time() - t0
                print(f"    {n_done}/{len(todo)} instances, {el/60:.1f} min "
                      f"(projected {el/n_done*len(todo)/3600:.2f} h)")
        summary = {
            "provenance": stamp, "round": cfg["round"], "round_id": round_id,
            "split": args.split, "n_instances": len(instances),
            "n_explicit": len(instances) - n_impl, "n_implicit": n_impl,
            "n_scored_this_invocation": len(todo),
            "heuristics": hc["heuristics"], "tie_draws": hc["tie_draws"],
            "k_fractions": fcfg["k_fractions"], "operators": fcfg["operators"],
            "elapsed_hours": (time.time() - t0) / 3600.0,
            "is_evidence_of": cfg["is_evidence_of"],
            "is_not_evidence_of": cfg["is_not_evidence_of"],
            "seal_action": seal_action,
            "seal": guard.record() if sealed else {"evaluation_stage": False},
        }
    D.write_json(out / "EVAL_SUMMARY.json", summary)
    if sealed:
        comp = QC.record_seal_completion(str(hc["seal_stage"]), round_id=round_id)
        summary["seal_completion"] = comp
        D.write_json(out / "EVAL_SUMMARY.json", summary)
    print(f"  wrote {(out / 'EVAL_SUMMARY.json').relative_to(ROOT).as_posix()}")
    return 0


def cell_of(kind: str, k_frac: Any) -> str:
    """A k fraction as text ('0.05', ...) for hard rows; 'aopc' for the AOPC row."""
    return "aopc" if kind == "aopc" else f"{float(k_frac):g}"


def wide_values(rows, methods: Sequence[str]):
    """(instance_id, axis, cell) x method -> value, from faithfulness rows (hard and
    aopc kinds only). Raises on a duplicate key: a duplicate would be silently
    averaged by a pivot and double-weighted nowhere visible."""
    import pandas as pd
    d = rows[(rows.operator == "mask") & rows.kind.isin(["hard", "aopc"])
             & rows.explainer.isin(list(methods))].copy()
    d["cell"] = [cell_of(k, f) for k, f in zip(d.kind, d.k_frac)]
    key = ["instance_id", "axis", "cell", "explainer"]
    if d.duplicated(key).any():
        raise RuntimeError(f"duplicate faithfulness rows: "
                           f"{d[d.duplicated(key)].head(3)[key].to_dict('records')}")
    w = d.pivot(index=["instance_id", "axis", "cell"], columns="explainer",
                values="value")
    return w.reindex(columns=list(methods)).astype(float)


def k_table(rows, methods: Sequence[str]):
    """(instance_id, axis, k_frac) -> (k, n_maskable) per method, hard rows only."""
    d = rows[(rows.operator == "mask") & (rows.kind == "hard")
             & rows.explainer.isin(list(methods))].copy()
    d["cell"] = [cell_of("hard", f) for f in d.k_frac]
    return d.set_index(["instance_id", "axis", "cell", "explainer"])[["k", "n_maskable"]]


def load_r3_rows(path: Path, ids: set[str]):
    import pandas as pd
    use = ["instance_id", "explainer", "operator", "axis", "kind", "k_frac", "value",
           "k", "n_maskable", "p_full"]
    parts = []
    for ch in pd.read_csv(path, usecols=use, chunksize=300000):
        parts.append(ch[(ch.operator == "mask") & ch.kind.isin(["hard", "aopc"])
                        & ch.instance_id.isin(ids)])
    return pd.concat(parts, ignore_index=True)


def reproduction(own, ref, meta, methods: Sequence[str], tol: float) -> dict[str, Any]:
    wo, wr = wide_values(own, methods), wide_values(ref, methods)
    wo, wr = wo.align(wr, join="outer")
    rep: dict[str, Any] = {"tolerance": tol, "methods": list(methods),
                           "n_cells_compared": int(len(wo))}
    worst = 0.0
    for m in methods:
        a, b = wo[m], wr[m]
        one_side = a.isna() ^ b.isna()
        both = a.notna() & b.notna()
        diff = (a[both] - b[both]).abs()
        rep[f"max_abs_diff_{m}"] = float(diff.max()) if len(diff) else None
        rep[f"n_missing_{m}"] = int(one_side.sum())
        rep[f"n_both_undefined_{m}"] = int((a.isna() & b.isna()).sum())
        if len(diff):
            worst = max(worst, float(diff.max()))
        if one_side.any():
            worst = np.inf
    rep["max_abs_diff_all"] = worst
    ko = k_table(own, list(HEURISTICS))
    kr = k_table(ref, [CONTROL]).droplevel("explainer")
    n_k_bad = n_m_bad = n_k_cmp = 0
    for h in HEURISTICS:
        kh = ko.xs(h, level="explainer")
        j = kh.join(kr, how="outer", lsuffix="_h", rsuffix="_r3")
        n_k_cmp += len(j)
        n_k_bad += int((j.k_h != j.k_r3).sum())
        n_m_bad += int((j.n_maskable_h != j.n_maskable_r3).sum())
    rep.update({"n_k_compared": n_k_cmp, "n_k_mismatch": n_k_bad,
                "n_maskable_mismatch": n_m_bad,
                "n_pred_mismatch": int((meta.pred_now != meta.pred_ref).sum()),
                "max_abs_p_full_diff": float(meta.abs_p_full_diff.max())})
    rep["ok"] = bool(worst <= tol and n_k_bad == 0 and n_m_bad == 0
                     and rep["n_pred_mismatch"] == 0)
    return rep


def review_ids_int(values) -> np.ndarray:
    out = []
    for v in values:
        s = str(v).strip()
        if not s.isdigit():
            raise ValueError(f"review_id {v!r} is not an integer id")
        out.append(int(s))
    return np.asarray(out, dtype=np.int64)


class ClusteredMean:

    def __init__(self, review_ids: np.ndarray, n_resamples: int, seed: int,
                 alpha: float) -> None:
        self.ids = np.asarray(review_ids)
        self.B, self.seed, self.alpha = int(n_resamples), int(seed), float(alpha)
        self._cache: dict[bytes, tuple[np.ndarray, np.ndarray, int]] = {}

    def __call__(self, values: np.ndarray) -> dict[str, Any]:
        v = np.asarray(values, dtype=np.float64)
        ok = np.isfinite(v)
        key = np.packbits(ok).tobytes()
        if key not in self._cache:
            ids = self.ids[ok]
            C.assert_matches_registered(ids, v[ok], self.seed)
            uniq, inv, W = C.cluster_count_matrix(ids, self.B, self.seed)
            self._cache[key] = (inv, W, len(uniq))
        inv, W, n_rev = self._cache[key]
        x = v[ok]
        lo, hi = C.pct_ci(C.mean_replicates(W, inv, x), self.alpha)
        return {"point": float(x.mean()), "ci_lo": lo, "ci_hi": hi,
                "n_instances": int(ok.sum()), "n_undefined": int((~ok).sum()),
                "n_reviews": int(n_rev)}


DIRECTION = {"comprehensiveness": "higher = more faithful (p_full - p_masked)",
             "sufficiency": "LOWER = more faithful (p_full - p_kept)"}


def report_role(contrast: str, cell: str) -> str:
    if contrast == "level":
        return "descriptive"
    return "primary" if cell == "aopc" else "appendix"


def contrast_rows(wide, meta, heuristics: Sequence[str], explainers: Sequence[str],
                  boot: dict) -> list[dict[str, Any]]:
    """Levels, heuristic - random margins, and explainer - heuristic differences,
    per (stratum, axis, cell). `wide` is indexed (instance_id, axis, cell) with one
    column per method; `meta` maps instance_id -> stratum, review_id."""
    rows: list[dict[str, Any]] = []
    m = meta.set_index("instance_id")
    for stratum in ("explicit", "implicit"):
        sid = m.index[m.stratum == stratum]
        if not len(sid):
            continue
        cm = ClusteredMean(review_ids_int(m.loc[sid, "review_id"]),
                           boot["n_resamples"], boot["seed"], boot["alpha"])
        for axis in AXES:
            for cell in sorted({c for _, a, c in wide.index if a == axis},
                               key=lambda c: (c == "aopc", c)):
                sub = wide.xs((axis, cell), level=("axis", "cell")).reindex(sid)
                common = {"stratum": stratum, "axis": axis, "cell": cell,
                          "direction": DIRECTION[axis],
                          "bootstrap_B": boot["n_resamples"],
                          "bootstrap_seed": boot["seed"], "alpha": boot["alpha"]}

                def note(*methods: str, contrast: str) -> dict[str, Any]:
                    random_by_construction = (stratum == "implicit"
                                              and "proximity" in methods)
                    role = report_role(contrast, cell)
                    return {"report_role": role,
                            "primary": int(role == "primary"
                                           and not random_by_construction),
                            "read_as_result": int(not random_by_construction),
                            "note": ("proximity has no aspect term on implicit "
                                     "instances: all words tie, so it IS the random "
                                     "control by construction"
                                     if random_by_construction else "")}

                for meth in (*heuristics, *explainers, CONTROL):
                    if meth not in sub:
                        continue
                    rows.append({**common, "contrast": "level", "method": meth,
                                 "minus": "", **cm(sub[meth].to_numpy()),
                                 **note(meth, contrast="level")})
                for h in heuristics:
                    rows.append({**common, "contrast": "heuristic_minus_random",
                                 "method": h, "minus": CONTROL,
                                 **cm((sub[h] - sub[CONTROL]).to_numpy()),
                                 **note(h, contrast="heuristic_minus_random")})
                for e in explainers:
                    if e not in sub:
                        continue
                    for h in heuristics:
                        rows.append({**common, "contrast": "explainer_minus_heuristic",
                                     "method": e, "minus": h,
                                     **cm((sub[e] - sub[h]).to_numpy()),
                                     **note(h, contrast="explainer_minus_heuristic")})
    return rows


def telemetry(meta, binding, own, heuristics: Sequence[str],
              fractions: Sequence[float], min_changed: float) -> dict[str, Any]:
    """G7 binding fractions per heuristic and stratum."""
    tel: dict[str, Any] = {"min_changed_fraction": min_changed, "by": {}}
    g7a_ok = True
    for stratum in ("explicit", "implicit"):
        ms = meta[meta.stratum == stratum]
        if not len(ms):
            continue
        block: dict[str, Any] = {
            "n_instances": int(len(ms)),
            "aspect_located_fraction": float(ms.aspect_located.mean()),
            "aspect_ids_match_maskable_fraction": float(ms.aspect_ids_match_maskable.mean()),
            "n_maskable_zero": int((ms.n_maskable == 0).sum())}
        hard = own[(own.kind == "hard") & (own.stratum == stratum)
                   & (own.explainer == heuristics[0]) & (own.axis == AXES[0])]
        block["share_k_ge_n_maskable"] = {
            f"{f:g}": float(hard[hard.k_frac == f].k_ge_n_maskable.mean())
            for f in fractions}
        for h in heuristics:
            b = binding[(binding.explainer == h) & (binding.stratum == stratum)]
            changed = {f"{f:g}": float(b[b.k_frac == f].changed.mean())
                       for f in fractions}
            ties = {f"{f:g}": float(ms[f"{h}__tie_at_k_{f}"].dropna().mean())
                    for f in fractions}
            block[h] = {"nondegenerate_fraction": float(ms[f"{h}__nondegenerate"].mean()),
                        "changed_fraction": changed,
                        "tie_decides_topk_fraction": ties}
            if min(changed.values()) < min_changed:
                g7a_ok = False
        tel["by"][stratum] = block
    tel["g7a_changed_floor_ok"] = g7a_ok
    return tel


def smoke_reference(cfg: dict, ids: set[str]):
    import pandas as pd
    d = pd.read_csv(ROOT / cfg["source_round"]["smoke_val_rows"])
    return d[d.instance_id.isin(ids) & (d.explainer == CONTROL)]


def stage_analyse(args, cfg: dict, src: dict) -> int:
    import pandas as pd
    hc = cfg["heuristic_faithfulness"]
    sealed = args.split == "test"
    out = ROOT / (cfg["out_dir"] if sealed else hc["pilot"]["out_dir"])
    if sealed:
        R.refuse_write_into_closed_round(out, "the heuristic analysis")
    rows_dir = out / "rows"
    own = pd.read_csv(rows_dir / "faithfulness.csv")
    meta = pd.read_csv(rows_dir / "instance_meta.csv", dtype={"review_id": str})
    binding = pd.read_csv(rows_dir / "binding.csv")
    for name, df in (("faithfulness", own), ("instance_meta", meta), ("binding", binding)):
        key = ["instance_id"] if name == "instance_meta" else None
        if key and df.duplicated(key).any():
            print(f"STOPPING: duplicate rows in {name}.csv", file=sys.stderr)
            return 3
    if sealed:
        sr = cfg["source_round"]
        got = (meta.instance_id.nunique(), int((meta.stratum == "explicit").sum()),
               int((meta.stratum == "implicit").sum()))
        want = (int(sr["expected_n_test"]), int(sr["expected_n_explicit"]),
                int(sr["expected_n_implicit"]))
        if got != want:
            print(f"STOPPING: scored instances (total, explicit, implicit) = {got}, "
                  f"expected {want}. A partial row set is not the round.",
                  file=sys.stderr)
            return 3
    heur = list(hc["heuristics"])
    fractions = list(src["faithfulness"]["k_fractions"])
    tol = float(hc["reproduction"]["max_abs_value_diff"])
    ids = set(meta.instance_id)
    if sealed:
        ref = load_r3_rows(ROOT / cfg["source_round"]["faithfulness_rows"], ids)
        if set(ref.instance_id) != ids:
            print("STOPPING: the explanation audit stored rows do not cover every scored instance",
                  file=sys.stderr)
            return 3
        rescored = list(cfg["source_round"]["rescore_stored"])
        rep = reproduction(own, ref, meta, rescored, tol)
        explainers = list(EXPLAINERS)
        wide = wide_values(own, heur).join(
            wide_values(ref, [*EXPLAINERS, CONTROL]), how="inner")
    else:
        ref = smoke_reference(cfg, ids)
        smoke_ids = set(ref.instance_id)
        own_smoke = own[own.instance_id.isin(smoke_ids)]
        rep = reproduction(own_smoke, ref, meta[meta.instance_id.isin(smoke_ids)],
                           [CONTROL], tol)
        rep["scope"] = (f"the explanation audit's {len(smoke_ids)} smoke-validation instances; the "
                        f"control regenerated with the explanation audit's seed derivation")
        explainers = []
        wide = wide_values(own, [*heur, CONTROL])
    n_expected = len(ids) * len(AXES) * (len(fractions) + 1)
    if len(wide) != n_expected:
        print(f"STOPPING: paired table has {len(wide)} cells, expected {n_expected}",
              file=sys.stderr)
        return 3
    boot = dict(hc["bootstrap"])
    stamp = build_stamp(cfg)
    rows = contrast_rows(wide, meta, heur, explainers, boot)
    summ = out / "summary"
    summ.mkdir(exist_ok=True)
    D.write_csv_fresh(summ / "heuristic_faithfulness_contrasts.csv", rows, stamp)
    tel = telemetry(meta, binding, own, heur, fractions,
                    float(hc["pilot"]["min_changed_fraction"]))
    D.write_json(summ / "reproduction.json", {"provenance": stamp, **rep})
    D.write_json(summ / "g7_telemetry.json", {"provenance": stamp, **tel})
    print(f"  reproduction: ok={rep['ok']}  max|diff| {rep['max_abs_diff_all']:.3g} "
          f"(tol {tol})  k mismatches {rep['n_k_mismatch']}  maskable mismatches "
          f"{rep['n_maskable_mismatch']}  pred mismatches {rep['n_pred_mismatch']}")
    print(f"  G7: {json.dumps(tel['by'], indent=1)}")
    print(f"  wrote {len(rows)} contrast rows -> "
          f"{(summ / 'heuristic_faithfulness_contrasts.csv').as_posix()}")
    if not rep["ok"]:
        print("REPRODUCTION FAILED: the re-scored the explanation audit attributions do not reproduce the explanation audit's "
              "stored values (or k / maskable set / prediction differ). The pairing "
              "is not licensed; DONE must be withheld.", file=sys.stderr)
        return 4
    if not sealed and not tel["g7a_changed_floor_ok"]:
        print("G7a: a heuristic's changed fraction is below the floor.", file=sys.stderr)
        return 5
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="heuristic baselines under erasure")
    ap.add_argument("--stage", required=True,
                    choices=["score", "analyse", "paths"])
    ap.add_argument("--split", choices=["val", "test"],
                    help="required for --stage score and analyse")
    ap.add_argument("--limit", type=int, default=0,
                    help="validation only: number of instances")
    ap.add_argument("--skip-qc", action="store_true", help="validation only")
    args = ap.parse_args(argv)
    cfg, src = load_configs()
    if args.stage == "paths":
        print(json.dumps(champion_paths(src)))
        return 0
    if args.split is None:
        ap.error("--split is required for --stage score and analyse")
    if args.stage == "score":
        return stage_score(args, cfg, src)
    return stage_analyse(args, cfg, src)


if __name__ == "__main__":
    sys.exit(main())
