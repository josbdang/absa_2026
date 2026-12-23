from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa_xai import chance as CH
from absa_xai import convergence as CV
from absa_xai import explain as EX
from absa_xai import faithfulness as FA
from absa_xai import provenance
from absa_xai import output_lock as RV
from absa_xai.dataset import load_split
from absa_xai.seal import SealGuard

CFG_PATH = ROOT / "absa_xai" / "config" / "explainer_adequacy.yaml"


def le_or_fail(x, bound: float) -> bool:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(v) and v <= float(bound))


def ge_or_fail(x, bound: float) -> bool:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(v) and v >= float(bound))


def shap_floor_fraction(n_words: list[int], max_evals: int) -> float:
    if not n_words:
        return float("nan")
    return float(np.mean([2 * max(int(n), 1) + 1 > int(max_evals) for n in n_words]))

def load_config(path: Path) -> dict:
    """utf-8-sig (a BOM from a Windows editor must not break the load); a mapping."""
    import yaml
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict) or "round_dir" not in cfg:
        raise SystemExit(f"{path}: not an explainer-adequacy config (no round_dir)")
    return cfg
DRIVER_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def stamp(cfg: dict) -> dict[str, Any]:
    s = dict(provenance.stamp(cfg, seed=int(cfg["sample"]["sample_seed"])))
    s["driver_sha256"] = DRIVER_SHA
    return s


def out_dir(args, cfg: dict) -> Path:
    if args.out:
        p = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    else:
        p = ROOT / ("runs_smoke" if getattr(args, "limit", 0) else "runs") / str(cfg["round_dir"])
    return RV.refuse_results_main_revision(p)


def write_env(out: Path, cfg: dict, extra: dict) -> None:
    snap = provenance.env_snapshot()
    snap.update({"config_hash": provenance.config_hash(cfg),
                 "code_hash": provenance.code_hash(), "driver_sha256": DRIVER_SHA,
                 "code_hash_scope": "absa_xai/**/*.py only; driver_sha256 covers this script",
                 **extra})
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"env_{ts}.json").write_text(json.dumps(snap, indent=2, default=str),
                                        encoding="utf-8")


def sample_instances(cfg: dict, limit: int | None = None) -> list:
    sc = cfg["sample"]
    if sc["split"] != "val":
        raise SystemExit("REFUSING: the explainer-adequacy study runs on validation only (G2).")
    val = load_split(ROOT / "data" / "processed" / "val.csv")

    def key(i):
        return hashlib.blake2b(f"{sc['sample_seed']}|{i.instance_id}".encode(),
                               digest_size=8).hexdigest()
    exp = sorted([i for i in val if not i.is_implicit_aspect and i.text.split()], key=key)
    imp = sorted([i for i in val if i.is_implicit_aspect and i.text.split()], key=key)
    exp = exp[:int(sc["explicit_n"])]
    imp = imp if sc.get("implicit_n") in (None, 0) else imp[:int(sc["implicit_n"])]
    if limit:
        half = max(1, limit // 2)
        exp, imp = exp[:half], imp[:max(1, limit - half)]
    return exp + imp


def load_clf(cfg: dict):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ck = ROOT / cfg["champion"]["checkpoint"]
    tok = AutoTokenizer.from_pretrained(str(ck))
    model = AutoModelForSequenceClassification.from_pretrained(str(ck), dtype=torch.float32)
    dtypes = sorted({str(p.dtype) for p in model.parameters()})
    if dtypes != ["torch.float32"]:
        raise SystemExit(f"REFUSING: champion parameters are {dtypes}, not float32 only")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()
    clf = EX.AspectClassifier(model, tok, max_length=int(cfg["champion"]["max_length"]),
                              batch_size=int(cfg["champion"]["batch_size"]), device=dev)
    return clf, {"param_dtypes": dtypes, "device": str(dev)}


def done_ids(path: Path, key: str = "instance_id") -> set[str]:
    if not path.exists():
        return set()
    if path.suffix == ".jsonl":
        return {json.loads(l)[key] for l in path.read_text(encoding="utf-8").splitlines() if l}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r[key] for r in csv.DictReader(fh)}


def ig_audit(clf, inst, pred: int, n_steps: int, cfg: dict) -> tuple[list[float], dict]:
    """Word scores + the completeness audit, from ONE production IG call."""
    import torch

    view = clf.require_alignment(clf.view(inst.text, inst.aspect), "ig_audit")
    icfg = cfg["explainers"]["ig"]
    seen: set[str] = set()
    hook = clf.model.get_input_embeddings().register_forward_hook(
        lambda m, i, o: seen.add(str(o.dtype)))
    try:
        r = EX.ig_token_attributions(clf, view, pred, {
            "n_steps": n_steps, "internal_batch_size": icfg["internal_batch_size"],
            "method": icfg["method"]})
    finally:
        hook.remove()
    with torch.no_grad():
        fx = float(r["forward"](r["ids"], *r["add_args"])[0, pred])
        fb = float(r["forward"](r["base"], *r["add_args"])[0, pred])
    tok = r["tok"]
    n = len(inst.text.split())
    text_pos = set(view.text_positions)
    words = np.zeros(n)
    unmapped, n_unmapped = 0.0, 0
    for pos, wi in zip(view.text_positions, view.word_of_token):
        if 0 <= wi < n:
            words[wi] += float(tok[pos])
        else:
            unmapped += float(tok[pos])
            n_unmapped += 1
    nonreview = float(sum(tok[k] for k in range(len(tok)) if k not in text_pos))
    total = float(tok.sum())
    diff = fx - fb
    a = cfg["analysis"]
    audit = {"n_steps": n_steps, "method": r["method"], "delta": r["delta"],
             "abs_delta": abs(r["delta"]), "F_x": fx, "F_baseline": fb, "F_diff": diff,
             "rel_delta": abs(r["delta"]) / max(abs(diff), float(a["ig_rel_floor"])),
             "sum_all_positions": total, "sum_words": float(words.sum()),
             "sum_nonreview_positions": nonreview, "sum_unmapped_review_tokens": unmapped,
             "n_unmapped_review_tokens": n_unmapped,
             "delta_recomputed_minus_captum": (total - diff) - r["delta"],
             "embedding_output_dtypes": sorted(seen), "attr_dtype": r["attr_dtype"],
             "n_tokens": len(view.input_ids), "truncated": bool(view.meta.get("truncated"))}
    return [float(x) for x in words], audit


def stage_explain(args, cfg: dict) -> int:
    out = out_dir(args, cfg)
    out.mkdir(parents=True, exist_ok=True)
    write_env(out, cfg, {"stage": "explain"})
    path = out / "attributions.jsonl"
    skip = done_ids(path)
    ec = cfg["explainers"]
    with SealGuard():
        insts = sample_instances(cfg, args.limit)
        clf, mdl = load_clf(cfg)
        print(f"explain: {len(insts)} instances ({len(skip)} already done) on {mdl['device']}")
        st = stamp(cfg)
        for n_done, inst in enumerate(insts, 1):
            if inst.instance_id in skip:
                continue
            t0 = time.perf_counter()
            pred, probs = clf.predict_one(inst.text, inst.aspect)
            attrs: dict[str, list[float]] = {}
            metas: dict[str, dict] = {}
            audits = []
            for s in ec["ig"]["n_steps"]:
                w, au = ig_audit(clf, inst, pred, int(s), cfg)
                attrs[f"ig_s{s}"] = w
                audits.append(au)
            prod = EX.explain_instance(clf, inst, "ig", seed=int(ec["lime"]["seed_a"]),
                                       cfg={"n_steps": int(ec["ig"]["n_steps"][0]),
                                            "internal_batch_size": ec["ig"]["internal_batch_size"],
                                            "method": ec["ig"]["method"]})
            prod_diff = float(np.max(np.abs(prod.array() - np.asarray(
                attrs[f"ig_s{ec['ig']['n_steps'][0]}"])))) if prod.n_words else 0.0
            calls = []
            for b in ec["lime"]["num_samples"]:
                calls.append((f"lime_b{b}_sA", "lime", int(ec["lime"]["seed_a"]),
                              {"num_samples": int(b), "kernel_width": ec["lime"]["kernel_width"],
                               "distance_metric": ec["lime"]["distance_metric"]}))
            rb = int(ec["lime"]["reference_samples"])
            calls.append((f"lime_b{rb}_sB", "lime", int(ec["lime"]["seed_b"]),
                          {"num_samples": rb, "kernel_width": ec["lime"]["kernel_width"],
                           "distance_metric": ec["lime"]["distance_metric"]}))
            for e in ec["shap"]["max_evals"]:
                calls.append((f"shap_e{e}", "shap", int(ec["lime"]["seed_a"]),
                              {"max_evals": int(e), "batch_size": ec["shap"]["batch_size"],
                               "fixed_context": ec["shap"]["fixed_context"],
                               "collapse_mask_token": ec["shap"]["collapse_mask_token"]}))
            for d in range(int(ec["random"]["draws"])):
                calls.append((f"random_d{d:02d}", "random",
                              EX.derive_seed(int(ec["random"]["seed"]), "control_draw", str(d)),
                              {}))
            for name, expl, seed, ecfg in calls:
                a = EX.explain_instance(clf, inst, expl, seed=seed, cfg=ecfg)
                if a.pred != pred or not a.aligned:
                    raise SystemExit(f"{inst.instance_id} {name}: pred {a.pred} != {pred} "
                                     f"or unaligned ({a.align_note})")
                attrs[name] = a.scores
                metas[name] = {k: v for k, v in a.meta.items()
                               if k in ("max_evals", "num_samples", "surrogate_r2",
                                        "shap_single_feature_exact", "n_steps")}
                metas[name]["elapsed_s"] = a.elapsed_s
            maskable = EX.maskable_words(clf, inst, EX.WordSpace.build(inst.text),
                                         bool(cfg["faithfulness"]["exclude_aspect"]))
            rec = {"instance_id": inst.instance_id, "review_id": inst.review_id,
                   "stratum": "implicit" if inst.is_implicit_aspect else "explicit",
                   "n_words": len(inst.text.split()), "maskable": maskable, "pred": pred,
                   "pred_prob": float(probs[pred]), "attrs": attrs, "meta": metas,
                   "ig_audit": audits, "ig_production_match_max_abs_diff": prod_diff,
                   "elapsed_s": time.perf_counter() - t0, **st}
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if n_done % 10 == 0 or args.limit:
                print(f"  {n_done}/{len(insts)} {inst.instance_id} "
                      f"{rec['elapsed_s']:.1f}s ig-prod-diff {prod_diff:.2e}")
    return 0


def family_of(name: str) -> tuple[str, str]:
    fam = name.split("_", 1)[0]
    return fam, name.split("_", 1)[1] if "_" in name else ""


def stage_score(args, cfg: dict) -> int:
    out = out_dir(args, cfg)
    write_env(out, cfg, {"stage": "score"})
    apath, spath = out / "attributions.jsonl", out / "scores.csv"
    if not apath.exists():
        raise SystemExit(f"no {apath}; run --stage explain first")
    recs = [json.loads(l) for l in apath.read_text(encoding="utf-8").splitlines() if l]
    skip = done_ids(spath)
    fc = dict(cfg["faithfulness"])
    fracs = [float(f) for f in fc["k_fractions"]]
    st = stamp(cfg)
    with SealGuard():
        val = {i.instance_id: i for i in load_split(ROOT / "data" / "processed" / "val.csv")}
        clf, _ = load_clf(cfg)
        writer, fh = None, None
        for n_done, rec in enumerate(recs, 1):
            iid = rec["instance_id"]
            if iid in skip:
                continue
            inst = val[iid]
            pred = int(rec["pred"])
            attrs = {name: EX.Attribution(instance_id=iid, explainer=name, seed=0,
                                          n_words=rec["n_words"], scores=sc, pred=pred,
                                          pred_prob=rec["pred_prob"], elapsed_s=0.0,
                                          n_forward_rows=0, aligned=True, align_note="ok")
                     for name, sc in rec["attrs"].items()}
            plan = FA.build_plan(clf, inst, attrs, fc)
            probs = clf.probs(plan.texts, inst.aspect)
            if int(np.argmax(probs[plan.p_full_index])) != pred:
                raise SystemExit(f"{iid}: re-scored prediction differs from the stored one")
            p_full = float(probs[plan.p_full_index][pred])
            vals: dict[tuple[str, str], dict[float, float]] = {}
            kge: dict[float, int] = {}
            base_ids = list(clf.view(inst.text, inst.aspect, align_words=False).input_ids)
            changed: dict[tuple[str, float], int] = {}
            for row, p, text in zip(plan.rows, probs, plan.texts):
                if row["role"] != "hard":
                    continue
                v = (FA.comprehensiveness(p_full, float(p[pred]))
                     if row["axis"] == "comprehensiveness"
                     else FA.sufficiency(p_full, float(p[pred])))
                vals.setdefault((row["explainer"], row["axis"]), {})[float(row["k_frac"])] = (
                    None if row.get("no_candidates") else v)
                kge[float(row["k_frac"])] = int(row["k_ge_n_maskable"])
                if row["axis"] == "comprehensiveness" and row["explainer"] in ("ig_s50", "random_d00"):
                    changed[(row["explainer"], float(row["k_frac"]))] = int(
                        list(clf.view(text, inst.aspect, align_words=False).input_ids) != base_ids)
            space = EX.WordSpace.build(inst.text)
            cand = EX.maskable_words(clf, inst, space, bool(fc["exclude_aspect"]))
            gold, gmatch = FA.gold_rationale_detail(inst)
            n, m = len(space), len(gold)
            g_in_mask = len(set(gold) & set(cand))
            chance_tf1 = CH.expected_token_f1(m, m, m, n) if m else None
            e_ap = CH.expected_ap(n, m) if 0 < m < n else None
            allw = list(range(n))
            rows = []
            for name, a in sorted(attrs.items()):
                arr = a.array()
                fam, setting = family_of(name)
                comp = vals.get((name, "comprehensiveness"), {})
                suff = vals.get((name, "sufficiency"), {})
                g7b = EX.g7b_non_degeneracy(a)
                tf1 = FA.token_f1(EX.top_k(arr, m, allw), gold) if m else None
                r = {"instance_id": iid, "review_id": rec["review_id"],
                     "stratum": rec["stratum"], "name": name, "family": fam,
                     "setting": setting, "pred": pred, "p_full": p_full,
                     "n_words": n, "n_maskable": len(cand), "n_gold": m,
                     "n_gold_in_maskable": g_in_mask, "gold_match_mode": gmatch.mode,
                     "comp_aopc": FA.aopc([comp.get(f) for f in fracs]),
                     "suff_aopc": FA.aopc([suff.get(f) for f in fracs]),
                     **{f"comp_k{f}": comp.get(f) for f in fracs},
                     **{f"suff_k{f}": suff.get(f) for f in fracs},
                     "n_k_ge_n_maskable": sum(kge.values()),
                     "token_f1": tf1, "chance_token_f1": chance_tf1,
                     "margin_token_f1": (tf1 - chance_tf1) if tf1 is not None else None,
                     "auprc": FA.rationale_auprc(arr, gold, allw) if 0 < m < n else None,
                     "expected_ap": e_ap, "has_ties": int(CH.has_ties(arr)),
                     "participation_ratio_frac": g7b["participation_ratio_frac"],
                     "non_degenerate": g7b["non_degenerate"],
                     **{f"changed_k{f}": changed.get((name, f)) for f in fracs},
                     **st}
                rows.append(r)
            if writer is None:
                new = not spath.exists()
                fh = open(spath, "a", newline="", encoding="utf-8")
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                if new:
                    writer.writeheader()
            writer.writerows(rows)
            fh.flush()
            if n_done % 25 == 0 or args.limit:
                print(f"  scored {n_done}/{len(recs)} {iid}")
        if fh:
            fh.close()
    return 0


def _f(x):
    return None if x in (None, "", "None") else float(x)


def stage_analyse(args, cfg: dict) -> int:
    import pandas as pd

    out = out_dir(args, cfg)
    sdir = out / "summary"
    sdir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(out / "scores.csv")
    recs = {json.loads(l)["instance_id"]: json.loads(l)
            for l in (out / "attributions.jsonl").read_text(encoding="utf-8").splitlines() if l}
    now = stamp(cfg)
    hashes = {(str(r["code_hash"]), str(r["config_hash"]), str(r["driver_sha256"]))
              for r in recs.values()}
    hashes |= set(zip(df.code_hash.astype(str), df.config_hash.astype(str),
                      df.driver_sha256.astype(str)))
    if hashes != {(now["code_hash"], now["config_hash"], now["driver_sha256"])}:
        raise SystemExit(f"REFUSING to analyse: rows were written under {sorted(hashes)}, "
                         f"current is {(now['code_hash'], now['config_hash'], now['driver_sha256'])}. "
                         f"Delete the output directory and re-run (smoke run) or report to the authors (main).")
    if df.duplicated(["instance_id", "name"]).any():
        raise SystemExit("REFUSING to analyse: scores.csv has duplicated (instance, "
                         "attribution) rows -- a resume defect that would double-weight them")
    if set(df.instance_id) != set(recs):
        raise SystemExit("REFUSING to analyse: scores.csv and attributions.jsonl cover "
                         "different instances; finish --stage score first")
    a = cfg["analysis"]
    ec = cfg["explainers"]
    fracs = [float(f) for f in cfg["faithfulness"]["k_fractions"]]
    B, bseed = int(a["bootstrap_resamples"]), int(a["bootstrap_seed"])
    st = stamp(cfg)
    summary: dict[str, Any] = {"provenance": st, "n_instances": {}, "candidates": {}}
    for s in ("explicit", "implicit"):
        summary["n_instances"][s] = int(df[df.stratum == s].instance_id.nunique())

    rnd = df[df.family == "random"].copy()
    rnd["d"] = rnd.setting.str[1:].astype(int)
    def rand_mean(axis: str, M: int) -> pd.Series:
        return rnd[rnd.d < M].groupby("instance_id")[f"{axis}_aopc"].mean()
    def rand_var(axis: str) -> pd.Series:
        return rnd.groupby("instance_id")[f"{axis}_aopc"].var(ddof=1)
    rand_tf1 = rnd.groupby("instance_id")["token_f1"].mean()
    inst_info = df.drop_duplicates("instance_id").set_index("instance_id")[
        ["review_id", "stratum", "chance_token_f1", "expected_ap", "n_words", "n_gold"]]
    D = int(ec["random"]["draws"])

    def series(name: str, col: str) -> pd.Series:
        return df[df.name == name].set_index("instance_id")[col]

    ref_s = int(ec["ig"]["reference_steps"])
    ig_rows = []
    audit_rows = []
    for iid, r in recs.items():
        for au in r["ig_audit"]:
            audit_rows.append({"instance_id": iid, "stratum": r["stratum"], **{
                k: (json.dumps(v) if isinstance(v, list) else v) for k, v in au.items()}})
    aud = pd.DataFrame(audit_rows)
    aud.to_csv(sdir / "ig_completeness_audit.csv", index=False)
    for stratum in ("explicit", "implicit"):
        for s in ec["ig"]["n_steps"]:
            sub = aud[(aud.stratum == stratum) & (aud.n_steps == s)]
            sp, jk, jg = [], {f: [] for f in fracs}, []
            for iid in sub.instance_id:
                rr = recs[iid]
                A = np.asarray(rr["attrs"][f"ig_s{s}"]); R = np.asarray(rr["attrs"][f"ig_s{ref_s}"])
                sp.append(CV.spearman(A, R))
                for f, v in CV.topk_jaccards(A, R, rr["maskable"], fracs).items():
                    jk[f].append(v)
                jg.append(CV.gold_length_jaccard(A, R, int(inst_info.loc[iid].n_gold)))
            sc = df[(df.stratum == stratum) & (df.name == f"ig_s{s}")]
            comp_m = sc.set_index("instance_id").comp_aopc - rand_mean("comp", int(cfg["current"]["random_M"]))
            ig_rows.append({
                "stratum": stratum, "n_steps": s, "n": len(sub),
                **{f"abs_delta_{k}": v for k, v in CV.quantiles(sub.abs_delta).items()},
                **{f"rel_delta_{k}": v for k, v in CV.quantiles(sub.rel_delta).items()},
                "frac_abs_delta_gt_tol": float((sub.abs_delta > a["ig_abs_tol"]).mean()),
                "frac_rel_delta_gt_tol": float((sub.rel_delta > a["ig_rel_tol"]).mean()),
                "max_abs_nonreview_sum": float(sub.sum_nonreview_positions.abs().max()),
                "max_abs_unmapped_sum": float(sub.sum_unmapped_review_tokens.abs().max()),
                "max_abs_delta_recomputed_minus_captum": float(sub.delta_recomputed_minus_captum.abs().max()),
                "median_spearman_vs_ref": float(np.nanmedian([x for x in sp if x is not None])) if sp else None,
                "p10_spearman_vs_ref": float(np.nanquantile([x for x in sp if x is not None], 0.1)) if sp else None,
                **{f"mean_topk_jaccard_vs_ref_k{f}": float(np.mean([x for x in jk[f] if x is not None]))
                   for f in fracs},
                "mean_goldlen_jaccard_vs_ref": float(np.mean([x for x in jg if x is not None])) if jg else None,
                "mean_comp_aopc": float(sc.comp_aopc.mean()), "mean_suff_aopc": float(sc.suff_aopc.mean()),
                "mean_comp_margin_vs_random_current_M": float(comp_m.dropna().mean()),
                "random_M_used": int(cfg["current"]["random_M"]),
                "mean_token_f1": float(sc.token_f1.dropna().mean()),
                "mean_margin_token_f1_vs_exact_chance": float(sc.margin_token_f1.dropna().mean()),
                **st})
    ig = pd.DataFrame(ig_rows)
    ig.to_csv(sdir / "ig_convergence.csv", index=False)
    rule = a["ig_rule"]
    cand_s = None
    for s in ec["ig"]["n_steps"]:
        ok = True
        for stratum in ("explicit", "implicit"):
            r = ig[(ig.stratum == stratum) & (ig.n_steps == s)]
            ref = ig[(ig.stratum == stratum) & (ig.n_steps == ref_s)]
            if r.empty:
                ok = False; break
            r = r.iloc[0]; ref = ref.iloc[0]
            mean_j = np.mean([r[f"mean_topk_jaccard_vs_ref_k{f}"] for f in fracs])
            p95_ok = (r.abs_delta_q95 <= max(a["ig_abs_tol"],
                                             rule["p95_abs_completeness_max_ratio_to_ref"] * ref.abs_delta_q95))
            if s != ref_s and not (r.median_spearman_vs_ref >= rule["median_spearman_vs_ref_min"]
                                   and mean_j >= rule["mean_topk_jaccard_vs_ref_min"] and p95_ok):
                ok = False
        if ok:
            cand_s = int(s); break
    summary["candidates"]["ig_n_steps"] = cand_s
    summary["ig_implementation"] = {
        "embedding_output_dtypes": sorted(set(sum((json.loads(x) for x in aud.embedding_output_dtypes), []))),
        "attr_dtypes": sorted(set(aud.attr_dtype)), "methods": sorted(set(aud.method)),
        "max_abs_production_match_diff": float(max(r["ig_production_match_max_abs_diff"] for r in recs.values())),
        "max_abs_nonreview_sum": float(aud.sum_nonreview_positions.abs().max()),
        "max_abs_unmapped_sum": float(aud.sum_unmapped_review_tokens.abs().max()),
        "n_instances_with_unmapped_review_tokens": int((aud[aud.n_steps == ref_s].n_unmapped_review_tokens > 0).sum())}

    bud_rows = []
    lref = f"lime_b{ec['lime']['reference_samples']}_sA"
    sref = f"shap_e{ec['shap']['reference_evals']}"
    lref_b = f"lime_b{ec['lime']['reference_samples']}_sB"
    comparisons = ([(f"lime_b{b}_sA", lref) for b in ec["lime"]["num_samples"]]
                   + [(lref_b, lref)]
                   + [(f"lime_b{b}_sA", lref_b) for b in ec["lime"]["num_samples"]
                      if int(b) != int(ec["lime"]["reference_samples"])]
                   + [(f"shap_e{e}", sref) for e in ec["shap"]["max_evals"]])
    for stratum in ("explicit", "implicit"):
        ids = [i for i, r in recs.items() if r["stratum"] == stratum]
        for name, ref in comparisons:
            sp, jk, jg = [], {f: [] for f in fracs}, []
            for iid in ids:
                A = np.asarray(recs[iid]["attrs"][name]); R = np.asarray(recs[iid]["attrs"][ref])
                sp.append(CV.spearman(A, R))
                for f, v in CV.topk_jaccards(A, R, recs[iid]["maskable"], fracs).items():
                    jk[f].append(v)
                jg.append(CV.gold_length_jaccard(A, R, int(inst_info.loc[iid].n_gold)))
            sc = df[(df.stratum == stratum) & (df.name == name)].set_index("instance_id")
            bud_rows.append({"stratum": stratum, "name": name, "reference": ref, "n": len(ids),
                             "median_spearman_vs_ref": float(np.median([x for x in sp if x is not None])),
                             **{f"mean_topk_jaccard_vs_ref_k{f}": float(np.mean([x for x in jk[f] if x is not None]))
                                for f in fracs},
                             "mean_goldlen_jaccard_vs_ref": float(np.mean([x for x in jg if x is not None])),
                             "mean_comp_aopc": float(sc.comp_aopc.mean()),
                             "mean_suff_aopc": float(sc.suff_aopc.mean()),
                             "mean_token_f1": float(sc.token_f1.dropna().mean()),
                             "shap_floor_bound_fraction": (shap_floor_fraction(
                                 [int(recs[iid]["n_words"]) for iid in ids], int(name[6:]))
                                 if name.startswith("shap_e") else None),
                             **st})
    bud = pd.DataFrame(bud_rows)
    bud.to_csv(sdir / "budget_stability.csv", index=False)
    order_rows = []
    rmean = {ax: rand_mean(ax, D) for ax in ("comp", "suff")}
    for stratum in ("explicit", "implicit"):
        ids = set(inst_info[inst_info.stratum == stratum].index)
        for s in ec["ig"]["n_steps"]:
            for b in ec["lime"]["num_samples"]:
                for e in ec["shap"]["max_evals"]:
                    names = {"ig": f"ig_s{s}", "lime": f"lime_b{b}_sA", "shap": f"shap_e{e}"}
                    for ax, hib in (("comp", True), ("suff", False)):
                        means = {k: float((series(v, f"{ax}_aopc")[list(ids)] - rmean[ax][list(ids)]).mean())
                                 for k, v in names.items()}
                        order_rows.append({"stratum": stratum, "axis": ax, "ig_steps": s,
                                           "lime_samples": b, "shap_evals": e,
                                           **{f"margin_{k}": v for k, v in means.items()},
                                           "order": ">".join(CV.ordering(means, hib))})
                    pl = {k: float(series(v, "margin_token_f1")[list(ids)].dropna().mean())
                          for k, v in names.items()}
                    order_rows.append({"stratum": stratum, "axis": "token_f1_margin",
                                       "ig_steps": s, "lime_samples": b, "shap_evals": e,
                                       **{f"margin_{k}": v for k, v in pl.items()},
                                       "order": ">".join(CV.ordering(pl, True))})
    orders = pd.DataFrame(order_rows)
    orders.to_csv(sdir / "explainer_order_stability.csv", index=False)
    summary["explainer_order"] = {
        f"{s}/{ax}": sorted(set(orders[(orders.stratum == s) & (orders.axis == ax)].order))
        for s in ("explicit", "implicit") for ax in ("comp", "suff", "token_f1_margin")}
    br = a["budget_rule"]["mean_topk_jaccard_vs_ref_min"]
    for fam, grid, refname in (("lime", ec["lime"]["num_samples"], "sA"), ("shap", ec["shap"]["max_evals"], "")):
        pick = None
        for v in grid:
            name = f"lime_b{v}_sA" if fam == "lime" else f"shap_e{v}"
            ok = all(np.mean([bud[(bud.stratum == s) & (bud.name == name) & (bud.reference == (lref if fam == "lime" else sref))].iloc[0][f"mean_topk_jaccard_vs_ref_k{f}"]
                              for f in fracs]) >= br for s in ("explicit", "implicit"))
            if ok:
                pick = int(v); break
        summary["candidates"][f"{fam}_budget"] = pick
    pick_b = None
    for v in ec["lime"]["num_samples"]:
        if int(v) == int(ec["lime"]["reference_samples"]):
            continue
        sel = [bud[(bud.stratum == s) & (bud.name == f"lime_b{v}_sA") & (bud.reference == lref_b)]
               for s in ("explicit", "implicit")]
        if all(len(x) for x in sel) and all(np.mean([x.iloc[0][f"mean_topk_jaccard_vs_ref_k{f}"]
                                                    for f in fracs]) >= br for x in sel):
            pick_b = int(v); break
    summary["candidates"]["lime_budget_vs_seedB_reference"] = pick_b
    summary["lime_noise_floor_note"] = ("lime_b{R}_sB vs lime_b{R}_sA is LIME's own seed noise at "
                                        "the reference budget; a smaller budget cannot be expected "
                                        "to agree with the reference better than that").replace(
                                            "{R}", str(ec["lime"]["reference_samples"]))

    m_rows = []
    expl_names = {"ig": f"ig_s{cfg['current']['ig']}", "lime": f"lime_b{cfg['current']['lime']}_sA",
                  "shap": f"shap_e{cfg['current']['shap']}"}
    for stratum in ("explicit", "implicit"):
        ids = list(inst_info[inst_info.stratum == stratum].index)
        clusters = inst_info.loc[ids].review_id.astype(str).to_numpy()
        for ax in ("comp", "suff"):
            s2 = rand_var(ax)[ids].to_numpy()
            mu50 = rand_mean(ax, D)[ids].to_numpy()
            h1 = rnd[rnd.d < D // 2].groupby("instance_id")[f"{ax}_aopc"].mean()[ids].to_numpy()
            h2 = rnd[rnd.d >= D // 2].groupby("instance_id")[f"{ax}_aopc"].mean()[ids].to_numpy()
            for M_ in ec["random"]["M_grid"]:
                M_ = int(M_)
                muM = rand_mean(ax, M_)[ids].to_numpy()
                mc = CV.mc_se_of_mean(s2, M_)
                row = {"stratum": stratum, "axis": ax, "M": M_, "n": len(ids),
                       "n_reviews": len(set(clusters)),
                       "mean_random_aopc": float(muM.mean()),
                       "mc_se_random_mean": mc,
                       "sampling_se_random_mean": CV.cluster_bootstrap_se(mu50, clusters, B, bseed),
                       "mean_draw_sd": float(np.sqrt(s2).mean())}
                row["ratio_mc_to_sampling_random"] = mc / row["sampling_se_random_mean"]
                for k, nm in expl_names.items():
                    f_i = series(nm, f"{ax}_aopc")[ids].to_numpy()
                    dC50 = f_i - mu50
                    dCM = f_i - muM
                    samp = CV.cluster_bootstrap_se(dC50, clusters, B, bseed)
                    rel = CV.reliability(mu50, s2, D, M_, fixed_part=f_i)
                    dF = series(nm, "margin_token_f1")[ids].to_numpy(dtype=float)
                    ok = np.isfinite(dF)
                    rhoM = CV.spearman(dCM[ok], dF[ok])
                    rho50 = CV.spearman(dC50[ok], dF[ok])
                    row.update({f"{k}_mean_delta": float(dCM.mean()),
                                f"{k}_sampling_se_delta": samp,
                                f"{k}_ratio_mc_to_sampling": mc / samp if samp > 0 else None,
                                f"{k}_reliability": rel["reliability"],
                                f"{k}_corr_deltaM_delta50": CV.spearman(dCM, dC50),
                                f"{k}_rho_deltaC_deltaF": rhoM,
                                f"{k}_rho_drift_vs_M50": (None if rhoM is None or rho50 is None
                                                          else rhoM - rho50)})
                row["split_half_corr_random"] = CV.spearman(h1, h2)
                m_rows.append({**row, **st})
    mdf = pd.DataFrame(m_rows)
    mdf.to_csv(sdir / "erasure_M.csv", index=False)
    mr = a["m_rule"]
    def pick_M(pred) -> int | None:
        for M_ in ec["random"]["M_grid"]:
            sub = mdf[mdf.M == int(M_)]
            if len(sub) and all(pred(r) for _, r in sub.iterrows()):
                return int(M_)
        return None
    summary["candidates"]["M_aggregate"] = pick_M(lambda r: all(
        le_or_fail(r[f"{k}_ratio_mc_to_sampling"], mr["aggregate_mc_to_sampling_se_max"])
        for k in expl_names))
    summary["candidates"]["M_instance"] = pick_M(lambda r: all(
        ge_or_fail(r[f"{k}_reliability"], mr["instance_reliability_min"]) for k in expl_names))

    tie_rows = []
    for stratum in ("explicit", "implicit"):
        for fam in ("ig", "lime", "shap", "random"):
            sub = df[(df.stratum == stratum) & (df.family == fam)]
            tie_rows.append({"stratum": stratum, "family": fam, "n_vectors": len(sub),
                             "frac_vectors_with_ties": float(sub.has_ties.mean()), **st})
    pd.DataFrame(tie_rows).to_csv(sdir / "ties_val.csv", index=False)
    ch_rows = []
    for stratum in ("explicit", "implicit"):
        ii = inst_info[inst_info.stratum == stratum]
        rt = rand_tf1[ii.index]
        ok = ii.chance_token_f1.notna()
        ch_rows.append({"stratum": stratum, "n_with_gold": int(ok.sum()),
                        "mean_exact_chance_token_f1": float(ii.chance_token_f1[ok].mean()),
                        "mean_random_token_f1_D50": float(rt[ok].mean()),
                        "mean_exact_expected_ap": float(ii.expected_ap.dropna().mean()),
                        "mean_density_m_over_n": float((ii.n_gold / ii.n_words)[ok].mean()), **st})
    pd.DataFrame(ch_rows).to_csv(sdir / "chance_val.csv", index=False)

    g7 = {}
    for stratum in ("explicit", "implicit"):
        sub = df[df.stratum == stratum]
        g7[stratum] = {
            "frac_k_ge_n_maskable_cells": float(sub.drop_duplicates("instance_id").n_k_ge_n_maskable.sum()
                                                / (len(fracs) * sub.instance_id.nunique())),
            **{f"changed_k{f}_ig_s50": _f(sub[sub.name == "ig_s50"][f"changed_k{f}"].mean()) for f in fracs},
            "participation_ratio_frac": {fam: float(sub[sub.family == fam].participation_ratio_frac.mean())
                                         for fam in ("ig", "lime", "shap", "random")},
            "frac_non_degenerate": {fam: float(sub[sub.family == fam].non_degenerate.mean())
                                    for fam in ("ig", "lime", "shap", "random")}}
    summary["g7"] = g7
    (sdir / "w1_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary["candidates"], indent=2))
    print(json.dumps(summary["explainer_order"], indent=2))
    return 0


def stage_ties_r3(args, cfg: dict) -> int:
    out = out_dir(args, cfg)
    (out / "summary").mkdir(parents=True, exist_ok=True)
    p = ROOT / "runs" / "explanation_audit" / "attributions" / "attributions.jsonl"
    by: dict[tuple[str, str], list] = {}
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("model_tag") != "champion":
                continue
            by.setdefault((r["stratum"], r["explainer"]), []).append(r["scores"])
    res = {f"{s}/{e}": CH.tie_report(v) for (s, e), v in sorted(by.items())}
    res["provenance"] = stamp(cfg)
    res["source"] = str(p.relative_to(ROOT))
    (out / "summary" / "ties_r3_stored.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Explainer adequacy and convergence on the validation split")
    ap.add_argument("--stage", required=True,
                    choices=["paths", "explain", "score", "analyse", "ties-r3"])
    ap.add_argument("--out", default="", help="output dir (default runs/explainer_adequacy; with --limit, runs_smoke/explainer_adequacy; pass the same --limit or --out to every stage)")
    ap.add_argument("--limit", type=int, default=0, help="smoke run: number of instances (0 = config sample)")
    args = ap.parse_args(argv)
    cfg = load_config(CFG_PATH)
    if args.stage == "paths":
        print(json.dumps({"checkpoint": str(ROOT / cfg["champion"]["checkpoint"]),
                          "preds_csv": str(ROOT / cfg["champion"]["preds_csv"])}))
        return 0
    return {"explain": stage_explain, "score": stage_score, "analyse": stage_analyse,
            "ties-r3": stage_ties_r3}[args.stage](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
