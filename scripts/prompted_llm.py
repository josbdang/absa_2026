from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from absa_xai import metrics, provenance
from absa_xai import ollama_client as oc
from absa_xai.dataset import LABEL2ID

VAL_CSV = ROOT / "data" / "processed" / "val.csv"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
R1_TABLE = ROOT / "analysis" / "tables" / "02_headline_benchmark.csv"
OUT_DIR = ROOT / "runs" / "prompted_llm_validation"
DONE_MARKER = "DONE_R4_LLM_VALIDATION"
DONE_MARKER_EXPLORE = "DONE_R4B_EXPLORATORY_NO_VERDICT"




WORD2LABEL = {
    "positive": "Pos", "negative": "Neg", "neutral": "Neu",
    "pos": "Pos", "neg": "Neg", "neu": "Neu",
}

SYSTEM = (
    "You are an aspect-based sentiment classifier for student course reviews. "
    "You are given a review and one aspect mentioned in it. Report the sentiment "
    "the review expresses TOWARD THAT ASPECT ONLY, ignoring sentiment toward "
    "anything else in the review. Answer with exactly one word: positive, "
    "negative, or neutral. No punctuation, no explanation."
)

IMPLICIT_ASPECT_PHRASE = "the overall subject of the review (no explicit aspect term)"

LABEL2WORD = {"Pos": "positive", "Neg": "negative", "Neu": "neutral"}
assert set(LABEL2WORD) == set(LABEL2ID), "LABEL2WORD is out of step with the dataset labels"




def read_split(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def aspect_phrase(row: dict[str, str]) -> str:
    """What the prompt calls the aspect. Implicit aspects have no span in the text."""
    if row.get("is_implicit_aspect", "0") == "1" or not (row.get("aspect") or "").strip():
        return IMPLICIT_ASPECT_PHRASE
    return row["aspect"].strip()


_DEGENERATE = ("placeholder", "n/a", "none", "nil", "test test")


def _usable_exemplar(r: dict[str, str]) -> bool:
    t = (r.get("text") or "").strip()
    if not (12 <= len(t) < 400):
        return False
    low = t.lower()
    if any(d in low for d in _DEGENERATE):
        return False
    return len(t.split()) >= 4


def pick_shots(train_rows: list[dict[str, str]], n_shots: int, seed: int,
               prior_matched: bool = False) -> list[dict[str, str]]:
    if prior_matched:
        rng = random.Random(seed)
        pool_by: dict[str, list[dict[str, str]]] = {k: [] for k in LABEL2ID}
        for r in train_rows:
            if r["sentiment"] in pool_by and _usable_exemplar(r):
                pool_by[r["sentiment"]].append(r)
        total = sum(len(v) for v in pool_by.values())
        exact = {k: n_shots * len(v) / total for k, v in pool_by.items()}
        alloc = {k: int(v) for k, v in exact.items()}
        for k in sorted(exact, key=lambda k: exact[k] - alloc[k], reverse=True):
            if sum(alloc.values()) >= n_shots:
                break
            alloc[k] += 1
        shots: list[dict[str, str]] = []
        for k, n in alloc.items():
            v = pool_by[k]
            rng.shuffle(v)
            shots.extend(v[:n])
        rng.shuffle(shots)
        return shots

    rng = random.Random(seed)
    by_label: dict[str, list[dict[str, str]]] = {k: [] for k in LABEL2ID}
    for r in train_rows:
        if r["sentiment"] in by_label and _usable_exemplar(r):
            by_label[r["sentiment"]].append(r)
    for v in by_label.values():
        rng.shuffle(v)
    shots: list[dict[str, str]] = []
    labels = list(LABEL2ID)
    i = 0
    while len(shots) < n_shots:
        pool = by_label[labels[i % len(labels)]]
        if pool:
            shots.append(pool.pop())
        i += 1
        if i > 1000:
            raise RuntimeError("pick_shots: ran out of train exemplars")
    return shots


def build_prompt(row: dict[str, str], shots: list[dict[str, str]]) -> str:
    parts: list[str] = []
    for s in shots:
        parts.append(
            f"Review: {s['text']}\nAspect: {aspect_phrase(s)}\n"
            f"Sentiment: {LABEL2WORD[s['sentiment']]}"
        )
    parts.append(f"Review: {row['text']}\nAspect: {aspect_phrase(row)}\nSentiment:")
    return "\n\n".join(parts)


def parse_reply(text: str | None) -> str | None:
    tokens = (text or "").strip().lower().split()
    if not tokens:
        return None
    return WORD2LABEL.get(tokens[0].strip(".,:;!?\"'`*"))


def read_r1_validation_comparators() -> dict[str, Any]:
    """The encoders' own validation macro-F1, from the analysis table, not from memory."""
    if not R1_TABLE.exists():
        return {"error": f"missing {R1_TABLE}"}
    encoders: dict[str, float] = {}
    svm: float | None = None
    with open(R1_TABLE, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            raw = (row.get("val_macro_f1_mean") or "").strip()
            if not raw:
                continue
            val = float(raw)
            arm = row["arm"]
            if arm == "svm_tfidf":
                svm = val
            elif row.get("is_asc") == "True" and row.get("trained") == "True":
                encoders[arm] = val
    if not encoders:
        raise SystemExit(
            f"read_r1_validation_comparators: ZERO encoder arms matched in "
            f"{R1_TABLE}.\nThe filter requires is_asc == 'True' AND trained == "
            f"'True' (exact strings, capital T) AND a non-empty val_macro_f1_mean. "
            f"If that table now encodes those flags as 'true'/'1'/True, fix this "
            f"filter -- do NOT let the round adjudicate P10-v with no comparator."
        )
    best_arm = max(encoders, key=lambda k: encoders[k])
    return {
        "source_table": str(R1_TABLE.relative_to(ROOT)).replace("\\", "/"),
        "column": "val_macro_f1_mean",
        "best_encoder_arm": best_arm,
        "best_encoder_val_macro_f1": encoders[best_arm],
        "svm_tfidf_val_macro_f1": svm,
        "n_encoder_arms_read": len(encoders),
    }


def majority_floor_on_validation(rows: list[dict[str, str]]) -> dict[str, Any]:
    """
    The floor P10-v falls back to, computed on the SAME rows the LLM is scored on.

    Costs nothing, needs no seal and no GPU, and it is the only floor available on
    validation -- the SVM arm carries a test macro-F1 only, and pairing that with a
    validation number would mix splits (Experimental rule 1).
    """
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["sentiment"]] = counts.get(r["sentiment"], 0) + 1
    top = max(counts, key=lambda k: counts[k])
    y_true = [LABEL2ID[r["sentiment"]] for r in rows]
    y_pred = [LABEL2ID[top]] * len(rows)
    return {
        "majority_class": top,
        "val_macro_f1": metrics.macro_f1(y_true, y_pred),
        "val_accuracy": counts[top] / max(len(rows), 1),
        "class_counts": counts,
    }


def verify_rows_against_val(rows_on_disk: list[dict[str, str]],
                            val_rows: list[dict[str, str]],
                            *, where: str, require_set_equality: bool) -> None:
    """    What this would have caught, concretely:
      * a preds file copied from a test-split run (ids absent from val -> RAISES);
      * a preds file from an older data_pipeline revision whose gold labels moved
        (ids present, `gold` disagrees with val.csv -> RAISES);
      * a truncated or over-long resume file (set equality -> RAISES at scoring);
      * a duplicated instance_id from two appends into the same file -> RAISES.

    `require_set_equality` is False on resume (a partial file is legitimate) and
    True after the arm finishes an unlimited run, where the scored set must be
    EXACTLY the validation set: no extras, no omissions.
    """
    ref = {r["instance_id"]: r for r in val_rows}
    ids = [r["instance_id"] for r in rows_on_disk]
    problems: list[str] = []

    dup = len(ids) - len(set(ids))
    if dup:
        problems.append(f"{dup} duplicate instance_id(s) in the file")

    for r in rows_on_disk:
        v = ref.get(r["instance_id"])
        if v is None:
            problems.append(
                f"instance_id {r['instance_id']!r} is NOT a validation instance -- "
                f"this row did not come from data/processed/val.csv")
            continue
        if r.get("gold") != v["sentiment"]:
            problems.append(
                f"{r['instance_id']}: gold {r.get('gold')!r} on disk != "
                f"{v['sentiment']!r} in val.csv")
        if str(r.get("review_id")) != v["review_id"]:
            problems.append(
                f"{r['instance_id']}: review_id {r.get('review_id')!r} on disk != "
                f"{v['review_id']!r} in val.csv -- the bootstrap clusters would be wrong")
        if len(problems) >= 10:
            break

    if require_set_equality:
        missing = set(ref) - set(ids)
        if missing:
            problems.append(
                f"{len(missing)} validation instance(s) were never scored, e.g. "
                f"{sorted(missing)[:3]}")

    if problems:
        raise SystemExit(
            f"REFUSING ({where}): the rows on disk are not the validation rows.\n  "
            + "\n  ".join(problems[:10])
            + "\nThis is the check asked for. Do not delete it; fix the file.")


def run_arm(model: str, mode: str, rows: list[dict[str, str]],
            shots: list[dict[str, str]], out_dir: Path, seed: int,
            num_ctx: int, keep_alive: str, timeout: int,
            limit: int | None) -> dict[str, Any]:
    arm = f"{model.replace(':', '_').replace('/', '_')}__{mode}"
    preds_path = out_dir / f"preds_{arm}.csv"
    scored = rows[:limit] if limit else rows

    done: dict[str, dict[str, str]] = {}
    if preds_path.exists():
        with open(preds_path, encoding="utf-8-sig", newline="") as fh:
            resumed = list(csv.DictReader(fh))
        verify_rows_against_val(resumed, rows, where=f"resume of {preds_path.name}",
                                require_set_equality=False)
        for r in resumed:
            done[r["instance_id"]] = r
        print(f"  [resume] {arm}: {len(done)} rows already on disk, all re-joined to val.csv")

    fields = ["instance_id", "review_id", "gold", "pred_word", "pred_label",
              "parsed", "seconds", "error"]
    t_arm = time.time()
    n_new = 0
    with open(preds_path, "a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if preds_path.stat().st_size == 0:
            writer.writeheader()
        for i, row in enumerate(scored):
            if row["instance_id"] in done:
                continue
            prompt = build_prompt(row, shots if mode == "few_shot" else [])
            rep = oc.generate(
                model, prompt, system=SYSTEM, temperature=0.0, seed=seed,
                num_predict=6, keep_alive=keep_alive, timeout=timeout,
                stop=["\n"], think=False, num_ctx=num_ctx,
            )
            label = parse_reply(rep.text) if rep.ok else None
            rec = {
                "instance_id": row["instance_id"],
                "review_id": row["review_id"],
                "gold": row["sentiment"],
                "pred_word": (rep.text or "").replace("\n", " ")[:40],
                "pred_label": label or "",
                "parsed": "1" if label else "0",
                "seconds": f"{rep.seconds:.3f}",
                "error": (rep.error or "")[:200],
            }
            writer.writerow(rec)
            done[row["instance_id"]] = rec
            n_new += 1
            if n_new % 200 == 0:
                fh.flush()
                el = time.time() - t_arm
                rate = n_new / max(el, 1e-9)
                left = (len(scored) - len(done)) / max(rate, 1e-9)
                print(f"  {arm}: {len(done)}/{len(scored)}  "
                      f"{rate:.1f} inst/s  ~{left/60:.0f} min left")

    oc.unload(model)

    ordered = [done[r["instance_id"]] for r in scored if r["instance_id"] in done]
    verify_rows_against_val(ordered, rows, where=f"scoring {arm}",
                            require_set_equality=limit is None)
    y_true = [LABEL2ID[r["gold"]] for r in ordered]
    clusters = [r["review_id"] for r in ordered]
    n_unparsed = sum(1 for r in ordered if r["parsed"] != "1")

    y_strict = []
    for r in ordered:
        if r["parsed"] == "1":
            y_strict.append(LABEL2ID[r["pred_label"]])
        else:
            gold = LABEL2ID[r["gold"]]
            y_strict.append((gold + 1) % len(LABEL2ID))

    idx_ok = [i for i, r in enumerate(ordered) if r["parsed"] == "1"]
    y_true_ok = [y_true[i] for i in idx_ok]
    y_pred_ok = [LABEL2ID[ordered[i]["pred_label"]] for i in idx_ok]

    strict_f1 = metrics.macro_f1(y_true, y_strict)
    ci = metrics.cluster_bootstrap_macro_f1(y_true, y_strict, clusters,
                                            n_resamples=1000, seed=seed)
    return {
        "arm": arm,
        "model": model,
        "mode": mode,
        "n_scored": len(ordered),
        "n_reviews": len(set(clusters)),
        "n_unparsed": n_unparsed,
        "unparsed_rate": n_unparsed / max(len(ordered), 1),
        "val_macro_f1_strict": strict_f1,
        "val_macro_f1_strict_ci95_lo": ci["lo"],
        "val_macro_f1_strict_ci95_hi": ci["hi"],
        "ci_is_review_clustered": True,
        "ci_design_effect": ci["design_effect"],
        "ci_effective_n_reviews": ci["effective_n"],
        "val_macro_f1_parsed_only": (metrics.macro_f1(y_true_ok, y_pred_ok)
                                     if idx_ok else None),
        "val_accuracy_strict": sum(int(a == b) for a, b in zip(y_true, y_strict)) / max(len(ordered), 1),
        "model_digest": oc.model_digest(model),
        "seconds": time.time() - t_arm,
        "preds_file": preds_path.name,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="prompted LLM baseline on validation (local Ollama)")
    ap.add_argument("--models", nargs="+",
                    default=["qwen2.5:7b-instruct", "llama3.1:8b"])
    ap.add_argument("--modes", nargs="+", default=["zero_shot", "few_shot"])
    ap.add_argument("--n-shots", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--keep-alive", default="30m",
                    help="MUST NOT be 0: ollama_client defaults to keep_alive=0, "
                         "which unloads the model after every single call and "
                         "would make this round a reload benchmark.")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--run-tag", default=None,
                    help="DETERMINISM DIAGNOSTIC. Writes to "
                         "runs/prompted_llm_determinism/run_<TAG>/ and carries "
                         "explore semantics (no verdict file, explore marker). "
                         "Exists because a re-run did NOT reproduce "
                         "the previous run's predictions even at temperature 0 "
                         "with a fixed seed: 29/2456 (1.18%%) of qwen zero-shot and "
                         "20/2456 (0.81%%) of llama zero-shot predictions changed, "
                         "on arms that use no exemplars at all. Repeat runs under "
                         "different tags give the run-to-run spread, which is the "
                         "variability statement for this arm (a source of variance "
                         "that is not a seed).")
    ap.add_argument("--shot-prior", action="store_true",
                    help="draw few-shot exemplars at the CORPUS PRIOR instead of "
                         "class-balanced. EXPLORATORY sensitivity arm: it exists "
                         "because the balanced set over-predicted Neutral 2.5x on "
                         "the first run. Writes to its own round directory.")
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke mode: score only the first N validation instances. "
                         "A limited run writes LIMITED_SMOKE instead of the DONE marker.")
    args = ap.parse_args()

    global OUT_DIR
    done_marker = DONE_MARKER
    explore = bool(args.shot_prior or args.run_tag)
    if args.shot_prior:
        OUT_DIR = OUT_DIR.parent / "prompted_llm_shot_prior"
        done_marker = DONE_MARKER_EXPLORE
    if args.run_tag:
        OUT_DIR = OUT_DIR.parent / "prompted_llm_determinism" / f"run_{args.run_tag}"
        done_marker = DONE_MARKER_EXPLORE
        print(f"DETERMINISM DIAGNOSTIC, tag {args.run_tag!r}. EXPLORE: no verdict "
              f"is written and none may be inferred from this directory.")
        print("EXPLORATORY ARM (explore: true): prior-matched few-shot exemplars.\n"
              "  No verdict word may be assigned to it, and it may not appear in a\n"
              "  confirmatory table. It answers one question only: was few-shot's\n"
              "  deficit a property of the models or of OUR exemplar distribution?")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if (OUT_DIR / "LIMITED_SMOKE").exists() and not args.limit:
        print(f"REFUSING: {OUT_DIR.name} holds LIMITED_SMOKE from a --limit run. "
              f"A full round must not resume from a smoke round -- config_hash "
              f"cannot tell the two apart. Move the directory aside and re-run.")
        return 4
    if (OUT_DIR / done_marker).exists():
        print(f"REFUSING: {OUT_DIR.name} is closed ({DONE_MARKER} exists). "
              f"Move it aside deliberately if it must be re-run.")
        return 2


    harness = {}
    for rel in ("scripts/prompted_llm.py",):
        f = ROOT / rel
        if f.exists():
            harness[rel] = hashlib.sha256(f.read_bytes()).hexdigest()

    config = {
        "round": (f"prompted_llm_determinism/run_{args.run_tag}" if args.run_tag
                  else "prompted_llm_shot_prior" if args.shot_prior
                  else "prompted_llm_validation"),
        "run_tag": args.run_tag,
        "split": "validation",
                "models": sorted(args.models),
        "modes": sorted(args.modes),
        "n_shots": args.n_shots,
        "shot_selection": "prior_matched" if args.shot_prior else "class_balanced",
        "explore": explore,
        "seed": args.seed,
        "num_ctx": args.num_ctx,
        "temperature": 0.0,
        "num_predict": 6,
        "system": SYSTEM,
        "keep_alive": args.keep_alive,
        "timeout": args.timeout,
        "limit": args.limit,
        "system_prompt": SYSTEM,
        "implicit_aspect_phrase": IMPLICIT_ASPECT_PHRASE,
        "label_words": LABEL2WORD,
        "parser_vocabulary": sorted(WORD2LABEL),
        "scoring_unparsed_rule": "strict: rotated to (gold+1)%3, always wrong; "
                                 "parsed_only reported beside it with n_unparsed",
        "harness_sha256": harness,
    }

    val_rows = read_split(VAL_CSV)
    train_rows = read_split(TRAIN_CSV)
    val_ids = {r["instance_id"] for r in val_rows}
    train_ids = {r["instance_id"] for r in train_rows}
    print(f"val {len(val_rows)} instances / {len({r['review_id'] for r in val_rows})} reviews; "
          f"train {len(train_rows)}")

    shots = pick_shots(train_rows, args.n_shots, args.seed,
                       prior_matched=args.shot_prior)
    shot_dist: dict[str, int] = {}
    for sh in shots:
        shot_dist[sh["sentiment"]] = shot_dist.get(sh["sentiment"], 0) + 1
    print(f"few-shot exemplar class distribution: {shot_dist} "
          f"({'prior-matched' if args.shot_prior else 'class-balanced'})")
    assert all(s["instance_id"] in train_ids for s in shots), "a few-shot exemplar is not from train"
    assert len(val_ids) == len(val_rows), (
        f"val.csv has duplicate instance_ids: {len(val_rows)} rows, "
        f"{len(val_ids)} distinct ids -- the join key is not a key")

    (OUT_DIR / "few_shot_exemplars.json").write_text(
        json.dumps([{"instance_id": s["instance_id"], "text": s["text"],
                     "aspect": aspect_phrase(s), "sentiment": s["sentiment"]}
                    for s in shots], indent=2, ensure_ascii=False),
        encoding="utf-8", newline="\n")

    majority = majority_floor_on_validation(val_rows)
    print(f"majority floor on validation: {majority['majority_class']} "
          f"macro-F1 {majority['val_macro_f1']:.4f} acc {majority['val_accuracy']:.4f}")

    comparators = read_r1_validation_comparators()
    comparators["majority_floor_on_validation"] = majority
    print(f"comparators: best encoder {comparators.get('best_encoder_arm')} "
          f"{comparators.get('best_encoder_val_macro_f1')}, "
          f"svm {comparators.get('svm_tfidf_val_macro_f1')}")

    ollama_version = oc.server_version()
    available = {str(m.get("name") or m.get("model") or "") for m in oc.list_models()}
    print(f"ollama {ollama_version}; {len(available)} models present")
    missing = [m for m in args.models if m not in available]
    if missing:
        print(f"REFUSING: models not pulled: {missing}\n"
              f"available: {sorted(available)}\n"
              f"Run:  ollama pull <name>   for each, then re-run.")
        return 3
    model_infos: dict[str, dict[str, Any]] = {m: oc.model_info(m) for m in args.models}
    serving: dict[str, Any] = {
        "ollama_server_version": ollama_version,
        "ollama_base_url": oc.BASE_URL,
        "models": model_infos,
        "note": "captured from /api/version and /api/show at round start. "
                "`quantization` and `parameter_count` come from the GGUF header of "
                "the weights the server actually loaded; `digest` is the manifest "
                "digest, which is what runs.json records per arm.",
    }
    for m, info in model_infos.items():
        print(f"  {m}: {info.get('parameter_count')} params, "
              f"{info.get('quantization')}, ctx {info.get('context_length')}, "
              f"digest {info.get('digest')}")

    (OUT_DIR / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8", newline="\n")

    provenance.write_env(OUT_DIR, config, extra={
        "harness_sha256": harness,
        "code_hash_covers": "absa_xai/ only -- see harness_sha256 for scripts/",
        "ollama": serving,
        "explore": explore,
        "test_split_used_for_sampling_training_or_explanation": False,
        "splits_opened": ["data/processed/val.csv", "data/processed/train.csv"],
        "round_is_for": "The LLM baseline on validation option",
        "round_is_not_evidence_of": [
            "any test-split comparison",
            "a general claim that encoders beat LLMs",
            "anything about faithfulness or plausibility",
        ],
        "r1_validation_comparators": comparators,
    })


    results: list[dict[str, Any]] = []
    for model in args.models:
        for mode in args.modes:
            print(f"\n=== {model}  {mode} ===")
            res = run_arm(model, mode, val_rows, shots, OUT_DIR, args.seed,
                          args.num_ctx, args.keep_alive, args.timeout, args.limit)
            res.update(provenance.stamp(config, seed=args.seed))
            results.append(res)
            print(f"  -> strict macro-F1 {res['val_macro_f1_strict']:.4f} "
                  f"[{res['val_macro_f1_strict_ci95_lo']}, {res['val_macro_f1_strict_ci95_hi']}]  "
                  f"unparsed {res['n_unparsed']} ({res['unparsed_rate']:.3%})  "
                  f"{res['seconds']/60:.1f} min")
            (OUT_DIR / "runs.json").write_text(
                json.dumps(results, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8", newline="\n")

    best = max(results, key=lambda r: r["val_macro_f1_strict"]) if results else None
    enc = comparators.get("best_encoder_val_macro_f1")
    svm = comparators.get("svm_tfidf_val_macro_f1")
    if svm is not None:
        floor, floor_source = svm, "svm_tfidf validation macro-F1 (table 02)"
    else:
        floor = majority["val_macro_f1"]
        floor_source = (f"majority-class floor computed on this validation split "
                        f"(class {majority['majority_class']}); svm_tfidf has no "
                        f"val_macro_f1_mean in table 02")
    verdict: dict[str, Any] = {"prediction": "P10-v", "verdict": "NOT DECIDABLE"}
    if best and enc is not None and floor is not None:
        b = best["val_macro_f1_strict"]
        verdict = {
            "prediction": "P10-v",
            "statement": ("The LLM baseline lands below the fine-tuned encoders and "
                          "above the SVM+TF-IDF floor, on validation macro-F1."),
            "best_llm_arm": best["arm"],
            "best_llm_val_macro_f1_strict": b,
            "best_encoder_arm": comparators["best_encoder_arm"],
            "best_encoder_val_macro_f1": enc,
            "svm_tfidf_val_macro_f1": svm,
            "floor": floor,
            "floor_source": floor_source,
            "below_encoders": b < enc,
            "above_floor": b > floor,
            "verdict": "CONFIRMED" if (b < enc and b > floor) else "REFUTED",
            "scope": (f"validation split only; {len(args.models)} local "
                      f"instruction-tuned models served through Ollama "
                      f"({', '.join(sorted(args.models))}) -- see env.json "
                      f"`ollama.models` for the served quantisation, parameter "
                      f"count and context length; one prompt family; greedy "
                      f"decoding. NOT a test-split result."),
            "serving": serving,
        }
    if explore:
        verdict = {"verdict": "NONE -- EXPLORATORY ARM, explore: true",
                   "reason": "post-hoc and validation-selected; see "
                             "EXPLORATORY_NOT_REGISTERED.md"}
    else:
        (OUT_DIR / "verdict_p10v.json").write_text(
            json.dumps(verdict, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8", newline="\n")

    print("\n================ SUMMARY ================")
    for r in results:
        print(f"{r['arm']:44s} {r['val_macro_f1_strict']:.4f}  "
              f"unparsed {r['unparsed_rate']:.2%}")
    print(f"best encoder (validation): {comparators.get('best_encoder_arm')} "
          f"{comparators.get('best_encoder_val_macro_f1')}")
    print(f"floor used              : {verdict.get('floor')}  ({verdict.get('floor_source')})")
    print(f"P10-v: {verdict.get('verdict')}")

    if args.limit:
        (OUT_DIR / "LIMITED_SMOKE").write_text(
            f"--limit {args.limit} was used; this is not a complete run.\n",
            encoding="utf-8", newline="\n")
        print("\nLIMITED SMOKE RUN -- no DONE marker written.")
    else:
        (OUT_DIR / done_marker).write_text(
            f"closed {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
            f"arms {len(results)}\n",
            encoding="utf-8", newline="\n")
        print(f"\nwrote {done_marker}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
