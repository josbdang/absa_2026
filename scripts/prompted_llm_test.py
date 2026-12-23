from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa_xai import metrics, provenance
from absa_xai import ollama_client as oc
from absa_xai import qc as QC
from absa_xai.dataset import LABEL2ID
from absa_xai.seal import SealGuard

sys.path.insert(0, str(ROOT / "scripts"))
from prompted_llm import (
    IMPLICIT_ASPECT_PHRASE, LABEL2WORD, SYSTEM, WORD2LABEL,
    build_prompt, parse_reply, pick_shots, read_split,
)

TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
VAL_CSV = ROOT / "data" / "processed" / "val.csv"
TEST_CSV = ROOT / "data" / "processed" / "test.csv"
R4_DIR = ROOT / "runs" / "prompted_llm_validation"
R1_TABLE = ROOT / "analysis" / "tables" / "02_headline_benchmark.csv"
OUT_DIR = ROOT / "runs" / "generalisation" / "prompted_llm_test"
DONE_MARKER = "DONE_R5_W6"

ROUND_ID = "R5"
STAGE = "eval_r5"

REGISTERED_ENCODER_TEST_F1 = 0.7519694410142013
REGISTERED_ENCODER_ARM = "deberta-v3-base_wce_text_pair"
REGISTERED_SVM_TEST_F1 = 0.5369014050820392
COMPARATOR_TOLERANCE = 1e-12

REGISTERED_BOOTSTRAP_SEED = 20260908
REGISTERED_BOOTSTRAP_RESAMPLES = 2000

FORMAT_ENUM: dict[str, Any] = {"type": "string",
                               "enum": ["positive", "negative", "neutral"]}


def read_comparators() -> dict[str, Any]:
    if not R1_TABLE.exists():
        raise SystemExit(f"REFUSING: {R1_TABLE} is missing cannot be "
                         f"adjudicated without its declared comparators.")
    enc: float | None = None
    svm: float | None = None
    with open(R1_TABLE, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            v = (row.get("test_macro_f1_mean") or "").strip()
            if not v:
                continue
            if row["arm"] == REGISTERED_ENCODER_ARM:
                enc = float(v)
            elif row["arm"] == "svm_tfidf":
                svm = float(v)
    problems = []
    if enc is None or abs(enc - REGISTERED_ENCODER_TEST_F1) > COMPARATOR_TOLERANCE:
        problems.append(f"encoder {enc} != declared {REGISTERED_ENCODER_TEST_F1}")
    if svm is None or abs(svm - REGISTERED_SVM_TEST_F1) > COMPARATOR_TOLERANCE:
        problems.append(f"svm {svm} != declared {REGISTERED_SVM_TEST_F1}")
    if problems:
        raise SystemExit(
            "REFUSING: the comparators in analysis/tables/02_headline_benchmark.csv "
            "no longer match the values declared in this script:\n  "
            + "\n  ".join(problems)
            + "\n decision rule names those numbers. A comparator that has "
              "moved makes the rule post-hoc; fix the declared plan or the table, do not "
              "let the round adjudicate against a different baseline.")
    return {"best_encoder_arm": REGISTERED_ENCODER_ARM,
            "best_encoder_test_macro_f1": enc,
            "svm_tfidf_test_macro_f1": svm,
            "source_table": "analysis/tables/02_headline_benchmark.csv",
            "column": "test_macro_f1_mean",
            "verified_against_registry": True}


def verify_exemplars_match_r4(shots: list[dict[str, str]]) -> dict[str, Any]:
    banked = R4_DIR / "few_shot_exemplars.json"
    if not banked.exists():
        raise SystemExit(f"REFUSING: {banked} is missing. This arm replicates the LLM validation run's "
                         f"protocol and cannot verify that it did.")
    want = [r["instance_id"] for r in json.loads(banked.read_text(encoding="utf-8"))]
    got = [s["instance_id"] for s in shots]
    if got != want:
        raise SystemExit(
            f"REFUSING: the few-shot exemplars differ from the LLM validation run's.\n"
            f"  the LLM validation run : {want}\n  now: {got}\n"
            f"This arm's value is that it is the LLM validation run's protocol on a different split.")
    return {"matches_r4": True, "exemplar_instance_ids": got, "n": len(got)}


def verify_rows_against_split(rows_on_disk: list[dict[str, str]],
                              split_rows: list[dict[str, str]],
                              *, where: str, require_set_equality: bool) -> None:
    """    On a full run the scored set must be EXACTLY the split -- no extras, no
    omissions -- which is a strictly stronger statement than "every scored row is
    in the split", and it is the one a caption can rest on.
    """
    ref = {r["instance_id"]: r for r in split_rows}
    ids = [r["instance_id"] for r in rows_on_disk]
    problems: list[str] = []
    dup = len(ids) - len(set(ids))
    if dup:
        problems.append(f"{dup} duplicate instance_id(s) in the file")
    for r in rows_on_disk:
        v = ref.get(r["instance_id"])
        if v is None:
            problems.append(f"instance_id {r['instance_id']!r} is not in this split")
            continue
        if r.get("gold") != v["sentiment"]:
            problems.append(f"{r['instance_id']}: gold {r.get('gold')!r} on disk != "
                            f"{v['sentiment']!r} in the split")
        if str(r.get("review_id")) != v["review_id"]:
            problems.append(f"{r['instance_id']}: review_id differs -- the bootstrap "
                            f"clusters would be wrong")
        if len(problems) >= 10:
            break
    if require_set_equality:
        missing = set(ref) - set(ids)
        if missing:
            problems.append(f"{len(missing)} instance(s) were never scored, e.g. "
                            f"{sorted(missing)[:3]}")
    if problems:
        raise SystemExit(f"REFUSING ({where}):\n  " + "\n  ".join(problems[:10]))




def run_arm(model: str, mode: str, decoding: str, rows: list[dict[str, str]],
            shots: list[dict[str, str]], out_dir: Path, seed: int, num_ctx: int,
            keep_alive: str, timeout: int, limit: int | None,
            bootstrap_seed: int = REGISTERED_BOOTSTRAP_SEED) -> dict[str, Any]:
    arm = f"{model.replace(':', '_').replace('/', '_')}__{mode}__{decoding}"
    preds_path = out_dir / f"preds_{arm}.csv"
    scored = rows[:limit] if limit else rows

    done: dict[str, dict[str, str]] = {}
    if preds_path.exists():
        with open(preds_path, encoding="utf-8-sig", newline="") as fh:
            resumed = list(csv.DictReader(fh))
        verify_rows_against_split(resumed, rows,
                                  where=f"resume of {preds_path.name}",
                                  require_set_equality=False)
        for r in resumed:
            done[r["instance_id"]] = r
        print(f"  [resume] {arm}: {len(done)} rows on disk, all re-joined to the split")

    fields = ["instance_id", "review_id", "gold", "pred_word", "pred_label",
              "parsed", "seconds", "error"]
    fmt = FORMAT_ENUM if decoding == "constrained" else None
    t0 = time.time()
    n_new = 0
    with open(preds_path, "a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if preds_path.stat().st_size == 0:
            writer.writeheader()
        for row in scored:
            if row["instance_id"] in done:
                continue
            prompt = build_prompt(row, shots if mode == "few_shot" else [])
            kwargs: dict[str, Any] = dict(
                system=SYSTEM, temperature=0.0, seed=seed, num_predict=6,
                keep_alive=keep_alive, timeout=timeout, stop=["\n"],
                think=False, num_ctx=num_ctx)
            if fmt is not None:
                kwargs["format"] = fmt
            rep = oc.generate(model, prompt, **kwargs)
            label = parse_reply(rep.text) if rep.ok else None
            rec = {"instance_id": row["instance_id"], "review_id": row["review_id"],
                   "gold": row["sentiment"],
                   "pred_word": (rep.text or "").replace("\n", " ")[:40],
                   "pred_label": label or "", "parsed": "1" if label else "0",
                   "seconds": f"{rep.seconds:.3f}", "error": (rep.error or "")[:200]}
            writer.writerow(rec)
            done[row["instance_id"]] = rec
            n_new += 1
            if n_new % 250 == 0:
                fh.flush()
                el = time.time() - t0
                rate = n_new / max(el, 1e-9)
                left = (len(scored) - len(done)) / max(rate, 1e-9)
                print(f"  {arm}: {len(done)}/{len(scored)}  {rate:.1f} inst/s  "
                      f"~{left / 60:.0f} min left")
    oc.unload(model)

    ordered = [done[r["instance_id"]] for r in scored if r["instance_id"] in done]
    verify_rows_against_split(ordered, rows, where=f"scoring {arm}",
                              require_set_equality=limit is None)
    y_true = [LABEL2ID[r["gold"]] for r in ordered]
    clusters = [r["review_id"] for r in ordered]
    n_unparsed = sum(1 for r in ordered if r["parsed"] != "1")
    y_strict = [LABEL2ID[r["pred_label"]] if r["parsed"] == "1"
                else (LABEL2ID[r["gold"]] + 1) % len(LABEL2ID) for r in ordered]
    idx_ok = [i for i, r in enumerate(ordered) if r["parsed"] == "1"]
    ci = metrics.cluster_bootstrap_macro_f1(
        y_true, y_strict, clusters,
        n_resamples=REGISTERED_BOOTSTRAP_RESAMPLES, seed=bootstrap_seed)
    return {
        "arm": arm, "model": model, "mode": mode, "decoding": decoding,
        "n_scored": len(ordered), "n_reviews": len(set(clusters)),
        "n_unparsed": n_unparsed, "unparsed_rate": n_unparsed / max(len(ordered), 1),
        "test_macro_f1_strict": metrics.macro_f1(y_true, y_strict),
        "test_macro_f1_strict_ci95_lo": ci["lo"],
        "test_macro_f1_strict_ci95_hi": ci["hi"],
        "ci_is_review_clustered": True,
        "ci_design_effect": ci["design_effect"],
        "ci_bootstrap_seed": bootstrap_seed,
        "ci_bootstrap_resamples": REGISTERED_BOOTSTRAP_RESAMPLES,
        "test_macro_f1_parsed_only": (
            metrics.macro_f1([y_true[i] for i in idx_ok],
                             [LABEL2ID[ordered[i]["pred_label"]] for i in idx_ok])
            if idx_ok else None),
        "test_accuracy_strict": sum(int(a == b) for a, b in zip(y_true, y_strict))
                                / max(len(ordered), 1),
        "model_digest": oc.model_digest(model),
        "seconds": time.time() - t0, "preds_file": preds_path.name,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="prompted LLM baseline on the test split")
    ap.add_argument("--models", nargs="+",
                    default=["qwen2.5:7b-instruct", "llama3.1:8b"])
    ap.add_argument("--modes", nargs="+", default=["zero_shot", "few_shot"])
    ap.add_argument("--decodings", nargs="+", default=["free"],
                    choices=["free", "constrained"],
                    help="`free` is the primary decoding. `constrained` "
                         "requires ollama_client.generate(format=...).")
    ap.add_argument("--n-shots", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--keep-alive", default="30m",
                    help="MUST NOT be 0: ollama_client defaults to keep_alive=0, "
                         "which unloads after every call and makes this a reload "
                         "benchmark.")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--dry-run-split", choices=["val"], default=None,
                    help="run the whole module against validation instead of "
                         "the test split (a dry run of the same code path)")
    ap.add_argument("--limit", type=int, default=None,
                    help="score only the first N instances; writes LIMITED_SMOKE "
                         "instead of the DONE marker. Only with --dry-run-split.")
    ap.add_argument("--bootstrap-seed", type=int, default=REGISTERED_BOOTSTRAP_SEED,
                    help="resampling seed for the review-clustered bootstrap "
                         "(separate from --seed, the decoding seed)")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    dry = args.dry_run_split is not None
    if args.limit is not None and not dry:
        print("REFUSING: --limit is a smoke-run flag; use it together with "
              "--dry-run-split val, or drop --limit.")
        return 8
    if args.limit is not None and args.limit <= 0:
        print("REFUSING: --limit must be a positive integer.")
        return 8

    out = Path(args.out_dir)
    if dry:
        out = ROOT / "runs_smoke" / "prompted_llm_test_dryrun"
    if (out / DONE_MARKER).exists():
        print(f"REFUSING: {out.name} is closed ({DONE_MARKER} exists).")
        return 2
    if (out / "LIMITED_SMOKE").exists() and not args.limit:
        print(f"REFUSING: {out.name} holds LIMITED_SMOKE from a --limit run. A full "
              f"round must not resume from a smoke round -- config_hash cannot tell "
              f"the two apart. Move the directory aside and re-run.")
        return 4
    out.mkdir(parents=True, exist_ok=True)

    if "constrained" in args.decodings:
        import inspect
        if "format" not in inspect.signature(oc.generate).parameters:
            print("REFUSING: --decodings constrained needs a `format` parameter on "
                  "absa_xai.ollama_client.generate, and it does not have one. That "
                  "change is only new code and it has not landed. Run with "
                  "--decodings free, or land the change (and its independent code review) first.")
            return 7

    comparators = read_comparators()
    print(f"comparators verified against the declared plan: encoder "
          f"{comparators['best_encoder_test_macro_f1']}, "
          f"svm {comparators['svm_tfidf_test_macro_f1']}")
    train_rows = read_split(TRAIN_CSV)
    shots = pick_shots(train_rows, args.n_shots, args.seed, prior_matched=False)
    exemplar_check = verify_exemplars_match_r4(shots)
    print(f"few-shot exemplars: identical to the LLM validation run ({exemplar_check['n']} shots)")

    harness = {}
    for rel in ("scripts/prompted_llm_test.py", "scripts/prompted_llm.py"):
        f = ROOT / rel
        if f.exists():
            harness[rel] = hashlib.sha256(f.read_bytes()).hexdigest()

    config = {
        "round": "generalisation/prompted_llm_test",
        "round_id": ROUND_ID, "stage": STAGE,
        "split": "val (DRY RUN)" if dry else "test",
        "models": sorted(args.models), "modes": sorted(args.modes),
        "decodings": sorted(args.decodings),
        "n_shots": args.n_shots, "shot_selection": "class_balanced",
        "seed": args.seed, "num_ctx": args.num_ctx, "temperature": 0.0,
        "num_predict": 6, "stop": ["\n"], "think": False,
        "keep_alive": args.keep_alive, "timeout": args.timeout, "limit": args.limit,
        "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_resamples": REGISTERED_BOOTSTRAP_RESAMPLES,
        "bootstrap_clusters": "review_id",
        "system_prompt": SYSTEM,
        "implicit_aspect_phrase": IMPLICIT_ASPECT_PHRASE,
        "label_words": LABEL2WORD, "parser_vocabulary": sorted(WORD2LABEL),
        "format_enum": FORMAT_ENUM,
        "scoring_unparsed_rule": "strict: rotated to (gold+1)%3, always wrong; "
                                 "parsed_only reported beside it with n_unparsed",
        "comparators": comparators,
        "exemplars": exemplar_check,
        "dry_run": dry,
        "harness_sha256": harness,
    }
    cfg_hash = provenance.config_hash(config)

    version = oc.server_version()
    available = {str(m.get("name") or m.get("model") or "") for m in oc.list_models()}
    missing = [m for m in args.models if m not in available]
    if missing:
        print(f"REFUSING: models not pulled: {missing}\navailable: {sorted(available)}")
        return 3
    serving = {"ollama_server_version": version, "ollama_base_url": oc.BASE_URL,
               "models": {m: oc.model_info(m) for m in args.models}}

    (out / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8", newline="\n")

    seal_record: dict[str, Any] = {"dry_run": dry}
    if dry:
        split_rows = read_split(VAL_CSV)
        guard = SealGuard()
        print("DRY RUN on validation; the test split is not read and no DONE "
              "marker is written.")
    else:
        g = QC.g2_test_seal(STAGE)
        print(f"G2: [{g.status}] {g.message}")
        if g.status != "GREEN":
            print("REFUSING: the test split is not built. Nothing was read.")
            return 5
        seal_record["g2"] = {"status": g.status, "message": g.message}
        guard = SealGuard(allow=True,
                          reason=f"{STAGE}: prompted LLM baseline on the test split")
        split_rows = None

    results: list[dict[str, Any]] = []
    with guard:
        if split_rows is None:
            split_rows = read_split(TEST_CSV)
        ids = {r["instance_id"] for r in split_rows}
        if len(ids) != len(split_rows):
            print("REFUSING: the split has duplicate instance_ids; the join key is "
                  "not a key.")
            return 6
        print(f"split: {len(split_rows)} instances / "
              f"{len({r['review_id'] for r in split_rows})} reviews")

        for decoding in args.decodings:
            for model in args.models:
                for mode in args.modes:
                    print(f"\n=== {model}  {mode}  {decoding} ===")
                    res = run_arm(model, mode, decoding, split_rows, shots, out,
                                  args.seed, args.num_ctx, args.keep_alive,
                                  args.timeout, args.limit,
                                  bootstrap_seed=args.bootstrap_seed)
                    res.update(provenance.stamp(config, seed=args.seed))
                    results.append(res)
                    print(f"  -> strict macro-F1 {res['test_macro_f1_strict']:.4f} "
                          f"[{res['test_macro_f1_strict_ci95_lo']:.4f}, "
                          f"{res['test_macro_f1_strict_ci95_hi']:.4f}]  "
                          f"unparsed {res['n_unparsed']} "
                          f"({res['unparsed_rate']:.3%})  "
                          f"{res['seconds'] / 60:.1f} min")
                    (out / "runs.json").write_text(
                        json.dumps(results, indent=2, ensure_ascii=False, default=str),
                        encoding="utf-8", newline="\n")
        seal_record["guard"] = guard.record()

    free = [r for r in results if r["decoding"] == "free"]
    verdicts: dict[str, Any] = {}
    if free:
        best = max(free, key=lambda r: r["test_macro_f1_strict"])
        b = best["test_macro_f1_strict"]
        enc = comparators["best_encoder_test_macro_f1"]
        flr = comparators["svm_tfidf_test_macro_f1"]
        verdicts["P-W6a"] = {
            "statement": ("On the test split the best LLM arm lands BELOW "
                          "the best trained ASC encoder and ABOVE the SVM+TF-IDF "
                          "floor."),
            "best_llm_arm": best["arm"], "best_llm_test_macro_f1_strict": b,
            "best_encoder_arm": comparators["best_encoder_arm"],
            "best_encoder_test_macro_f1": enc, "svm_tfidf_test_macro_f1": flr,
            "below_encoders": b < enc, "above_floor": b > flr,
            "verdict": "CONFIRMED" if (flr < b < enc) else "REFUTED",
            "scope": ("EduRABSA test split; two local instruction-tuned "
                      "models served through Ollama -- see env.json `ollama.models` "
                      "for the served quantisation, parameter count and context "
                      "length; one prompt family; greedy decoding. NOT a general "
                      "claim about encoders and LLMs."),
        }
    if any(r["decoding"] == "constrained" for r in results):
        verdicts["P-W6b"] = {
            "statement": ("Constrained and free decoding are equivalent within "
                          "+/-0.010 macro-F1 and produce the same arm ranking."),
            "verdict": "PENDING -- adjudicated in the analysis step",
            "pairing": "same instance_id, same model, same mode, decoding differs",
            "test": "TOST at +/-0.010 on the paired difference (review-clustered) "
                    "+ exact McNemar per arm, Holm across the 4 arms",
            "point_differences": {
                f"{m}__{md}": round(
                    next(r["test_macro_f1_strict"] for r in results
                         if r["model"] == m and r["mode"] == md
                         and r["decoding"] == "constrained")
                    - next(r["test_macro_f1_strict"] for r in results
                           if r["model"] == m and r["mode"] == md
                           and r["decoding"] == "free"), 6)
                for m in args.models for md in args.modes
                if any(r["model"] == m and r["mode"] == md and r["decoding"] == "free"
                       for r in results)
                and any(r["model"] == m and r["mode"] == md
                        and r["decoding"] == "constrained" for r in results)},
        }

    provenance.write_env(out, config, extra={
        "harness_sha256": harness,
        "code_hash_covers": "absa_xai/ only -- see harness_sha256 for scripts/",
        "ollama": serving, "seal": seal_record,
        "splits_opened": (["data/processed/val.csv", "data/processed/train.csv"]
                          if dry else
                          ["data/processed/test.csv", "data/processed/train.csv"]),
        "round_is_for": "The LLM test run, the LLM baseline on the test split",
        "round_is_not_evidence_of": [
            "a general claim that encoders beat LLMs",
            "anything about faithfulness or plausibility",
            "a comparison with the LLM validation run's validation numbers as if they were one run",
        ],
        "comparators": comparators,
    })

    if not dry:
        (out / "verdicts.json").write_text(
            json.dumps(verdicts, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8", newline="\n")

    print("\n================ SUMMARY ================")
    for r in results:
        print(f"{r['arm']:52s} {r['test_macro_f1_strict']:.4f}  "
              f"unparsed {r['unparsed_rate']:.2%}")
    if "P-W6a" in verdicts:
        print(f"P-W6a: {verdicts['P-W6a']['verdict']}")

    if dry:
        (out / "DRY_RUN_VAL").write_text(
            "validation dry run; nothing here is a result.\n",
            encoding="utf-8", newline="\n")
        print("\nDRY RUN COMPLETE. Re-run without --dry-run-split for the test split.")
        return 0
    if args.limit:
        (out / "LIMITED_SMOKE").write_text(
            f"--limit {args.limit} was used; this is not a complete run.\n",
            encoding="utf-8", newline="\n")
        print("\nLIMITED SMOKE RUN -- no DONE marker written.")
        return 0

    (out / DONE_MARKER).write_text(
        f"closed {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
        f"config_hash {cfg_hash}\ncode_hash {provenance.code_hash()}\n"
        f"arms {len(results)}\n",
        encoding="utf-8", newline="\n")
    print(f"\nwrote {DONE_MARKER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
