from __future__ import annotations

import argparse
import csv
import dataclasses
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

from absa_xai import metrics, provenance
from absa_xai import qc as QC
from absa_xai import round as R
from absa_xai import seal as SEAL
from absa_xai.dataset import LABEL2ID, load_split
from absa_xai.evaluate import checkpoint_probs, write_preds

sys.path.insert(0, str(ROOT / "scripts"))

STAGE = "eval_r5"
ROUND_ID = "R5"
SUBSTAGE = "training_composition"

A2_DIR = ROOT / "runs" / "generalisation" / "training_composition"
CONDITIONS = ("matched", "noteacher")
PHASE_DIR = {"matched": A2_DIR / "matched", "noteacher": A2_DIR / "noteacher"}
SEEDS = (42, 43, 44, 45, 46)

OUT_TEST = A2_DIR / "testeval"
OUT_VAL = ROOT / "runs_smoke" / "training_composition_dryrun"

STRATUM = "teacher review"
BOUND = 0.0194
BOUND_SOURCE = ("the null-calibrated equivalence bound on the TEACHER test "
                "stratum -- the smallest delta at which all ten known-null "
                "seed-vs-seed contrasts return EQUIVALENT under THE SAME RULE "
                "THAT DECIDES THIS VERDICT: lo > -delta and hi < delta on the "
                "90% review-clustered interval. NOT `|point| + half-width <= "
                "delta`, a TOST-era formula that reproduces none of five "
                "recorded bounds. NOT the "
                "+/-0.0077 full-test floor; NOT chosen after the data were "
                "read.")
BOOT_SEED = 20260915
BOOT_RESAMPLES = 2000

DONE_MARKER = "DONE_R5_A2_TESTEVAL"

A2_CONFIG = ROOT / "absa_xai" / "config" / "training_composition.yaml"


def checkpoint_for(condition: str, seed: int) -> Path:
    tag = f"deberta-v3-base_wce_text_pair_seed{seed}"
    return PHASE_DIR[condition] / "checkpoints" / tag


def refuse_missing_checkpoints() -> list[str]:
    """Every checkpoint must exist BEFORE the test split is touched.
    """
    missing = []
    for c in CONDITIONS:
        for s in SEEDS:
            d = checkpoint_for(c, s)
            if not (d / "checkpoint.json").is_file():
                missing.append(str(d.relative_to(ROOT).as_posix()))
    return missing


def preds_paths(out: Path, condition: str, seed: int) -> tuple[Path, Path]:
    base = out / "preds" / f"{condition}_seed{seed}"
    return base.with_suffix(".csv"), base.with_suffix(".json")


def read_preds(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def score_one(out: Path, condition: str, seed: int, instances,
              split_name: str, split_sha: str, batch_size: int,
              code_hash: str) -> tuple[np.ndarray, bool]:
    """Return this run's predicted label ids, resuming if they are already on disk.
    """
    csv_path, meta_path = preds_paths(out, condition, seed)
    ckpt = checkpoint_for(condition, seed)
    ckpt_sha = provenance.sha256_file(ckpt / "checkpoint.json")
    if csv_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        problems = []
        if meta.get("split") != split_name:
            problems.append(f"split {meta.get('split')!r} != {split_name!r}")
        if meta.get("split_sha256") != split_sha:
            problems.append("the split file on disk is not the one that was scored")
        if meta.get("checkpoint_json_sha256") != ckpt_sha:
            problems.append("the checkpoint is not the one that was scored")
        if meta.get("code_hash") != code_hash:
            problems.append(f"code_hash {meta.get('code_hash')} != {code_hash}")
        if problems:
            raise SystemExit(
                f"REFUSING to resume {csv_path.relative_to(ROOT).as_posix()}: "
                + "; ".join(problems)
                + ". Delete it deliberately or run at the code and checkpoints it "
                  "was written with; do not score it against this split.")
        rows = read_preds(csv_path)
        if [r["instance_id"] for r in rows] != [i.instance_id for i in instances]:
            raise SystemExit(
                f"REFUSING to resume {csv_path.name}: its instance ids are not "
                f"this split's instance ids, in this order.")
        print(f"    {condition} seed {seed}: RESUMED ({len(rows)} rows)")
        return np.array([LABEL2ID[r["pred"]] for r in rows], dtype=int), True

    t0 = time.time()
    probs = checkpoint_probs(ckpt, instances, batch_size=batch_size)
    preds = probs.argmax(1)
    write_preds(csv_path, instances, probs, preds)
    meta_path.write_text(json.dumps({
        "provenance": provenance.stamp(
            {"stage": STAGE, "substage": SUBSTAGE, "condition": condition,
             "seed": seed, "split": split_name}, seed=seed),
        "condition": condition, "seed": seed, "split": split_name,
        "split_sha256": split_sha, "code_hash": code_hash,
        "checkpoint": ckpt.relative_to(ROOT).as_posix(),
        "checkpoint_json_sha256": ckpt_sha,
        "n_instances": len(instances),
        "seconds": round(time.time() - t0, 2),
    }, indent=2), encoding="utf-8")
    print(f"    {condition} seed {seed}: scored {len(instances)} instances in "
          f"{time.time()-t0:.1f}s -> {csv_path.name}")
    return preds.astype(int), False


def macro_f1_on(y_true: np.ndarray, y_pred: np.ndarray, idx: np.ndarray) -> float:
    return float(metrics.macro_f1(y_true[idx], y_pred[idx]))


def contrast(y_true: np.ndarray, review_ids: np.ndarray,
             preds: dict[str, dict[int, np.ndarray]], mask: np.ndarray,
             label: str) -> dict[str, Any]:
    sel = np.flatnonzero(mask)
    yt = y_true[sel]
    rid = review_ids[sel]
    per_seed: dict[str, dict[str, float]] = {c: {} for c in CONDITIONS}
    yp: dict[str, dict[int, np.ndarray]] = {c: {} for c in CONDITIONS}
    for c in CONDITIONS:
        for s in SEEDS:
            p = preds[c][s][sel]
            yp[c][s] = p
            per_seed[c][str(s)] = float(metrics.macro_f1(yt, p))

    x = np.array([per_seed["matched"][str(s)] for s in SEEDS])
    y = np.array([per_seed["noteacher"][str(s)] for s in SEEDS])
    tost = metrics.tost(x, y, BOUND)
    wil = metrics.wilcoxon(x, y)

    def seed_mean_diff(idx: np.ndarray) -> float:
        a = float(np.mean([metrics.macro_f1(yt[idx], yp["matched"][s][idx])
                           for s in SEEDS]))
        b = float(np.mean([metrics.macro_f1(yt[idx], yp["noteacher"][s][idx])
                           for s in SEEDS]))
        return a - b

    seed_mean_diff.__name__ = "seed_mean_macro_f1_difference"
    clusters = rid.tolist()
    ci90 = metrics.cluster_bootstrap_statistic(
        clusters, seed_mean_diff, n_resamples=BOOT_RESAMPLES, alpha=0.10,
        seed=BOOT_SEED)
    ci95 = metrics.cluster_bootstrap_statistic(
        clusters, seed_mean_diff, n_resamples=BOOT_RESAMPLES, alpha=0.05,
        seed=BOOT_SEED)

    mcn = {f"seed{s}": dataclasses.asdict(
        metrics.mcnemar_exact(yp["matched"][s] == yt, yp["noteacher"][s] == yt))
        for s in SEEDS}
    holm = metrics.holm({k: float(v["p_value"]) for k, v in mcn.items()
                         if v.get("p_value") is not None})

    inside = (ci90["lo"] > -BOUND) and (ci90["hi"] < BOUND)
    excludes_zero = (ci90["lo"] > 0) or (ci90["hi"] < 0)
    if inside:
        verdict = "EQUIVALENT"
    elif excludes_zero and abs(ci90["point"]) > BOUND:
        verdict = "DIFFERENT"
    else:
        verdict = "INCONCLUSIVE"

    return {
        "evaluation_set": label,
        "n_instances": int(sel.size),
        "n_reviews": len(set(clusters)),
        "per_seed_macro_f1": per_seed,
        "seed_summary": {c: metrics.seed_summary(
            [per_seed[c][str(s)] for s in SEEDS]) for c in CONDITIONS},
        "mean_difference_matched_minus_noteacher": float(x.mean() - y.mean()),
        "bound": BOUND, "bound_source": BOUND_SOURCE,
        "tost_seed_paired": dict(
            tost, role="reported beside the verdict; NOT the adjudicator -- "
                       " decision rule is the 90% review-clustered "
                       "interval below"),
        "wilcoxon_seed_paired": dict(
            wil, minimum_attainable_two_sided_p_at_n5=0.0625,
            note="a two-sided Wilcoxon on 5 pairs cannot return p < 0.0625; "
                 "'not significant' here is not evidence of a null, which is "
                 "why the null claim is made by TOST"),
        "clustered_bootstrap_ci90_on_seed_mean_difference": ci90,
        "clustered_bootstrap_ci95_on_seed_mean_difference": ci95,
        "mcnemar_exact_per_seed": mcn,
        "mcnemar_holm_adjusted": holm,
        "verdict": verdict,
        "decision_rule": (
            "EQUIVALENT iff the 90% review-clustered interval on the seed-mean "
            "difference lies wholly inside (-0.0194, +0.0194); DIFFERENT iff it "
            "excludes 0 AND the point estimate is outside the bound; "
            "INCONCLUSIVE otherwise. Declared as before the data were "
            "read."),
    }


def readout_identity() -> dict[str, Any]:
    """Everything that makes this read-out THIS read-out, in one dict.
    """
    cfg = R.load_config(A2_CONFIG)
    return {
        "round_config": A2_CONFIG.relative_to(ROOT).as_posix(),
        "round_config_hash": provenance.config_hash(cfg),
        "conditions": list(CONDITIONS),
        "seeds": [int(s) for s in SEEDS],
        "stratum": STRATUM,
        "bound": BOUND,
        "boot_seed": BOOT_SEED,
        "boot_resamples": BOOT_RESAMPLES,
        "harness": Path(__file__).name,
        "harness_sha256": provenance.sha256_file(Path(__file__).resolve()),
    }








def main() -> int:
    ap = argparse.ArgumentParser(description="training-composition read-out (validation or test)")
    ap.add_argument("--split", required=True, choices=["val", "test"],
                    help="`val` is a full dry run on validation, written to "
                         "runs_smoke/; `test` is the read-out on the test split.")
    ap.add_argument("--out-dir", default="",
                    help="override the output directory. IGNORED for --split "
                         "val, which is always redirected to runs_smoke/.")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke: score only the first N instances (validation only)")
    ap.add_argument("--skip-qc", action="store_true",
                    help="skip the QC gates (validation only)")
    args = ap.parse_args()

    sealed = args.split == "test"
    if sealed and args.limit:
        print("REFUSING: --limit with --split test. Use --split val --limit N.",
              file=sys.stderr)
        return 8
    if sealed and args.skip_qc:
        print("REFUSING: --skip-qc with --split test.", file=sys.stderr)
        return 2

    out = (OUT_VAL if not sealed
           else (ROOT / args.out_dir if args.out_dir else OUT_TEST))
    if sealed:
        R.refuse_write_into_closed_round(out, "the training-composition test read-out")
    out.mkdir(parents=True, exist_ok=True)

    code_hash = provenance.code_hash()
    print(f"=== training-composition read-out -- split {args.split} ===")
    print(f"  code_hash {code_hash}")
    print(f"  out       {out.relative_to(ROOT).as_posix()}")

    if not args.skip_qc:
        gates = ["G0", "G1", "G2", "G4", "G12"]
        results, ok = QC.run(gates)
        for r in results:
            print(f"  [{r.status}] {r.gate}: {r.message}")
        if not ok:
            print("REFUSING TO START: a QC gate is red.", file=sys.stderr)
            return 2

    missing = refuse_missing_checkpoints()
    if missing:
        print(f"REFUSING: {len(missing)} of {len(CONDITIONS)*len(SEEDS)} A2 "
              f"checkpoints are missing: {missing}. Train the training_composition "
              f"phases with absa_xai.round first.", file=sys.stderr)
        return 2
    print(f"  checkpoints: {len(CONDITIONS)*len(SEEDS)} present")

    seal_action = "none -- dry run"
    opening_config_hash = ""
    if sealed:
        opening_config_hash = provenance.config_hash(readout_identity())
        g = QC.g2_test_seal(STAGE)
        print(f"  [{g.status}] G2: {g.message}")
        if g.status != QC.GREEN:
            print("REFUSING: the test split is not built. Nothing was read.",
                  file=sys.stderr)
            return 2
        seal_action = "test split read"

    split_path = ROOT / "data" / "processed" / ("test.csv" if sealed else "val.csv")
    split_sha = provenance.sha256_file(split_path)

    if sealed:
        guard_cm = SEAL.open_one_family(
            "edurabsa",
            reason=(f"{STAGE}/{SUBSTAGE}: training-composition read-out on the "
                    f"test split, after both conditions' training and "
                    f"hyper-parameters were final"))
    else:
        guard_cm = SEAL.SealGuard()

    with guard_cm as guard:
        instances = load_split(split_path)
        if args.limit:
            instances = instances[:args.limit]
            print(f"  SMOKE: first {len(instances)} instances only -- these "
                  f"numbers are not results")
        print(f"  {args.split} split: {len(instances)} instances, "
              f"{len({i.review_id for i in instances})} reviews")

        preds: dict[str, dict[int, np.ndarray]] = {c: {} for c in CONDITIONS}
        for c in CONDITIONS:
            for s in SEEDS:
                preds[c][s], _ = score_one(out, c, s, instances, args.split,
                                           split_sha, args.batch_size, code_hash)

    y_true = np.array([i.label for i in instances], dtype=int)
    review_ids = np.array([i.review_id for i in instances])
    rtype = np.array([i.review_type or "UNKNOWN" for i in instances])

    stratum_mask = rtype == STRATUM
    if not stratum_mask.any():
        print(f"REFUSING: no instance in this split carries review_type "
              f"{STRATUM!r}. The primary read-out has no denominator.",
              file=sys.stderr)
        return 3

    report = {
        "provenance": provenance.stamp(
            {"stage": STAGE, "substage": SUBSTAGE, "split": args.split,
             "bound": BOUND, "boot_seed": BOOT_SEED,
             "boot_resamples": BOOT_RESAMPLES}, seed=BOOT_SEED),
        "split": args.split,
        "split_file": split_path.relative_to(ROOT).as_posix(),
        "split_sha256": split_sha,
        "is_evidence_of": (
            "the macro-F1 cost, on the teacher stratum, of removing the teacher "
            "sub-domain from a training set of fixed size (6,507 instances), for "
            "one fine-tuned DeBERTa-v3 ASC model over 5 seeds"),
        "is_not_evidence_of": (
            " cross-sub-domain generalisation contrast -- THIS IS NOT THE "
            " ARM and may not be called one; anything about the "
            "university sub-domain; anything outside EduRABSA; any claim whose "
            "interval would need to include the variance of drawing a different "
            "composition-preserving subsample"),
        "primary": contrast(y_true, review_ids, preds, stratum_mask,
                            f"{STRATUM} stratum"),
        "secondary_full_split": contrast(y_true, review_ids, preds,
                                         np.ones_like(stratum_mask), "full split"),
        "seal": guard.record() if sealed else {
            "evaluation_stage": False,
            "note": "DRY RUN on validation under a CLOSED guard; nothing sealed "
                    "was read and no opening was joined"},
        "seal_action": seal_action,
        "seal_opening_config_hash": opening_config_hash,
        "smoke_limit": int(args.limit),
    }
    (out / "a2_readout.json").write_text(json.dumps(report, indent=2),
                                         encoding="utf-8")

    p = report["primary"]
    print(f"\n  {STRATUM} stratum: n={p['n_instances']} "
          f"({p['n_reviews']} reviews)")
    for c in CONDITIONS:
        ss = p["seed_summary"][c]
        print(f"    {c:<10} macro-F1 {ss['mean']:.4f} +/- {ss['std']:.4f}")
    ci = p["clustered_bootstrap_ci90_on_seed_mean_difference"]
    print(f"    difference (matched - noteacher) "
          f"{p['mean_difference_matched_minus_noteacher']:+.4f}  "
          f"90% CI [{ci['lo']:+.4f}, {ci['hi']:+.4f}]  bound +/-{BOUND}")
    print(f"    VERDICT {p['verdict']}  -- adjudicated ONLY by the 90% "
          f"interval against +/-{BOUND}")
    print(f"    reported beside it, not adjudicating: seed-paired TOST p = "
          f"{p['tost_seed_paired'].get('p_value')}")
    print(f"  wrote {(out / 'a2_readout.json').relative_to(ROOT).as_posix()}")

    if sealed:
        _now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        (out / DONE_MARKER).write_text(
            f"training-composition test read-out complete at {_now}\n"
            f"code_hash {code_hash}\n",
            encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
