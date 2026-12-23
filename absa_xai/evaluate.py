"""THE TWO STAGES, IN THIS ORDER, AND THE ORDER IS THE WHOLE POINT

    stage `eval_*`   reads the test split, once, with everything already
                     decided. It fits nothing, tunes nothing and chooses nothing;
                     it applies a rule file written by `select` and computes
                     metrics. If a `select` output is missing it REFUSES rather
                     than falling back to a default, because a fallback here is a
                     tuning decision made after the test split was opened.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from absa_xai import metrics as M
from absa_xai import models as MD
from absa_xai import provenance
from absa_xai import qc as QC
from absa_xai import round as R
from absa_xai.dataset import ID2LABEL, LABEL2ID, AspectSentimentDataset, load_split
from absa_xai.seal import SealGuard

ROOT = Path(__file__).resolve().parent.parent
SPLITS = {"train": "train.csv", "val": "val.csv", "test": "test.csv"}

DATA_VARIANT_PREFIX = {"asc": "", "doclevel_overall": "doclevel_", "oats": "oats_"}
DATA_VARIANT_UNIT = {"asc": "quadruplet", "doclevel_overall": "review",
                     "oats": "sentence_opinion"}

EXCLUDED_PHASES: frozenset[str] = frozenset({"hp"})

NO_GROUP_KEY = "__no_group__"


def checkpoint_probs(ckpt_dir: Path, instances, batch_size: int = 64) -> np.ndarray:
    """
    Class probabilities from a saved checkpoint, THROUGH THE TRAINING PATH.

    `AspectSentimentDataset` and not `explain.AspectClassifier`, deliberately: the
    numbers in the paper's tables must come from the same code that produced the
    validation numbers the champion was chosen on. G10 is what asserts the OTHER
    path (the explanation path) agrees with this one; if the two ever diverge we
    want the gate to fail, not the tables to move.
    """
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    meta = json.loads((ckpt_dir / "checkpoint.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(ckpt_dir))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(ckpt_dir), dtype=torch.float32)
    if next(model.parameters()).dtype != torch.float32:
        raise RuntimeError(f"{ckpt_dir} did not load as float32")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    ds = AspectSentimentDataset(
        instances, tok,
        max_length=int(meta["max_length"]),
        encoding=str(meta.get("encoding", "text_pair")),
        aspect_input=str(meta.get("aspect_input") or "aspect"))
    out = []
    with torch.no_grad():
        for batch in DataLoader(ds, batch_size=batch_size):
            batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits.float()
            if not torch.isfinite(logits).all():
                raise RuntimeError(
                    f"{ckpt_dir}: non-finite logits at evaluation. A diverged "
                    f"model must not be scored (argmax over NaN silently returns "
                    f"class 0 and ECE returns its BEST value).")
            out.append(torch.softmax(logits, -1).cpu().numpy())
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(out).astype(np.float64)


def fit_nonneural(kind: str, train, seed: int):
    """
    Fit one non-neural floor on TRAIN, and return the fitted model.
    """
    cls = MD.NONNEURAL[kind]
    model = cls(seed=seed) if kind == "svm_tfidf" else cls()
    model.fit(train)
    return model


def _breakdown(y, yhat, keys: Sequence[Any], min_n: int,
               reviews: Sequence[Any] | None = None) -> dict[str, Any]:
    """
    Per-subgroup macro-F1 with the subgroup n PRINTED, always.
    """
    y, yhat = np.asarray(y), np.asarray(yhat)
    revs = None if reviews is None else np.asarray([str(r) for r in reviews])
    norm = [NO_GROUP_KEY if (k is None or str(k).strip() in ("", "None")) else str(k)
            for k in keys]
    out = {}
    for key in sorted(set(norm)):
        m = np.array([k == key for k in norm])
        row = {
            "n": int(m.sum()),
            "group_defined": key != NO_GROUP_KEY,
            "n_reviews": (int(len(np.unique(revs[m]))) if revs is not None else None),
            "admitted": bool(m.sum() >= min_n),
            "macro_f1": M.macro_f1(y[m], yhat[m]),
            "accuracy": float((y[m] == yhat[m]).mean()),
            "class_support": {ID2LABEL[c]: int((y[m] == c).sum())
                              for c in sorted(LABEL2ID.values())},
        }
        if row["n_reviews"] is not None:
            row["instances_per_review"] = round(row["n"] / max(row["n_reviews"], 1), 2)
        out[key] = row
    return out


ECE_MODES = ("argmax", "selected")


def arm_metrics(instances, probs: np.ndarray, preds: np.ndarray, *,
                min_group_n: int, n_boot: int, seed: int,
                ece_mode: str = "argmax") -> dict[str, Any]:
    """
    Every metric for one arm, on one split.
    """
    if ece_mode not in ECE_MODES:
        raise ValueError(f"arm_metrics: ece_mode must be one of {ECE_MODES}")
    y = np.array([i.label for i in instances])
    reviews = [i.review_id for i in instances]
    correct = (preds == y).astype(float)
    out = {
        "n": int(len(y)),
        "n_reviews": int(len({*reviews})),
        "macro_f1": M.macro_f1(y, preds),
        "accuracy": float(correct.mean()),
        "per_class": M.per_class(y, preds, labels=sorted(LABEL2ID.values())),
        "bootstrap_macro_f1_instance": M.bootstrap_ci(
            y, preds, n_resamples=n_boot, seed=seed),
        "bootstrap_macro_f1_review_clustered": M.cluster_bootstrap_macro_f1(
            y, preds, reviews, n_resamples=n_boot, seed=seed),
        "bootstrap_accuracy_review_clustered": M.cluster_bootstrap(
            correct, reviews, n_resamples=n_boot, seed=seed),
        "by_category": _breakdown(y, preds, [i.category for i in instances],
                                  min_group_n, reviews),
        "by_review_type": _breakdown(y, preds, [i.review_type for i in instances],
                                     min_group_n, reviews),
        "by_aspect_explicitness": _breakdown(
            y, preds, ["implicit" if i.is_implicit_aspect else "explicit"
                       for i in instances], min_group_n, reviews),
    }
    if ece_mode == "argmax":
        out["ece"] = M.expected_calibration_error(probs, y)
        out["ece_definition"] = "maximum-probability confidence, 15 bins"
    else:
        out["ece"] = None
        out["ece_selected_class"] = M.expected_calibration_error(probs, y, preds=preds)
        out["ece_definition"] = (
            "SELECTED-CLASS confidence (p of the class this arm predicted), 15 "
            "bins. `ece` is None ON PURPOSE: this arm re-decides labels from its "
            "parent's probabilities, so the maximum-probability ECE is the "
            "PARENT's number and reporting it here would duplicate one value "
            "under two names. The two definitions are different estimands and "
            "must not appear in the same column.")
    return out


def write_preds(path: Path, instances, probs: np.ndarray, preds: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["instance_id", "review_id", "gold", "pred", "correct",
                    "p_pos", "p_neg", "p_neu", "category", "review_type",
                    "is_implicit_aspect"])
        for inst, p, yh in zip(instances, probs, preds):
            w.writerow([inst.instance_id, inst.review_id, inst.sentiment,
                        ID2LABEL[int(yh)], int(int(yh) == inst.label),
                        f"{p[0]:.6f}", f"{p[1]:.6f}", f"{p[2]:.6f}",
                        inst.category or "", inst.review_type or "",
                        int(inst.is_implicit_aspect)])


def phase_of_path(run_dir: Path, p: Path) -> str:
    try:
        rel = p.resolve().relative_to(Path(run_dir).resolve())
    except ValueError:
        return ""
    return rel.parts[0] if rel.parts else ""


def discover_checkpoints(run_dir: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    n_excluded = 0
    for meta in sorted(run_dir.rglob("checkpoint.json")):
        if phase_of_path(run_dir, meta) in EXCLUDED_PHASES:
            n_excluded += 1
            continue
        tag = meta.parent.name
        if tag in found:
            raise SystemExit(
                f"REFUSING: two checkpoints share the directory name {tag!r}:\n"
                f"    {found[tag]}\n    {meta.parent}\n"
                f"  One would silently replace the other and an arm would "
                f"disappear from the evaluation without an error.")
        found[tag] = meta.parent
    if n_excluded:
        print(f"  {n_excluded} checkpoint(s) EXCLUDED from evaluation because "
              f"they belong to {sorted(EXCLUDED_PHASES)}: a hyper-parameter "
              f"search is not a result, and a decision rule fitted on one must "
              f"never be scored on the test split.")
    return found


def assert_arm_row_counts(results: dict[str, Any],
                          rows_by_variant: dict[str, int]) -> None:
    """
    Every arm's row count must equal its DECLARED split's row count.
    """
    bad = []
    for tag, r in sorted(results.items()):
        if "not_run" in r or "n" not in r:
            continue
        v = str(r.get("data_variant", "asc"))
        want = rows_by_variant.get(v)
        if want is None:
            bad.append(f"{tag}: declares data_variant {v!r}, which no split was "
                       f"loaded for")
        elif int(r["n"]) != int(want):
            bad.append(f"{tag}: scored {r['n']} rows but its declared split "
                       f"({v}) has {want}")
    if bad:
        raise SystemExit(
            "REFUSING to write metrics.json: an arm was scored on the wrong "
            "rows.\n  " + "\n  ".join(bad) +
            "\n  A macro-F1 computed over another task's rows looks entirely "
            "plausible and means nothing.")


REQUIRED_SCOPE_FIELDS = ("is_asc", "data_variant", "unit", "paired_with_asc_arms")


def mcnemar_columns(correctness: dict[str, Any],
                    results: dict[str, Any]) -> tuple[list[str], list[str]]:
    """
    (columns, excluded) for `mcnemar_inputs.csv`: only arms whose UNIT is the ASC
    test instance may be a column.
    """
    cols = sorted(a for a in correctness
                  if results.get(a, {}).get("paired_with_asc_arms", True))
    return cols, sorted(set(correctness) - set(cols))


def assert_arm_scope_fields(results: dict[str, Any]) -> None:
    """
    Every arm names its own scope; nothing infers it from a default.

    `not_run` arms are exempt: they have no metrics to scope.
    """
    bad = []
    for tag, r in sorted(results.items()):
        if "not_run" in r:
            continue
        missing = [k for k in REQUIRED_SCOPE_FIELDS if k not in r]
        if missing:
            bad.append(f"{tag}: missing {missing}")
    if bad:
        raise SystemExit(
            "REFUSING to write metrics.json: an arm does not declare its own "
            "scope.\n  " + "\n  ".join(bad) +
            f"\n  Every arm must carry {list(REQUIRED_SCOPE_FIELDS)} as FIELDS. "
            f"A downstream default that happens to be right is not the same "
            f"thing as a declared scope, and the difference is invisible until "
            f"the day it is wrong.")


def stage_select(args, cfg: dict[str, Any]) -> int:
    """
    VALIDATION ONLY. Choose, and write down what was chosen and why.
    """
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = provenance.stamp(cfg, seed=None)
    train = load_split(ROOT / "data" / "processed" / SPLITS["train"])
    val = load_split(ROOT / "data" / "processed" / SPLITS["val"])
    ckpts = discover_checkpoints(Path(args.run_dir))
    if not ckpts:
        print(f"REFUSING: no checkpoint.json under {args.run_dir}. The round did "
              f"not retain checkpoints, so nothing can be selected or evaluated"
              f".", file=sys.stderr)
        return 2

    runs: dict[str, list[tuple[int, float, str]]] = {}
    phase_of: dict[str, str] = {}
    n_excluded_hp = 0
    for rec_path in sorted(Path(args.run_dir).rglob("runs/*.json")):
        phase = phase_of_path(Path(args.run_dir), rec_path)
        if phase in EXCLUDED_PHASES:
            n_excluded_hp += 1
            continue
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        arm = rec["arm"]
        phase_of[arm] = phase
        runs.setdefault(arm, []).append(
            (int(rec["config"]["seed"]), float(rec["val"]["macro_f1"]), rec_path.stem))
    if not runs:
        print(f"REFUSING: no non-{'/'.join(EXCLUDED_PHASES)} run records under "
              f"{args.run_dir}. Selection over a hyper-parameter search only "
              f"would set the tie threshold from a search.", file=sys.stderr)
        return 2
    print(f"  {len(runs)} arm(s) from the confirmatory phases; "
          f"{n_excluded_hp} run record(s) excluded because they belong to "
          f"{sorted(EXCLUDED_PHASES)}")
    selection = {}
    for arm, rows in sorted(runs.items()):
        rows.sort(key=lambda r: (-r[1], r[0]))
        f1s = [r[1] for r in rows]
        selection[arm] = {
            "n_seeds": len(rows),
            "champion_seed": rows[0][0], "champion_tag": rows[0][2],
            "champion_val_macro_f1": rows[0][1],
            "phase": phase_of.get(arm),
            "seed_summary": M.seed_summary(f1s),
            "tie_threshold": M.tie_threshold(M.seed_summary(f1s)["std"]),
            "selection_rule": "highest validation macro-F1; ties by lowest seed. "
                              "The champion is used for Stage D and for the "
                              "single-model test row; the 5-seed mean +/- std is "
                              "the HEADLINE number (Experimental rule 8).",
        }
    (out / "selection.json").write_text(
        json.dumps({"provenance": stamp, "arms": selection}, indent=2), encoding="utf-8")

    rules: dict[str, Any] = {}
    skipped: dict[str, str] = {}
    for tag, ck in sorted(ckpts.items()):
        meta = json.loads((ck / "checkpoint.json").read_text(encoding="utf-8"))
        if str(meta.get("loss")) != "ce":
            continue
        if str(meta.get("aspect_input") or "aspect") != "aspect":
            skipped[tag] = ("aspect_input != 'aspect': post-hoc decision "
                            "rule is defined over the ASC CE arms only, and an "
                            "aspect-blind arm carrying is_asc=True is in a "
                            "results file")
            print(f"  {tag}: NO decision rule fitted -- {skipped[tag]}")
            continue
        probs = checkpoint_probs(ck, val, args.batch_size)
        rule = MD.fit_decision_rule(probs, [i.label for i in val],
                                    [i.label for i in train])
        rules[tag] = {**asdict(rule), "checkpoint": str(ck),
                      "val_macro_f1_argmax": M.macro_f1(
                          [i.label for i in val], probs.argmax(1))}
        print(f"  {tag}: rule={rule.kind} val macro-F1 "
              f"{rule.val_macro_f1:.4f} (argmax {rules[tag]['val_macro_f1_argmax']:.4f})")
    (out / "decision_rules.json").write_text(
        json.dumps({"provenance": stamp,
                    "fitted_on": "data/processed/val.csv ONLY -- the test split is "
                                 "sealed and was not read by this stage",
                    "rules": rules,
                    "not_fitted": skipped}, indent=2), encoding="utf-8")
    print(f"\nselection.json + decision_rules.json -> {out}")
    return 0


def stage_eval(args, cfg: dict[str, Any]) -> int:
    """THE test stage. Applies; never fits."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = provenance.stamp(cfg, seed=None)
    sel_path = Path(args.select_dir) / "selection.json"
    rule_path = Path(args.select_dir) / "decision_rules.json"
    for p in (sel_path, rule_path):
        if not p.exists():
            print(f"REFUSING: {p} is missing. The evaluation stage APPLIES "
                  f"decisions; it does not make them. Run --stage select first.",
                  file=sys.stderr)
            return 2
    selection = json.loads(sel_path.read_text(encoding="utf-8"))["arms"]
    rules = json.loads(rule_path.read_text(encoding="utf-8"))["rules"]

    g2 = QC.g2_test_seal(args.stage)
    print(f"  [{g2.status}] G2: {g2.message}")
    if g2.status != QC.GREEN:
        return 2

    with SealGuard():
        train = load_split(ROOT / "data" / "processed" / SPLITS["train"])
        ckpts = discover_checkpoints(Path(args.run_dir))
        min_n = int(cfg.get("evaluation", {}).get("min_group_n", 30))
        n_boot = int(cfg.get("evaluation", {}).get("bootstrap_resamples", 2000))

        fitted_floors: dict[str, Any] = {}
        floor_failures: dict[str, str] = {}
        for kind in cfg.get("evaluation", {}).get("nonneural_arms", []):
            seeds = cfg["evaluation"].get("nonneural_seeds", {}).get(kind, [42])
            for sd in seeds:
                tag = f"{kind}_seed{sd}" if len(seeds) > 1 else kind
                try:
                    fitted_floors[tag] = (kind, fit_nonneural(kind, train, int(sd)))
                except Exception as exc:
                    floor_failures[tag] = f"{type(exc).__name__}: {exc}"
                    print(f"  {tag}: NOT RUN (fit failed, BEFORE the test split opened) -- "
                          f"{floor_failures[tag]}", file=sys.stderr)
        if fitted_floors:
            print(f"  {len(fitted_floors)} non-neural floor(s) fitted on TRAIN, "
                  f"before the test split opened")

    with SealGuard(allow=True,
                   reason=f"{args.stage}: the classifier benchmark test evaluation, after model "
                          f"selection was final (selection.json {sel_path})") as seal:
        test = load_split(ROOT / "data" / "processed" / SPLITS["test"])
        print(f"  test split opened: {len(test)} instances, "
              f"{len({i.review_id for i in test})} reviews")

        test_by_variant: dict[str, Any] = {"asc": test}
        wanted = set()
        for ck in ckpts.values():
            meta_v = json.loads((ck / "checkpoint.json").read_text(encoding="utf-8"))
            wanted.add(str(meta_v.get("data_variant") or "asc"))
        for v in sorted(wanted - {"asc"}):
            if v not in DATA_VARIANT_PREFIX:
                raise SystemExit(
                    f"REFUSING: a checkpoint declares data_variant {v!r}, which "
                    f"this module does not know. It would otherwise fall back to "
                    f"the ASC test split -- a model of one task scored on "
                    f"another, producing a plausible number that means nothing.")
            path_v = ROOT / "data" / "processed" / f"{DATA_VARIANT_PREFIX[v]}test.csv"
            test_by_variant[v] = load_split(path_v)
            print(f"  {v} test split opened: {len(test_by_variant[v])} rows, "
                  f"{len({i.review_id for i in test_by_variant[v]})} reviews "
                  f"({path_v.name})")

        asc_test = test_by_variant["asc"]

        results: dict[str, Any] = {}
        correctness: dict[str, dict[str, int]] = {}

        for tag, ck in sorted(ckpts.items()):
            arm = json.loads((ck / "checkpoint.json").read_text(encoding="utf-8"))
            variant = str(arm.get("data_variant") or "asc")
            ck_test = test_by_variant[variant]
            probs = checkpoint_probs(ck, ck_test, args.batch_size)
            preds = probs.argmax(1)
            write_preds(out / "preds" / f"{tag}.csv", ck_test, probs, preds)
            results[tag] = arm_metrics(ck_test, probs, preds, min_group_n=min_n,
                                       n_boot=n_boot, seed=args.seed,
                                       ece_mode="argmax")
            results[tag]["checkpoint"] = str(ck)
            results[tag]["is_asc"] = str(arm.get("aspect_input") or "aspect") == "aspect"
            results[tag]["aspect_input"] = str(arm.get("aspect_input") or "aspect")
            results[tag]["decision_rule"] = "argmax"
            results[tag]["trained"] = True
            results[tag]["data_variant"] = variant
            results[tag]["unit"] = DATA_VARIANT_UNIT[variant]
            results[tag]["paired_with_asc_arms"] = (variant == "asc")
            if variant != "asc":
                results[tag]["scope_note"] = (
                    "THE LITERAL THESIS TASK. One row per REVIEW, labelled "
                    "by the review's own overall_sentiment. DESCRIPTIVE ONLY: "
                    "different unit, different target, not paired with any ASC "
                    "arm, absent from mcnemar_inputs.csv by construction.")
            results[tag].update(MD.arm_scope_flags(str(arm.get("model") or "")))
            correctness[tag] = {i.instance_id: int(p == i.label)
                                for i, p in zip(ck_test, preds)}
            print(f"  {tag:44s} macro-F1 {results[tag]['macro_f1']:.4f}")

            if tag in rules:
                rule = MD.DecisionRule(rules[tag]["kind"], rules[tag]["params"],
                                       rules[tag]["val_macro_f1"])
                preds_r = MD.apply_decision_rule(probs, rule)
                rtag = f"{tag}__threshold"
                write_preds(out / "preds" / f"{rtag}.csv", ck_test, probs, preds_r)
                results[rtag] = arm_metrics(ck_test, probs, preds_r, min_group_n=min_n,
                                            n_boot=n_boot, seed=args.seed,
                                            ece_mode="selected")
                results[rtag]["checkpoint"] = str(ck)
                results[rtag]["is_asc"] = results[tag]["is_asc"]
                results[rtag]["aspect_input"] = results[tag]["aspect_input"]
                results[rtag]["trained"] = False
                for k in ("explore", "budget_matched", "provenance_auditable",
                          "registered", "data_variant", "unit",
                          "paired_with_asc_arms", "scope_note"):
                    if k in results[tag]:
                        results[rtag][k] = results[tag][k]
                results[rtag]["decision_rule"] = rules[tag]["kind"]
                results[rtag]["decision_rule_params"] = rules[tag]["params"]
                results[rtag]["paired_with"] = tag
                results[rtag]["note"] = (
                    "SAME probabilities as the CE arm, different decision rule. "
                    "Any comparison against it is a PAIRED comparison of two rules "
                    "over one model, not a comparison of two models.")
                correctness[rtag] = {i.instance_id: int(p == i.label)
                                     for i, p in zip(ck_test, preds_r)}
                print(f"  {rtag:44s} macro-F1 {results[rtag]['macro_f1']:.4f}")

        for tag, reason in sorted(floor_failures.items()):
            results[tag] = {"not_run": reason, "stage_of_failure": "fit (pre-seal)"}

        for tag, (kind, model) in sorted(fitted_floors.items()):
            try:
                probs = model.predict_proba(asc_test)
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                print(f"  {tag}: NOT RUN (inference failed) -- {msg}", file=sys.stderr)
                results[tag] = {"not_run": msg, "stage_of_failure": "predict (in-seal)"}
                continue
            preds = probs.argmax(1)
            write_preds(out / "preds" / f"{tag}.csv", asc_test, probs, preds)
            results[tag] = arm_metrics(asc_test, probs, preds, min_group_n=min_n,
                                       n_boot=n_boot, seed=args.seed)
            cls = MD.NONNEURAL[kind]
            results[tag]["is_asc"] = cls.is_asc
            results[tag]["aspect_blind"] = cls.aspect_blind
            results[tag]["decision_rule"] = "argmax"
            results[tag]["trained"] = False
            results[tag].update({"explore": False, "budget_matched": True,
                                 "provenance_auditable": True, "registered": True})
            correctness[tag] = {i.instance_id: int(p == i.label)
                                for i, p in zip(asc_test, preds)}
            results[tag].update({"data_variant": "asc", "unit": "quadruplet",
                                 "paired_with_asc_arms": True})
            print(f"  {tag:44s} macro-F1 {results[tag]['macro_f1']:.4f}"
                  + ("   [ASPECT-BLIND FLOOR]" if cls.aspect_blind else ""))

        arms, unpaired = mcnemar_columns(correctness, results)
        with (out / "mcnemar_inputs.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["instance_id", "review_id", "gold", *arms])
            for inst in asc_test:
                w.writerow([inst.instance_id, inst.review_id, inst.sentiment,
                            *[correctness[a][inst.instance_id] for a in arms]])
        if unpaired:
            print(f"  {len(unpaired)} arm(s) EXCLUDED from mcnemar_inputs.csv "
                  f"because their unit is not the ASC test instance: {unpaired}")

        assert_arm_row_counts(results,
                              {v: len(t) for v, t in test_by_variant.items()})
        assert_arm_scope_fields(results)
        (out / "metrics.json").write_text(json.dumps(
            {"provenance": stamp, "split": "test", "stage": args.stage,
             "arms": results}, indent=2), encoding="utf-8")
        summary = {
            "provenance": stamp, "stage": args.stage, "split": "test",
            "n_instances": len(asc_test),
            "n_reviews": len({i.review_id for i in asc_test}),
            "n_rows_by_variant": {v: len(t) for v, t in sorted(test_by_variant.items())},
            "arms_evaluated": sorted(correctness),
            "arms_in_mcnemar_inputs": arms,
            "arms_not_paired_with_asc": unpaired,
            "splits_read": {v: f"data/processed/{DATA_VARIANT_PREFIX[v]}test.csv"
                            for v in sorted(test_by_variant)},
            "selection_source": str(sel_path),
            "decision_rule_source": str(rule_path),
            "min_group_n": min_n, "bootstrap_resamples": n_boot,
            "g2": g2.as_dict(),
            "what_this_is_evidence_of": cfg.get("is_evidence_of"),
            "what_this_is_not_evidence_of": cfg.get("is_not_evidence_of"),
            "seal": seal.record(),
        }
    (out / "EVAL_SUMMARY.json").write_text(json.dumps(summary, indent=2),
                                           encoding="utf-8")
    print(f"\nEVAL_SUMMARY.json -> {out}  ({len(summary['arms_evaluated'])} arms; "
          f"{len(summary['seal']['openings'])} test-split read(s) recorded)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="classifier evaluation: `select` (validation only), then a "
                    "stage whose name starts with `eval` (test split)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True,
                    help="`select`, or a name starting with `eval` for the "
                         "test stage")
    ap.add_argument("--run-dir", required=True,
                    help="the round directory holding runs/ and the checkpoints")
    ap.add_argument("--select-dir", help="where stage `select` wrote its outputs "
                                         "(default: --out)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42,
                    help="bootstrap RNG seed; recorded in every CI (it now "
                         "really is -- every bootstrap dict carries `seed`)")
    args = ap.parse_args()
    args.select_dir = args.select_dir or args.out

    cfg = R.load_config(args.config)
    R.refuse_results_main(Path(args.out), cfg)

    is_eval = args.stage.lower().startswith("eval")

    print("=" * 78)
    print(f"EVALUATE  stage={args.stage}  run_dir={args.run_dir}")
    print(f"  IS evidence of     : {cfg.get('is_evidence_of')}")
    print(f"  is NOT evidence of : {cfg.get('is_not_evidence_of')}")
    print("=" * 78)

    if is_eval:
        return stage_eval(args, cfg)
    with SealGuard():
        return stage_select(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
