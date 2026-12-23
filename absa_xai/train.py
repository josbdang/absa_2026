"""
one arm, one seed. Writes metrics, per-instance predictions, telemetry.

Plain PyTorch loop rather than Trainer: the custom losses need their own G7c
telemetry per batch, and transformers v5 removed several TrainingArguments this
project's idioms assumed (warmup_ratio among them). An explicit loop is fewer
moving parts than fighting the API.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from absa_xai import encoding as ENC
from absa_xai import metrics as M
from absa_xai import models as MD
from absa_xai import provenance
from absa_xai.dataset import (ID2LABEL, AspectSentimentDataset, Instance,
                             load_split, marker_text)
from absa_xai.losses import build_loss
from absa_xai.seal import SealGuard

ROOT = Path(__file__).resolve().parent.parent

DATA_VARIANTS = {"asc": "", "doclevel_overall": "doclevel_", "oats": "oats_"}

G6_GROUPING = {"asc": "review", "doclevel_overall": "review", "oats": "sentence"}

ASPECT_BLIND_VARIANTS = frozenset({"doclevel_overall"})

VARIANTS_NOT_YET_BUILT: frozenset[str] = frozenset()

FILESYSTEM_KEYS = ("out_dir", "save_checkpoint", "tag_suffix")


def identity_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The part of an arm's config that IS the experiment. Hash this, not `vars`."""
    return {k: v for k, v in cfg.items() if k not in FILESYSTEM_KEYS}


def filesystem_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Where this run put its files. Recorded, never hashed."""
    return {k: cfg.get(k) for k in FILESYSTEM_KEYS}


def evaluate(model, loader, device) -> dict[str, Any]:
    model.eval()
    logits_all, labels_all = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            logits_all.append(out.logits.float().cpu())
            labels_all.append(labels)
    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)
    if not torch.isfinite(logits).all():
        n_bad = int((~torch.isfinite(logits)).any(dim=1).sum())
        raise RuntimeError(
            f"evaluate(): {n_bad}/{logits.shape[0]} rows have non-finite logits -- "
            f"the model diverged. Refusing to report metrics on NaN."
        )
    probs = torch.softmax(logits, dim=-1).numpy()
    preds = logits.argmax(-1).numpy()
    y = labels.numpy()
    return {
        "macro_f1": M.macro_f1(y, preds),
        "accuracy": float((preds == y).mean()),
        "ece": M.expected_calibration_error(probs, y),
        "per_class": M.per_class(y, preds, labels=[0, 1, 2]),
        "preds": preds, "labels": y, "probs": probs,
    }


def encoding_form(inst: Instance, encoding: str) -> str:
    """
    The INPUT FORM this instance will actually be encoded in.

    Under `marker`, `AspectSentimentDataset.encode` falls back to the text-pair
    form whenever `dataset.marker_text` cannot locate the aspect span in the text
    (`applied is False`). This mirrors that decision WITHOUT tokenising, so G6 can
    tell a genuine aspect swap from an accidental change of input format.
    Under `text_pair` there is only one form, so this is constant.
    """
    if encoding != "marker":
        return "text_pair"
    return "marker" if marker_text(inst)[1] else "text_pair"


def g6_aspect_conditioning(model, tokenizer, instances: list[Instance], device,
                           encoding: str, max_length: int,
                           max_pairs: int = 0,
                           sample_seed: int = 0,
                           aspect_input: str = "aspect",
                           grouping: str = "review") -> dict[str, Any]:
    """    Restricted to reviews with >=2 DISTINCT aspect surfaces, so the permutation is
    a real alternative rather than a no-op.
    """
    from absa_xai import foils

    if grouping not in ("review", "sentence"):
        raise ValueError(f"G6 grouping must be 'review' or 'sentence', got "
                         f"{grouping!r}")
    gk = foils.sentence_group_key if grouping == "sentence" else None
    pairs = foils.foil_pairs(instances, max_pairs=max_pairs,
                             sample_seed=sample_seed, group_key=gk)
    if not pairs:
        return {"g6_binding_fraction": None, "g6_n_pairs": 0,
                "g6_max_pairs": max_pairs, "g6_sample_seed": sample_seed,
                "g6_binding_fraction_form_identical": None,
                "g6_binding_fraction_form_changed": None,
                "g6_form_changed_pairs": 0, "g6_n_form_identical_pairs": 0,
                "g6_n_moved_form_identical": 0, "g6_n_moved_form_changed": 0,
                "foil_policy": foils.FOIL_POLICY, "foil_digest": None,
                "g6_grouping": grouping,
                "n_pairs": 0, "n_reviews": 0}
    summary = foils.foil_summary(pairs)

    ds_true = AspectSentimentDataset([p[0] for p in pairs], tokenizer,
                                     max_length=max_length, encoding=encoding,
                                     aspect_input=aspect_input)
    swapped = []
    for inst, alt in pairs:
        d = dict(inst.__dict__)
        d["aspect"] = alt
        swapped.append(Instance(**d))
    ds_swap = AspectSentimentDataset(swapped, tokenizer, max_length=max_length,
                                     encoding=encoding, aspect_input=aspect_input)

    form_changed = np.array(
        [encoding_form(t, encoding) != encoding_form(s, encoding)
         for (t, _), s in zip(pairs, swapped)], dtype=bool)

    def preds_of(ds):
        loader = DataLoader(ds, batch_size=64)
        return evaluate(model, loader, device)["preds"]

    p_true, p_swap = preds_of(ds_true), preds_of(ds_swap)
    moved = p_true != p_swap
    same_form = ~form_changed
    n_same = int(same_form.sum())
    n_changed = int(form_changed.sum())
    return {
        "g6_binding_fraction": float(moved.mean()),
        "g6_binding_fraction_form_identical":
            float(moved[same_form].mean()) if n_same else None,
        "g6_binding_fraction_form_changed":
            float(moved[form_changed].mean()) if n_changed else None,
        "g6_form_changed_pairs": n_changed,
        "g6_n_form_identical_pairs": n_same,
        "g6_n_moved_form_identical": int(moved[same_form].sum()) if n_same else 0,
        "g6_n_moved_form_changed": int(moved[form_changed].sum()) if n_changed else 0,
        "g6_n_pairs": len(pairs),
        "g6_max_pairs": max_pairs,
        "g6_sample_seed": sample_seed,
        "g6_grouping": grouping,
        **summary,
    }


def g6_category_arm(model, tokenizer, val_inst: list[Instance], device,
                    target_input: str, max_length: int
                    ) -> tuple[dict[str, Any], dict[str, Any]]:
    from absa_xai import category as CAT
    from absa_xai import foils
    from absa_xai import qc as QC

    def enc_ids(text, aspect, category):
        return CAT.encode_target(tokenizer, text, aspect, category, mode=target_input,
                                 max_length=max_length, align_words=False).input_ids

    def predict(triples):
        rows = [Instance(**{**inst_proto.__dict__, "text": t, "aspect": a,
                            "category": c})
                for t, a, c in triples]
        ds = CAT.make_category_dataset(rows, tokenizer, max_length, target_input)
        return evaluate(model, DataLoader(ds, batch_size=64), device)["preds"]

    inst_proto = val_inst[0]
    res = QC.g6t_target_conditioning(predict, enc_ids, val_inst, arm=target_input)
    g6_target = res.as_dict()

    if target_input == "category_only":
        g6 = {"g6_binding_fraction": None, "g6_n_pairs": 0,
              "g6_not_applicable": "category_only: the aspect is not an input",
              "foil_policy": foils.FOIL_POLICY, "g6_grouping": "review"}
        return g6, g6_target
    pairs = foils.foil_pairs(val_inst)
    summary = foils.foil_summary(pairs)
    triples_true = [(i.text, i.aspect, i.category) for i, _ in pairs]
    triples_swap = [(i.text, (None if alt == CAT.IMPLICIT_PLACEHOLDER else alt),
                     i.category) for i, alt in pairs]
    moved = np.asarray(predict(triples_true)) != np.asarray(predict(triples_swap))
    g6 = {"g6_binding_fraction": float(moved.mean()) if len(pairs) else None,
          "g6_n_pairs": len(pairs), "g6_n_moved": int(moved.sum()),
          "g6_note": "aspect swap with the CATEGORY HELD FIXED (category arm)",
          "g6_grouping": "review", **summary}
    return g6, g6_target


def save_selected_checkpoint(model, tokenizer, best: dict[str, Any],
                             best_state: dict[str, Any] | None, ckpt_dir: Path,
                             cfg: dict[str, Any], fs_cfg: dict[str, Any],
                             seed: int) -> Path:
    """    Factored out of `run` for exactly that reason -- a claim that can only be
    tested by spending a GPU-hour does not get tested.
    """
    if best_state is None or best.get("epoch", -1) < 0:
        raise RuntimeError(
            "refusing to save a checkpoint: no epoch was selected, so the weights "
            "in memory are the LAST epoch's, not the best. See.")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(best_state)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    (ckpt_dir / "checkpoint.json").write_text(json.dumps({
        "model": cfg.get("model"), "loss": cfg.get("loss"),
        "encoding": cfg.get("encoding"), "aspect_input": cfg.get("aspect_input"),
        "data_variant": cfg.get("data_variant", "asc"),
        "target_input": cfg.get("target_input", "aspect"),
        "seed": seed, "max_length": cfg.get("max_length"),
        "selected_epoch": best["epoch"],
        "selected_val_macro_f1": best["macro_f1"],
        "selection_metric": "val macro-F1 (validation only; test stays sealed)",
        "saved_weights_are": "the SELECTED epoch, restored before saving",
        "provenance": provenance.stamp(cfg, seed=seed),
        "filesystem": fs_cfg,
        "env": provenance.env_snapshot(),
    }, indent=2), encoding="utf-8")
    print(f"  checkpoint -> {ckpt_dir} (epoch {best['epoch']}, "
          f"val macro-F1 {best['macro_f1']:.4f})")
    return ckpt_dir


def arm_name_from_args(args) -> str:
    """
    The arm NAME (everything but `_seed{n}`), as a pure function of the parsed CLI.

    KEEP PURE: no filesystem, no globals, nothing but `args`.
    """
    suffix = "_doclevel" if args.aspect_input == "none" else ""
    if args.data_variant != "asc":
        suffix = f"_{args.data_variant}"
    name = f"{Path(args.model).name}_{args.loss}_{args.encoding}{suffix}"
    tgt = getattr(args, "target_input", "aspect")
    if tgt != "aspect":
        name = f"{name}_tgt-{tgt}"
    if args.tag_suffix:
        name = f"{name}_{args.tag_suffix}"
    return name


def arm_tag_from_args(args) -> str:
    """The full run tag: the arm name with `_seed{n}` LAST. See above."""
    return f"{arm_name_from_args(args)}_seed{args.seed}"


def run(args) -> dict[str, Any]:
    """
    Train one arm. THE WHOLE FUNCTION RUNS UNDER A CLOSED `SealGuard`.

    This is three lines and it converts "training never reads the test split"
    from a design claim into a process-level refusal.
    """
    with SealGuard():
        return _run(args)


def _run(args) -> dict[str, Any]:
    full_cfg = vars(args).copy()
    cfg = identity_config(full_cfg)
    fs_cfg = filesystem_config(full_cfg)
    seed_info = provenance.set_global_seed(
        args.seed, deterministic=args.determinism != "off",
        strict=args.determinism == "strict")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.data_variant in ASPECT_BLIND_VARIANTS and args.aspect_input != "none":
        raise SystemExit(
            f"REFUSING: --data-variant {args.data_variant} with --aspect-input "
            f"{args.aspect_input}. The document-level splits have NO aspect "
            f"column at all, so an 'aspect-conditioned' arm over them would be "
            f"conditioned on the implicit placeholder for every row -- an ASC "
            f"model shape trained on review-level labels with a constant aspect. "
            f"That is not a configuration, it is a category error.")
    prefix = DATA_VARIANTS[args.data_variant]
    if getattr(args, "train_csv", ""):
        rel = str(args.train_csv).replace("\\", "/")
        if Path(rel).is_absolute() or rel.startswith("..") or ":" in rel:
            raise SystemExit(
                f"REFUSING: --train-csv {args.train_csv!r} must be a path "
                f"RELATIVE to the repository root (e.g. "
                f"runs/generalisation/training_composition/data/"
                f"train_match.csv). An absolute path would put the machine into "
                f"config_hash.")
        train_path = ROOT / rel
        if not train_path.is_file():
            raise SystemExit(f"REFUSING: --train-csv {rel} does not exist.")
        train_inst = load_split(train_path)
        print(f"  training split OVERRIDDEN: {rel} ({len(train_inst)} instances)")
    else:
        train_inst = load_split(ROOT / "data" / "processed" / f"{prefix}train.csv")
    val_inst = load_split(ROOT / "data" / "processed" / f"{prefix}val.csv")
    if args.train_frac < 1.0:
        n = int(len(train_inst) * args.train_frac)
        train_inst = train_inst[:n]

    target_input = getattr(args, "target_input", "aspect")
    if target_input == "aspect":
        ds_train = AspectSentimentDataset(train_inst, tokenizer, args.max_length,
                                          args.encoding, args.aspect_input)
        ds_val = AspectSentimentDataset(val_inst, tokenizer, args.max_length,
                                        args.encoding, args.aspect_input)
    else:
        if (args.data_variant != "asc" or args.encoding != "text_pair"
                or args.aspect_input != "aspect"):
            raise SystemExit(
                f"REFUSING: --target-input {target_input} is defined only for "
                f"--data-variant asc --encoding text_pair --aspect-input aspect "
                f"(got {args.data_variant}/{args.encoding}/{args.aspect_input}).")
        from absa_xai import category as CAT
        ds_train = CAT.make_category_dataset(train_inst, tokenizer, args.max_length,
                                             target_input)
        ds_val = CAT.make_category_dataset(val_inst, tokenizer, args.max_length,
                                           target_input)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, dtype=torch.float32)
    if next(model.parameters()).dtype != torch.float32:
        raise RuntimeError(f"{args.model} did not load as float32")
    if args.encoding == "marker":
        model.resize_token_embeddings(len(tokenizer))
    model.to(device)

    loss_fn = build_loss(args.loss, class_weights=ds_train.class_weights().to(device),
                         gamma=args.gamma)
    loss_fn.to(device)

    dl_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, drop_last=False)
    dl_val = DataLoader(ds_val, batch_size=64)

    steps = len(dl_train) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

    best = {"macro_f1": -1.0, "epoch": -1}
    best_state, patience, telemetry = None, 0, []
    t0 = time.time()

    for epoch in range(args.epochs):
        model.train()
        ep_tel: list[dict[str, float]] = []
        for batch in dl_train:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if len(ep_tel) < 50:
                ep_tel.append(loss_fn.telemetry(logits.detach(), labels))
        telemetry.append({k: float(np.mean([t[k] for t in ep_tel])) for k in ep_tel[0]}
                         if ep_tel else {})

        ev = evaluate(model, dl_val, device)
        print(f"  epoch {epoch+1}/{args.epochs}  val macro-F1 {ev['macro_f1']:.4f}  "
              f"acc {ev['accuracy']:.4f}  ECE {ev['ece']:.4f}")
        if ev["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": ev["macro_f1"], "accuracy": ev["accuracy"],
                    "ece": ev["ece"], "per_class": ev["per_class"], "epoch": epoch}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= args.patience:
                print(f"  early stop at epoch {epoch+1}")
                break

    if best_state is None or best["epoch"] < 0:
        raise RuntimeError(
            f"no epoch was ever selected (best={best!r}). Every validation "
            f"macro-F1 failed a strict `>` against the initial -1.0, which means "
            f"they were NaN. Refusing to save or report a model that no epoch "
            f"selected.")
    model.load_state_dict(best_state)
    train_seconds = time.time() - t0

    if args.save_checkpoint:
        save_selected_checkpoint(model, tokenizer, best, best_state,
                                 Path(args.save_checkpoint), cfg, fs_cfg,
                                 seed=args.seed)

    final = evaluate(model, dl_val, device)
    if args.data_variant not in G6_GROUPING:
        raise SystemExit(
            f"REFUSING: data variant {args.data_variant!r} has no entry in "
            f"train.G6_GROUPING, so the unit a G6 foil is drawn from is "
            f"undeclared. Defaulting to the review is what made G6 unfalsifiable "
            f"on a sentence-annotated corpus; declare the unit instead.")
    g6_target = None
    if target_input == "aspect":
        g6 = g6_aspect_conditioning(model, tokenizer, val_inst, device,
                                    args.encoding, args.max_length,
                                    max_pairs=args.g6_max_pairs,
                                    sample_seed=args.g6_sample_seed,
                                    aspect_input=args.aspect_input,
                                    grouping=G6_GROUPING[args.data_variant])
    else:
        g6, g6_target = g6_category_arm(model, tokenizer, val_inst, device,
                                        target_input, args.max_length)

    arm = arm_name_from_args(args)
    out_dir = Path(args.out_dir)
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    (out_dir / "preds").mkdir(parents=True, exist_ok=True)

    record = {
        "arm": arm, "model": args.model, "loss": args.loss, "encoding": args.encoding,
        "aspect_input": args.aspect_input,
        "data_variant": args.data_variant,
        "unit": "quadruplet" if args.data_variant == "asc" else "review",
        "paired_with_asc_arms": args.data_variant == "asc",
        "is_asc": args.aspect_input == "aspect",
        "task": (
            "ASC (aspect-conditioned)" if args.aspect_input == "aspect"
            else ("DOCUMENT-LEVEL reference arm (review text only, NO aspect "
                  "input), over the QUADRUPLET label --. Paired with the "
                  "ASC arms instance by instance. NOT an ASC result."
                  if args.data_variant == "asc" else
                  "THE LITERAL THESIS TASK: one row per REVIEW, "
                  "label = the review's own overall_sentiment, input = review "
                  "text. A DIFFERENT UNIT and a DIFFERENT TARGET from every "
                  "other arm in this round, so it is a DESCRIPTIVE reference "
                  "row and is never paired with, or subtracted from, an ASC "
                  "number.")),
        **MD.arm_scope_flags(str(args.model)),
        "provenance": provenance.stamp(cfg, seed=args.seed),
        "seed_info": seed_info, "config": cfg,
        "filesystem": fs_cfg,
        "cli_args": list(sys.argv[1:]),
        "train_seconds": round(train_seconds, 1),
        "n_train": len(ds_train), "n_val": len(ds_val),
        "class_counts_train": ds_train.class_counts(),
        "marker_fallbacks": ds_train.marker_fallbacks,
        "best_epoch": best["epoch"],
        "val": {k: final[k] for k in ("macro_f1", "accuracy", "ece", "per_class")},
        "loss_telemetry_per_epoch": telemetry,
        "g6": g6,
        "target_input": target_input,
        "g6_target": g6_target,
        "n_val_exceeds_max_length": getattr(ds_val, "n_exceeds_max_length", 0),
        "n_train_exceeds_max_length": getattr(ds_train, "n_exceeds_max_length", 0),
    }
    tag = arm_tag_from_args(args)

    import csv
    with open(out_dir / "preds" / f"{tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["instance_id", "gold", "pred", "p_pos", "p_neg", "p_neu"])
        for inst, y, p, pr in zip(val_inst, final["labels"], final["preds"], final["probs"]):
            w.writerow([inst.instance_id, ID2LABEL[int(y)], ID2LABEL[int(p)],
                        f"{pr[0]:.6f}", f"{pr[1]:.6f}", f"{pr[2]:.6f}"])
    (out_dir / "runs" / f"{tag}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    restricted = g6.get("g6_binding_fraction_form_identical")
    g6_txt = ("UNDEFINED" if g6.get("g6_binding_fraction") is None
              else f"{g6['g6_binding_fraction']:.3f}")
    print(f"  -> val macro-F1 {final['macro_f1']:.4f} | ECE {final['ece']:.4f} | "
          f"G6 binding {g6_txt} (n={g6['g6_n_pairs']}"
          + (f", form-identical {restricted:.3f} on {g6['g6_n_form_identical_pairs']}"
             if restricted is not None else "")
          + f") | {train_seconds:.0f}s")
    if g6_target is not None:
        print(f"  G6t [{g6_target['status']}] {g6_target['message']}")
    if g6.get("g6_form_changed_pairs"):
        print(f"     G6 note: {g6['g6_form_changed_pairs']} pair(s) change ENCODING FORM "
              f"(implicit-aspect fallback); their binding fraction is "
              f"{g6['g6_binding_fraction_form_changed']:.3f} and they are EXCLUDED "
              f"from the form-identical statistic the G6 floor is derived from.")
    return record


def build_parser() -> argparse.ArgumentParser:
    """
    The CLI, exposed as a function so a test can ask it what its defaults ARE.
    """
    ap = argparse.ArgumentParser(description="Train one arm, one seed (val only; test stays sealed)")
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--loss", default="ce",
                    choices=["ce", "wce", "focal_g1", "focal_g2",
                             "focal_g1_alpha", "focal_g2_alpha", "threshold"])
    ap.add_argument("--encoding", default="text_pair", choices=["text_pair", "marker"])
    ap.add_argument("--aspect-input", default="aspect", choices=["aspect", "none"])
    ap.add_argument("--target-input", default="aspect",
                    choices=["aspect", "aspect_category", "category_only"])
    ap.add_argument("--data-variant", default="asc", choices=sorted(DATA_VARIANTS),
                    help="WHICH SPLIT FAMILY the arm trains on. `asc` is "
                         "data/processed/{train,val}.csv, one row per QUADRUPLET, "
                         "labelled by the aspect's polarity. `doclevel_overall` is "
                         "data/processed/doclevel_{train,val}.csv, one row per "
                         "REVIEW, labelled by the review's own overall_sentiment "
                         "-- the LITERAL THESIS TASK. The two have different "
                         "units and different targets and are never pooled.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--max-length", type=int, default=ENC.DEFAULT_MAX_LENGTH)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--train-csv", default="",
                    help="The generalisation runs A2: replace the TRAINING split with this "
                         "CSV, given RELATIVE to the repository root. The "
                         "validation split is never overridden. Part of the "
                         "arm's experimental identity, so it is hashed into "
                         "config_hash; an absolute path is refused because it "
                         "would make that hash machine-dependent."),
    ap.add_argument("--g6-max-pairs", type=int, default=0)
    ap.add_argument("--g6-sample-seed", type=int, default=0)
    ap.add_argument("--determinism", default="strict", choices=["strict", "warn", "off"])
    ap.add_argument("--out-dir", default=str(ROOT / "runs_smoke" / "stage_a"))
    ap.add_argument("--tag-suffix", default="",
                    help="appended to the arm tag so that a phase varying "
                         "hyper-parameters outside {model, loss, encoding, seed} "
                         "produces distinct filenames. Set by the round driver "
                         "from the phase's `tag_keys`; it is a FILESYSTEM key and "
                         "is not part of config_hash.")
    ap.add_argument("--save-checkpoint", default="",
                    help="directory to write the SELECTED (best-epoch) weights, "
                         "tokenizer and checkpoint.json to; empty = do not save")
    return ap






def main() -> int:
    args = build_parser().parse_args()
    print(f"[{args.model} | {args.loss} | {args.encoding} | "
          f"aspect_input {args.aspect_input} | seed {args.seed}]")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
