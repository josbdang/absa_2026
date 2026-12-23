from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa_xai import category as CAT
from absa_xai import metrics as M
from absa_xai import provenance
from absa_xai import output_lock as RV
from absa_xai.dataset import LABEL2ID, load_split
from absa_xai.seal import SealGuard

CFG_PATH = ROOT / "absa_xai" / "config" / "category_model_training.yaml"
DRIVER_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]

FLAG = {"model": "--model", "loss": "--loss", "encoding": "--encoding", "lr": "--lr",
        "batch_size": "--batch-size", "weight_decay": "--weight-decay",
        "epochs": "--epochs", "patience": "--patience", "max_length": "--max-length",
        "determinism": "--determinism"}


def load_config(path: Path = CFG_PATH) -> dict:
    import yaml
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict) or "round_dir" not in cfg:
        raise SystemExit(f"{path}: not a category-model training config")
    return cfg


def stamp(cfg: dict) -> dict[str, Any]:
    s = dict(provenance.stamp(cfg, seed=None))
    s["driver_sha256"] = DRIVER_SHA
    return s


def out_dir(args, cfg: dict) -> Path:
    p = (ROOT / args.out) if args.out and not Path(args.out).is_absolute() else (
        Path(args.out) if args.out else ROOT / "runs" / str(cfg["round_dir"]))
    return RV.refuse_results_main_revision(p)


def original_runs(cfg: dict) -> dict[int, dict]:
    o = cfg["original_arm"]
    out = {}
    for s in cfg["train"]["seeds"]:
        p = ROOT / o["runs_dir"] / f"{o['tag']}_seed{s}.json"
        out[int(s)] = json.loads(p.read_text(encoding="utf-8"))
    return out


def _argval(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else None


def stage_check(args, cfg: dict) -> int:
    t = cfg["train"]
    bad = []
    for s, rec in original_runs(cfg).items():
        argv = rec["cli_args"]
        for k, flag in FLAG.items():
            got = _argval(argv, flag)
            if got is None or str(got) != str(t[k]) and not _num_eq(got, t[k]):
                bad.append(f"seed {s}: {flag} original={got!r} config={t[k]!r}")
        if int(_argval(argv, "--seed")) != int(s):
            bad.append(f"seed {s}: recorded --seed differs")
    if bad:
        raise SystemExit("REFUSING: config differs from the original audited arm:\n  "
                         + "\n  ".join(bad))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(t["model"])
    facts = {}
    with SealGuard():
        for split in ("train", "val"):
            insts = load_split(ROOT / "data" / "processed" / f"{split}.csv")
            imp = [i for i in insts if i.is_implicit_aspect]
            facts[split] = {
                "n": len(insts), "n_implicit": len(imp),
                "n_missing_category": sum(1 for i in insts if not (i.category or "").strip()),
                "n_missing_category_implicit": sum(1 for i in imp if not (i.category or "").strip()),
                "n_categories": len({i.category for i in insts}),
                "truncation": CAT.truncation_report(tok, insts, int(t["max_length"])),
                "truncation_implicit": CAT.truncation_report(tok, imp, int(t["max_length"]))}
        train_cats = {i.category for i in load_split(ROOT / "data" / "processed" / "train.csv")}
        facts["val_categories_unseen_in_train"] = sorted(
            {i.category for i in load_split(ROOT / "data" / "processed" / "val.csv")} - train_cats)
    out = out_dir(args, cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "check.json").write_text(json.dumps({"settings_match_original": True, **facts,
                                                "provenance": stamp(cfg)}, indent=2),
                                    encoding="utf-8")
    print(json.dumps(facts, indent=2))
    return 0


def _num_eq(a, b) -> bool:
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def tag_of(cfg: dict, target: str, seed: int) -> str:
    return f"{Path(cfg['train']['model']).name}_{cfg['train']['loss']}_" \
           f"{cfg['train']['encoding']}_tgt-{target}_seed{seed}"


def stage_train(args, cfg: dict) -> int:
    out = out_dir(args, cfg)
    tdir = out / "train"
    tdir.mkdir(parents=True, exist_ok=True)
    t = cfg["train"]
    env = dict(os.environ)
    targets = [args.only_target] if args.only_target else list(t["target_inputs"])
    seeds = [int(args.only_seed)] if args.only_seed else [int(s) for s in t["seeds"]]
    for target in targets:
        for seed in seeds:
            tag = tag_of(cfg, target, seed)
            if (tdir / "runs" / f"{tag}.json").exists() and (tdir / "preds" / f"{tag}.csv").exists():
                print(f"  skip {tag} (done)")
                continue
            cmd = [sys.executable, "-m", "absa_xai.train"]
            for k, flag in FLAG.items():
                cmd += [flag, str(t[k])]
            cmd += ["--seed", str(seed), "--target-input", target,
                    "--g6-max-pairs", "0", "--g6-sample-seed", "0",
                    "--out-dir", str(tdir),
                    "--save-checkpoint", str(tdir / "checkpoints" / tag)]
            if args.epochs_override:
                i = cmd.index("--epochs")
                cmd[i + 1] = str(args.epochs_override)
            if args.train_frac:
                cmd += ["--train-frac", str(args.train_frac)]
            print(f"=== {tag} ===")
            rc = subprocess.call(cmd, cwd=str(ROOT), env=env)
            if rc != 0:
                print(f"FAILED {tag} (exit {rc})")
                return rc
    return 0


def _preds(path: Path) -> dict[str, tuple[int, int]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["instance_id"]: (LABEL2ID[r["gold"]], LABEL2ID[r["pred"]])
                for r in csv.DictReader(fh)}


def _strata_f1(preds: dict[str, tuple[int, int]], implicit: set[str]) -> dict[str, float]:
    out = {}
    for name, keep in (("all", lambda i: True), ("explicit", lambda i: i not in implicit),
                       ("implicit", lambda i: i in implicit)):
        ys = [(g, p) for i, (g, p) in preds.items() if keep(i)]
        y, yh = np.array([a for a, _ in ys]), np.array([b for _, b in ys])
        out[f"{name}_macro_f1"] = float(M.macro_f1(y, yh))
        out[f"{name}_accuracy"] = float((y == yh).mean())
    return out


def _t_interval(x: list[float]) -> dict[str, float]:
    from scipy import stats
    a = np.asarray(x, float)
    h = float(stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)))
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)),
            "ci95_lo": float(a.mean() - h), "ci95_hi": float(a.mean() + h),
            "min": float(a.min()), "max": float(a.max()), "n": len(a)}


def refuse_partial_seed_set(present: list[int], declared: list[int], out: Path) -> None:
    missing = sorted(set(declared) - set(present))
    if missing and RV.is_under_results_main(out):
        raise SystemExit(f"REFUSING: selection on Main needs all declared seeds {sorted(declared)}; "
                         f"missing {missing}")


def stage_select(args, cfg: dict) -> int:
    out = out_dir(args, cfg)
    tdir = out / "train"
    t = cfg["train"]
    o = cfg["original_arm"]
    with SealGuard():
        implicit = {i.instance_id for i in load_split(ROOT / "data" / "processed" / "val.csv")
                    if i.is_implicit_aspect}
    orig = {}
    for s, rec in original_runs(cfg).items():
        orig[s] = {"val_macro_f1": rec["val"]["macro_f1"], "val_accuracy": rec["val"]["accuracy"],
                   **_strata_f1(_preds(ROOT / o["preds_dir"] / f"{o['tag']}_seed{s}.csv"), implicit)}
    res: dict[str, Any] = {"original": {"per_seed": orig}, "provenance": stamp(cfg)}
    for target in t["target_inputs"]:
        per = {}
        for s in t["seeds"]:
            tag = tag_of(cfg, target, int(s))
            rp = tdir / "runs" / f"{tag}.json"
            if not rp.exists():
                continue
            rec = json.loads(rp.read_text(encoding="utf-8"))
            per[int(s)] = {"val_macro_f1": rec["val"]["macro_f1"],
                           "val_accuracy": rec["val"]["accuracy"],
                           "best_epoch": rec["best_epoch"],
                           "checkpoint": str((tdir / "checkpoints" / tag).relative_to(ROOT)),
                           "g6t_status": (rec.get("g6_target") or {}).get("status"),
                           **_strata_f1(_preds(tdir / "preds" / f"{tag}.csv"), implicit)}
        if not per:
            continue
        refuse_partial_seed_set(sorted(per), [int(x) for x in t["seeds"]], out)
        best = max(per.items(), key=lambda kv: (kv[1]["val_macro_f1"], -kv[0]))
        block = {"per_seed": per, "n_seeds": len(per),
                 "selected_seed": best[0], "selected": best[1],
                 "seed_rule": cfg["selection"]["seed_rule"]}
        for key in ("val_macro_f1", "implicit_macro_f1", "explicit_macro_f1"):
            block[f"{key}_mean_sd"] = _t_interval([v[key] for v in per.values()]) if len(per) > 1 else None
            common = sorted(set(per) & set(orig))
            if len(common) > 1:
                block[f"{key}_matched_seed_diff_vs_original"] = {
                    "seeds": common, "diffs": [per[s][key] - orig[s][key] for s in common],
                    **_t_interval([per[s][key] - orig[s][key] for s in common]),
                    "note": "same seed IDs as blocking replicates; descriptive interval"}
        res[target] = block
    (out / "selection.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: (v.get("selected_seed"), v.get("val_macro_f1_mean_sd"))
                      for k, v in res.items() if isinstance(v, dict) and "per_seed" in v
                      and k != "original"}, indent=2, default=str))
    return 0


def stage_prior(args, cfg: dict) -> int:
    out = out_dir(args, cfg)
    out.mkdir(parents=True, exist_ok=True)
    with SealGuard():
        train = load_split(ROOT / "data" / "processed" / "train.csv")
        val = load_split(ROOT / "data" / "processed" / "val.csv")
    res: dict[str, Any] = {"provenance": stamp(cfg)}
    for subset in cfg["prior"]["subsets"]:
        pr = CAT.CategoryPrior.fit(train, subset=subset)
        rows = []
        for i in val:
            lab, seen = pr.predict(i.category)
            rows.append((i, LABEL2ID[i.sentiment], LABEL2ID[lab], seen))
        blk = {"global_majority": pr.global_majority, "rule": pr.by_category,
               "n_val_unseen_category": sum(1 for r in rows if not r[3])}
        for name, keep in (("all", lambda i: True), ("explicit", lambda i: not i.is_implicit_aspect),
                           ("implicit", lambda i: i.is_implicit_aspect)):
            sel = [r for r in rows if keep(r[0])]
            y, yh = np.array([r[1] for r in sel]), np.array([r[2] for r in sel])
            blk[f"{name}_macro_f1"] = float(M.macro_f1(y, yh))
            blk[f"{name}_accuracy"] = float((y == yh).mean())
            blk[f"{name}_n"] = len(sel)
        blk["train_counts"] = pr.counts
        res[subset] = blk
    (out / "category_prior_val.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk.endswith(("macro_f1", "n",
                                                                         "unseen_category"))}
                      for k, v in res.items() if k != "provenance"}, indent=2))
    return 0


def stage_report(args, cfg: dict) -> int:
    out = out_dir(args, cfg)
    tdir = out / "train" / "runs"
    g6 = {}
    for p in sorted(tdir.glob("*.json")) if tdir.exists() else []:
        rec = json.loads(p.read_text(encoding="utf-8"))
        g6[p.stem] = {"g6_target": rec.get("g6_target"), "g6_aspect_swap": rec.get("g6"),
                      "n_val_exceeds_max_length": rec.get("n_val_exceeds_max_length"),
                      "n_train_exceeds_max_length": rec.get("n_train_exceeds_max_length")}
    rep = {"g6": g6, "provenance": stamp(cfg),
           "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    for name in ("check.json", "selection.json", "category_prior_val.json"):
        p = out / name
        rep[name] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    (out / "w2_train_summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for k, v in g6.items():
        gt = v["g6_target"] or {}
        print(f"  {k}: G6t [{gt.get('status')}] {gt.get('message')}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Category-conditioned model: training and validation")
    ap.add_argument("--stage", required=True,
                    choices=["check", "train", "select", "prior", "report"])
    ap.add_argument("--out", default="")
    ap.add_argument("--only-target", default="", choices=["", "aspect_category", "category_only"])
    ap.add_argument("--only-seed", type=int, default=0)
    ap.add_argument("--epochs-override", type=int, default=0, help="smoke runs only")
    ap.add_argument("--train-frac", type=float, default=0.0, help="smoke runs only")
    args = ap.parse_args(argv)
    cfg = load_config()
    pilot_knobs = bool(args.epochs_override or args.train_frac)
    if pilot_knobs and RV.is_under_results_main(out_dir(args, cfg)):
        raise SystemExit("REFUSING: --epochs-override / --train-frac are smoke run knobs and "
                         "may not write into runs/.")
    return {"check": stage_check, "train": stage_train, "select": stage_select,
            "prior": stage_prior, "report": stage_report}[args.stage](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
