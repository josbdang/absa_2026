"""  Three mechanisms here make that impossible rather than unlikely:

WHAT IT DOES NOT DO
  It does not decide anything and it does not read the test split (that is
  `absa_xai/evaluate.py`, the one stage entitled to open the test split).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

ARM_KEYS: dict[str, str] = {
    "model": "--model",
    "loss": "--loss",
    "encoding": "--encoding",
    "aspect_input": "--aspect-input",
    "data_variant": "--data-variant",
    "seed": "--seed",
    "lr": "--lr",
    "batch_size": "--batch-size",
    "weight_decay": "--weight-decay",
    "epochs": "--epochs",
    "patience": "--patience",
    "max_length": "--max-length",
    "gamma": "--gamma",
    "train_frac": "--train-frac",
    "train_csv": "--train-csv",
    "g6_max_pairs": "--g6-max-pairs",
    "g6_sample_seed": "--g6-sample-seed",
    "determinism": "--determinism",
}

NON_CLI_ARM_KEYS: frozenset[str] = frozenset({"hyperparams_borrowed_from"})

_ARM_KEY_COLLISION = NON_CLI_ARM_KEYS & set(ARM_KEYS)
if _ARM_KEY_COLLISION:
    raise RuntimeError(
        f"absa_xai.round: {sorted(_ARM_KEY_COLLISION)} is declared BOTH as a "
        f"train.py flag (ARM_KEYS) and as record-only (NON_CLI_ARM_KEYS). One "
        f"of those two readings makes `arm_argv` drop the flag from the command "
        f"line while the run record still looks normal. Decide which it is.")
del _ARM_KEY_COLLISION


REPLAY_FIELDS = (
    ("val", "macro_f1"), ("val", "accuracy"), ("val", "ece"), ("val", "per_class"),
    ("g6", "g6_binding_fraction"), ("g6", "g6_n_pairs"), ("g6", "foil_digest"),
    ("g6", "g6_form_changed_pairs"), ("g6", "g6_n_form_identical_pairs"),
    ("g6", "g6_n_moved_form_identical"), ("g6", "g6_n_moved_form_changed"),
    ("seed_info", "deterministic_algorithms"), ("seed_info", "cublas_workspace_config_ok"),
    ("best_epoch",), ("class_counts_train",), ("marker_fallbacks",),
)

DETERMINISM_ACHIEVED = {"strict": "strict", "warn": "warn_only", "off": "disabled"}


def load_config(path: str | Path) -> dict[str, Any]:
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict) or "phases" not in cfg:
        raise ValueError(f"{path}: expected a mapping with a `phases` key")
    return cfg


def expand_arms(phase: dict[str, Any]) -> list[dict[str, Any]]:
    defaults = dict(phase.get("defaults") or {})
    grid = dict(phase.get("grid") or {})
    for k in list(defaults) + list(grid):
        if k not in ARM_KEYS:
            raise ValueError(
                f"unknown arm key {k!r}. Known keys: {sorted(ARM_KEYS)}. "
                f"A key that is not recognised would be silently dropped, so it is "
                f"an error instead.")
    if not grid:
        return [defaults]
    keys = list(grid)
    return [dict(defaults, **dict(zip(keys, combo)))
            for combo in product(*(grid[k] for k in keys))]


def tag_suffix(arm: dict[str, Any], phase: dict[str, Any]) -> str:
    """
    The disambiguating suffix for a phase that varies hyper-parameters.

    `phase["tag_keys"]` is EXPLICIT in the config rather than derived from which
    keys happen to appear in `grid`: a derived rule would change an arm's filename
    the day someone moves a key from `defaults` to `grid`, and a filename that
    moves is a resume that silently re-runs. Values are rendered with `repr`-free
    formatting so `0.00002` and `2e-05` cannot produce two different tags for one
    number.
    """
    keys = list(phase.get("tag_keys") or [])
    if not keys:
        return ""
    parts = []
    for k in keys:
        if k not in arm:
            raise ValueError(
                f"tag_keys names {k!r}, which is not an arm key in this phase. "
                f"A tag key that does not exist would silently produce identical "
                f"tags for different arms.")
        v = arm[k]
        v = f"{float(v):g}" if isinstance(v, float) else str(v)
        parts.append(f"{k}{v}".replace(" ", "").replace("/", "-"))
    return "_".join(parts)


def assert_unique_tags(arms: list[dict[str, Any]], phase: dict[str, Any]) -> None:
    """
    Refuse a phase whose arms do not have distinct tags.
    """
    seen: dict[str, dict[str, Any]] = {}
    for arm in arms:
        t = arm_tag(arm, phase)
        if t in seen:
            raise SystemExit(
                f"REFUSING: two arms in this phase share the tag {t!r}:\n"
                f"    {json.dumps(seen[t], sort_keys=True)}\n"
                f"    {json.dumps(arm, sort_keys=True)}\n"
                f"  They would write the same runs/{t}.json and preds/{t}.csv. "
                f"Add the varying key(s) to this phase's `tag_keys`.")
        seen[t] = arm


class HyperparamsFileMissing(SystemExit):
    """
    The winners file does not exist yet -- EXPECTED before the hp phase has run.

      HyperparamsFileMissing : expected pre-hp, dry-run may continue and says so.
      SystemExit (bare)      : the file is THERE and this phase's model is not in
                               it. Fatal, in a dry run as well as in a real one.
    """


def apply_hyperparams(arms: list[dict[str, Any]], phase: dict[str, Any]
                      ) -> list[dict[str, Any]]:
    """
    Inject the per-model hyper-parameters chosen by an earlier phase.

    Config:
        hyperparams_from: runs/classifier_benchmark/hp/hp_winners.json
        hyperparams_keys: [lr, batch_size]

    The file maps model -> {key: value}. A model with no entry is an ERROR, not a
    default: silently training one encoder at a different learning rate from the
    others would break the equal-budget claim the whole benchmark rests on.
    """
    src = phase.get("hyperparams_from")
    if not src:
        return arms
    keys = list(phase.get("hyperparams_keys") or ("lr", "batch_size"))
    path = ROOT / str(src)
    if not path.exists():
        raise HyperparamsFileMissing(
            f"REFUSING: this phase takes its hyper-parameters from {path}, which "
            f"does not exist. Run the hyper-parameter phase first, then "
            f"scripts/select_hyperparameters.py. This phase does NOT have defaults to fall "
            f"back on -- a fallback here would silently train the benchmark at "
            f"hyper-parameters nobody selected.")
    winners = json.loads(path.read_text(encoding="utf-8")).get("winners") or {}
    alias = {str(k): str(v) for k, v in (phase.get("hyperparams_alias") or {}).items()}
    out = []
    for arm in arms:
        model = str(arm["model"])
        source = model
        if model not in winners and model in alias:
            source = alias[model]
            if source not in winners:
                raise SystemExit(
                    f"REFUSING: {model!r} is aliased to {source!r}, which is also "
                    f"absent from {path}. An alias points at a model that WAS "
                    f"searched; pointing it at another gap is not a fix.")
            if not bool(arm.get("explore")) and not bool(phase.get("explore")):
                raise SystemExit(
                    f"REFUSING: {model!r} would borrow {source!r}'s "
                    f"hyper-parameters, but this arm is not declared "
                    f"`explore: true`. A CONTROLLED arm trained at another "
                    f"model's operating point is not budget-matched, and the "
                    f"benchmark's equal-budget claim would be false while every "
                    f"record looked normal.")
        if source not in winners:
            raise SystemExit(
                f"REFUSING: {path} has no entry for {model!r}. Every model in a "
                f"controlled benchmark must be trained at ITS OWN selected "
                f"hyper-parameters or the equal-budget claim is false. Winners "
                f"present: {sorted(winners)}")
        merged = dict(arm)
        for k in keys:
            if k not in winners[source]:
                raise SystemExit(f"REFUSING: {path} entry for {source!r} has no {k!r}")
            merged[k] = winners[source][k]
        if source != model:
            merged["hyperparams_borrowed_from"] = source
        out.append(merged)
    return out


def arm_tag(arm: dict[str, Any], phase: dict[str, Any] | None = None) -> str:
    """
    Must match absa_xai/train.py's own naming, or resume would never fire.
    """
    suffix = "_doclevel" if str(arm.get("aspect_input", "aspect")) == "none" else ""
    variant = str(arm.get("data_variant", "asc"))
    if variant != "asc":
        suffix = f"_{variant}"
    tag = (f"{Path(str(arm['model'])).name}_{arm['loss']}_{arm['encoding']}"
           f"{suffix}")
    extra = tag_suffix(arm, phase or {})
    if extra:
        tag = f"{tag}_{extra}"
    return f"{tag}_seed{arm['seed']}"


def arm_argv(arm: dict[str, Any], out_dir: Path,
             checkpoint_dir: Path | None = None,
             phase: dict[str, Any] | None = None) -> list[str]:
    argv = [sys.executable, "-m", "absa_xai.train"]
    for k, v in arm.items():
        if k in ARM_KEYS:
            argv += [ARM_KEYS[k], str(v)]
        elif k in NON_CLI_ARM_KEYS:
            continue
        else:
            raise SystemExit(
                f"REFUSING: arm key {k!r} is neither a train.py flag (ARM_KEYS) "
                f"nor a declared record-only key (NON_CLI_ARM_KEYS). Known "
                f"flags: {sorted(ARM_KEYS)}; record-only: "
                f"{sorted(NON_CLI_ARM_KEYS)}. Dropping it would run an arm the "
                f"config does not describe; adding it to NON_CLI_ARM_KEYS is a "
                f"deliberate declaration, not a default.")
    argv += ["--out-dir", str(out_dir)]
    extra = tag_suffix(arm, phase or {})
    if extra:
        argv += ["--tag-suffix", extra]
    if checkpoint_dir is not None:
        argv += ["--save-checkpoint", str(checkpoint_dir)]
    return argv


def arm_record_only(arm: dict[str, Any]) -> dict[str, Any]:
    """    Returns `{}` -- not None -- for an ordinary arm, so a reader never branches.
    """
    return {k: arm[k] for k in sorted(NON_CLI_ARM_KEYS) if k in arm}













def refuse_results_main(out_dir: Path, cfg: dict[str, Any] | None = None) -> None:
    refuse_write_into_closed_round(out_dir, "this run's output")


VALIDATION_RECORD_KEYS = (
    "tag", "arm", "model", "loss", "encoding", "aspect_input", "data_variant",
    "unit", "is_asc", "seed", "phase", "val_macro_f1", "val_accuracy", "val_ece",
    "val_neutral_f1", "best_epoch",
)


def validation_records(run_dir: Path | str) -> list[dict[str, Any]]:
    """
    Every training run record under `run_dir`, reduced to validation fields only.

    The reduction is the point. A resolver that is handed the full record could
    read a test quantity by accident (or by a later edit that nobody notices);
    one that is handed only `VALIDATION_RECORD_KEYS` cannot read a test quantity
    FROM THE RECORDS IT IS GIVEN, and that is a property of the DATA rather than
    of the reader's discipline.
    """
    run_dir = Path(run_dir)
    out: list[dict[str, Any]] = []
    for runs in sorted(p for p in run_dir.rglob("runs") if p.is_dir()):
        if "evaluation" in runs.parts:
            raise SystemExit(
                f"REFUSING: {runs} lies under an `evaluation/` directory. "
                f"validation_records reads TRAINING records only; the evaluation "
                f"tree is where the test-derived artefacts are.")
        phase = runs.parent.name
        for f in sorted(runs.glob("*.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            val = rec.get("val") or {}
            per_class = (val.get("per_class") or {}).get("f1") or []
            out.append({
                "tag": f.stem,
                "arm": rec.get("arm"),
                "model": rec.get("model"),
                "loss": rec.get("loss"),
                "encoding": rec.get("encoding"),
                "aspect_input": rec.get("aspect_input"),
                "data_variant": rec.get("data_variant"),
                "unit": rec.get("unit"),
                "is_asc": bool(rec.get("is_asc")),
                "seed": (rec.get("provenance") or {}).get("seed"),
                "phase": phase,
                "val_macro_f1": val.get("macro_f1"),
                "val_accuracy": val.get("accuracy"),
                "val_ece": val.get("ece"),
                "val_neutral_f1": (per_class[2] if len(per_class) > 2 else None),
                "best_epoch": rec.get("best_epoch"),
            })
    bad = {k for r in out for k in r} - set(VALIDATION_RECORD_KEYS)
    if bad:
        raise SystemExit(f"validation_records leaked non-whitelisted key(s) {sorted(bad)}")
    return out


def _asc_records(records: list[dict[str, Any]], exclude_phases=("hp",)
                 ) -> list[dict[str, Any]]:
    return [r for r in records
            if r.get("is_asc") and r.get("data_variant") == "asc"
            and r.get("phase") not in set(exclude_phases)]


def _mean_by_arm(records: list[dict[str, Any]], field: str = "val_macro_f1"
                 ) -> dict[str, float]:
    acc: dict[str, list[float]] = {}
    for r in records:
        v = r.get(field)
        if v is None or r.get("arm") is None:
            continue
        acc.setdefault(str(r["arm"]), []).append(float(v))
    return {a: sum(v) / len(v) for a, v in acc.items() if v}


def _rule_val_best_loss(records, arg=None):
    """Per model: the loss whose 5-seed mean VALIDATION macro-F1 is highest."""
    asc = _asc_records(records)
    means = _mean_by_arm(asc)
    model_of = {str(r["arm"]): str(r["model"]) for r in asc if r.get("arm")}
    best: dict[str, tuple[str, float]] = {}
    for arm, m in means.items():
        mdl = model_of[arm]
        if mdl not in best or m > best[mdl][1] or (m == best[mdl][1] and arm < best[mdl][0]):
            best[mdl] = (arm, m)
    return sorted(a for a, _ in best.values())


def _rule_val_best_arm(records, arg=None):
    means = _mean_by_arm(_asc_records(records))
    if not means:
        return []
    top = max(means.values())
    return sorted(a for a, m in means.items() if m == top)[:1]


def _rule_matched_ce(records, arg=None):
    """Per model: the cross-entropy arm. Selects nothing -- it READS no metric."""
    return sorted({str(r["arm"]) for r in _asc_records(records)
                   if r.get("loss") == "ce" and r.get("arm")})


def _rule_all_asc_arms(records, arg=None):
    """Every ASC arm. A rule that selects nothing is still a rule, and saying so
    is better than leaving a contrast's arm set implicit."""
    return sorted({str(r["arm"]) for r in _asc_records(records) if r.get("arm")})


def _rule_fixed(records, arg=None):
    if not arg:
        raise SystemExit("arms_rule 'fixed:' requires a tag, e.g. fixed:roberta-base_ce_text_pair")
    wanted = [w.strip() for w in str(arg).split("+") if w.strip()]
    known = {str(r["arm"]) for r in records if r.get("arm")}
    missing = [w for w in wanted if w not in known]
    if missing:
        raise SystemExit(
            f"arms_rule fixed:{arg}: arm(s) {missing} appear in NO validation "
            f"record under the declared records directory. A fixed arm name that "
            f"matches nothing selects nothing, and an empty contrast still "
            f"produces a verdict row.")
    return sorted(wanted)


ARMS_RULES: dict[str, dict[str, Any]] = {
    "val_best_loss": {"fn": _rule_val_best_loss, "takes_arg": False,
                      "reads": "validation macro-F1 of training run records"},
    "val_best_arm": {"fn": _rule_val_best_arm, "takes_arg": False,
                     "reads": "validation macro-F1 of training run records"},
    "matched_ce": {"fn": _rule_matched_ce, "takes_arg": False,
                   "reads": "nothing -- structural (loss == 'ce')"},
    "all_asc_arms": {"fn": _rule_all_asc_arms, "takes_arg": False,
                     "reads": "nothing -- structural"},
    "fixed": {"fn": _rule_fixed, "takes_arg": True,
              "reads": "nothing -- the tag is named in the config"},
}


def parse_arms_rule(rule: str) -> tuple[str, str | None]:
    text = str(rule or "").strip()
    name, _, arg = text.partition(":")
    return name.strip(), (arg.strip() or None)


def resolve_arms_rule(rule: str, records: list[dict[str, Any]]) -> list[str]:
    """The arm tags a whitelisted rule produces from VALIDATION records alone."""
    name, arg = parse_arms_rule(rule)
    if name not in ARMS_RULES:
        raise SystemExit(
            f"arms_rule {rule!r} is not on the whitelist {sorted(ARMS_RULES)}. "
            f"The whitelist exists so that 'this contrast names its arms from "
            f"validation alone' is a checked property rather than a sentence.")
    spec = ARMS_RULES[name]
    if spec["takes_arg"] and not arg:
        raise SystemExit(f"arms_rule {rule!r} needs an argument after the colon")
    if not spec["takes_arg"] and arg:
        raise SystemExit(f"arms_rule {rule!r} takes no argument")
    return list(spec["fn"](records, arg))


def validate_contrast_registry(cfg: dict[str, Any],
                               records: list[dict[str, Any]] | None = None,
                               ) -> dict[str, Any]:
    """
    Check every contrast in `cfg["contrast_registry"]`, and report.

    Raises SystemExit on the first structural problem; returns a per-contrast
    report otherwise. `records` defaults to `validation_records()` over the
    directory each contrast names in `records_dir` (or the declared plan's default).
    """
    reg = cfg.get("contrast_registry") or {}
    if not reg:
        raise SystemExit(
            "REFUSING: this config declares no `contrast_registry:`. Every round "
            "that adjudicates a prediction must name each contrast's arms by a "
            "rule computable from validation alone.")
    default_dir = reg.get("records_dir")
    contrasts = reg.get("contrasts") or {}
    declared_in_entry = [str(x) for x in (reg.get("declared_in_entry") or [])]
    if declared_in_entry:
        missing = sorted(set(declared_in_entry) - set(contrasts))
        extra = sorted(set(contrasts) - set(declared_in_entry))
        if missing or extra:
            raise SystemExit(
                f"the contrast declared plan does not match the analysis plan "
                f"entry's contrast list.\n"
                f"  in the entry, absent from the declared plan : {missing}\n"
                f"  in the declared plan, absent from the entry : {extra}\n"
                f"A contrast the declared plan does not carry is a contrast clause "
                f"(b) never checks.")
    required = ("question", "arms_rule", "arms", "unit", "n",
                "test_or_interval", "sidedness", "correction_family")
    cache: dict[str, list[dict[str, Any]]] = {}
    report: dict[str, Any] = {"records_dir_default": default_dir,
                              "declared_in_entry": declared_in_entry,
                              "contrasts": {}}
    for cid, c in sorted(contrasts.items()):
        missing = [k for k in required if k not in c]
        if missing:
            raise SystemExit(
                f"contrast {cid!r} is missing declared plan field(s) {missing}. A "
                f"contrast without its unit, n, test, sidedness and correction "
                f"family is not declared, it is described.")
        rdir = c.get("records_dir") or default_dir
        if records is not None:
            recs = records
        else:
            if not rdir:
                raise SystemExit(f"contrast {cid!r}: no records_dir")
            if rdir not in cache:
                cache[rdir] = validation_records(ROOT / str(rdir))
            recs = cache[rdir]
        produced = resolve_arms_rule(str(c["arms_rule"]), recs)
        declared = [str(a) for a in (c["arms"] or [])]
        if sorted(declared) != sorted(produced):
            raise SystemExit(
                f"contrast {cid!r}: the arms DECLARED in the config are not the "
                f"arms its declared rule produces from validation records.\n"
                f"  arms_rule : {c['arms_rule']}\n"
                f"  declared  : {sorted(declared)}\n"
                f"  produced  : {sorted(produced)}\n"
                f"This is the check that would have caught a champion named by "
                f"the TEST-best loss.")
        report["contrasts"][cid] = {
            "arms_rule": c["arms_rule"], "arms": sorted(produced),
            "records_dir": rdir, "unit": c["unit"], "n": c["n"],
            "test_or_interval": c["test_or_interval"],
            "sidedness": c["sidedness"],
            "correction_family": c["correction_family"],
        }
    return report


SEED_RULES = {
    "val_best_seed_within_arm":
        "the seed with the highest VALIDATION macro-F1 inside the champion arm",
}


def resolve_champion(cfg: dict[str, Any],
                     records: list[dict[str, Any]] | None = None
                     ) -> dict[str, Any]:
    ch = cfg.get("champion") or {}
    if not ch:
        raise SystemExit("REFUSING: this config declares no `champion:` block.")
    rdir = ch.get("records_dir")
    recs = records if records is not None else validation_records(ROOT / str(rdir))
    arms = resolve_arms_rule(str(ch["arm_rule"]), recs)
    if len(arms) != 1:
        raise SystemExit(
            f"champion.arm_rule {ch['arm_rule']!r} produced {arms}; a champion is "
            f"exactly one arm.")
    if str(ch.get("resolved_arm")) != arms[0]:
        raise SystemExit(
            f"champion.resolved_arm is {ch.get('resolved_arm')!r} but "
            f"{ch['arm_rule']!r} produces {arms[0]!r} from validation records "
            f"alone. Naming the champion any other way is how a TEST-derived "
            f"selection enters a analysis plan.")
    rule = str(ch.get("seed_rule"))
    if rule not in SEED_RULES:
        raise SystemExit(
            f"champion.seed_rule {rule!r} is not on the whitelist "
            f"{sorted(SEED_RULES)} -- none of whose members reads a test artefact.")
    mine = [r for r in recs if r.get("arm") == arms[0]
            and r.get("val_macro_f1") is not None
            and r.get("phase") not in {"hp"}]
    if not mine:
        raise SystemExit(f"no validation records for champion arm {arms[0]!r}")
    best = max(mine, key=lambda r: (float(r["val_macro_f1"]), -int(r["seed"] or 0)))
    if ch.get("resolved_seed") is None:
        raise SystemExit(
            "champion.resolved_seed is absent from the config. The seed is not "
            "inferred from the seed_rule -- it is DECLARED and then CHECKED "
            "against the rule, so that a config and a rule which disagree are "
            "caught rather than silently reconciled.")
    if int(ch.get("resolved_seed")) != int(best["seed"]):
        raise SystemExit(
            f"champion.resolved_seed is {ch.get('resolved_seed')} but "
            f"{rule!r} produces {best['seed']} "
            f"(val macro-F1 {best['val_macro_f1']}).")
    ckpt = ROOT / str(ch["checkpoint"])
    if not (ckpt / "checkpoint.json").exists():
        raise SystemExit(
            f"champion.checkpoint {ckpt} has no checkpoint.json. The explanation audit explains a "
            f"TRAINED model or it explains nothing.")
    return {"arm": arms[0], "seed": int(best["seed"]),
            "val_macro_f1": float(best["val_macro_f1"]),
            "arm_rule": ch["arm_rule"], "seed_rule": rule,
            "checkpoint": str(ckpt),
            "n_seed_candidates": len(mine),
            "seed_spread": {int(r["seed"]): float(r["val_macro_f1"])
                            for r in sorted(mine, key=lambda r: int(r["seed"]))}}


def refuse_write_into_closed_round(path: Path | str,
                                  what: str = "this file") -> Path:
    """        python -m absa_xai.qc --json <path>
        python scripts/classifier_report.py --out <path>
    """
    resolved = Path(path).resolve()
    main = (ROOT / "runs").resolve()
    if main not in resolved.parents:
        return resolved
    node = resolved
    while node != main:
        if (node / "DONE").exists():
            raise SystemExit(
                f"REFUSING to write {what} to {resolved}\n"
                f"  {node} contains a DONE marker: that run is complete.\n"
                f"  Move or delete that directory to run it again.")
        node = node.parent
    return resolved


def checkpoint_dir_for(arm: dict[str, Any], phase: dict[str, Any],
                       out_dir: Path) -> Path | None:
    """
    Where this arm's SELECTED weights go, or None if the policy does not retain it.

        checkpoint:
          root: checkpoints          # relative to the phase out_dir
          models: []                 # empty = every model
          losses: [ce]               # empty = every loss
          seeds:  [42]               # empty = every seed

    An empty/absent list means "no restriction on this axis"; `root` absent means
    no checkpoints at all.
    """
    spec = phase.get("checkpoint") or {}
    root = spec.get("root")
    if not root:
        return None
    for axis, key in (("models", "model"), ("losses", "loss"), ("seeds", "seed")):
        allowed = spec.get(axis) or []
        if allowed and arm.get(key) not in allowed and str(arm.get(key)) not in [str(x) for x in allowed]:
            return None
    return (out_dir / str(root) / arm_tag(arm, phase))


FILESYSTEM_FLAGS = ("--out-dir", "--save-checkpoint", "--tag-suffix")


def normalise_cli(argv: list[str]) -> list[str]:
    """
    An arm's argv with the filesystem flags removed.

    The out_dir legitimately differs between the two legs of a replay phase, and
    between a phase and a re-pointed copy of it; every OTHER flag is part of the
    arm's identity and a change to any of them makes the recorded run a different
    experiment.
    """
    out: list[str] = []
    skip = False
    for a in argv:
        if skip:
            skip = False
            continue
        if a in FILESYSTEM_FLAGS:
            skip = True
            continue
        if any(a.startswith(f + "=") for f in FILESYSTEM_FLAGS):
            continue
        out.append(a)
    return out


_RESULTS_MAIN = (ROOT / "runs").resolve()
_RESULTS_PILOT = (ROOT / "runs_smoke").resolve()


def phase_out_dir(name: str, phase: dict[str, Any]) -> Path:
    """
    Resolve a phase's `out_dir` -- and refuse anything that is not a results tree.

    Two assertions, both cheap: the key is present and non-empty, and the
    resolved path lies inside `runs_smoke/` or `runs/`. A phase that
    writes anywhere else is a config error, not a directory to sweep.
    """
    raw = str(phase.get("out_dir", "") or "").strip()
    if not raw:
        raise SystemExit(
            f"REFUSING: phase {name!r} declares no `out_dir`. An empty out_dir "
            f"resolves to the PROJECT ROOT, which --rebase would then try to "
            f"rename (independent code review pass 5). Every phase must name a directory "
            f"under runs_smoke/ or runs/.")
    d = (ROOT / raw).resolve()
    if not any(d == base or base in d.parents
               for base in (_RESULTS_PILOT, _RESULTS_MAIN)):
        raise SystemExit(
            f"REFUSING: phase {name!r} has out_dir {raw!r}, which resolves to\n"
            f"  {d}\n"
            f"That is not inside runs_smoke/ or runs/. A round phase "
            f"writes into a results tree and nowhere else.")
    return d


def stale_scan(cfg: dict[str, Any], rebase: bool = False) -> dict[str, Any]:
    """
    Which of this config's phase directories hold runs from a DIFFERENT code hash?

    A five-second refusal that NAMES the directories, up front, is worth more
    than a correct failure twenty minutes in.
    """
    from absa_xai import provenance

    now = provenance.code_hash()
    report: dict[str, Any] = {"code_hash_now": now, "phases": [], "rebased": [],
                              "n_stale": 0, "n_stale_main": 0}
    for name, phase in sorted((cfg.get("phases") or {}).items()):
        d = phase_out_dir(name, phase)
        run_dirs = sorted(p for p in d.rglob("runs") if p.is_dir())
        row: dict[str, Any] = {"phase": name, "out_dir": str(phase.get("out_dir")),
                               "exists": bool(run_dirs), "hashes": {}, "stale": False,
                               "under_runs": _RESULTS_MAIN in d.parents
                                                     or d == _RESULTS_MAIN}
        for runs in run_dirs:
            for p in sorted(runs.glob("*.json")):
                try:
                    rec = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    row["hashes"].setdefault("UNREADABLE", []).append(p.stem)
                    continue
                h = str((rec.get("provenance") or {}).get("code_hash"))
                row["hashes"].setdefault(h, []).append(p.stem)
        row["stale"] = bool(row["hashes"]) and set(row["hashes"]) != {now}
        if row["stale"]:
            report["n_stale"] += 1
            if row["under_runs"]:
                report["n_stale_main"] += 1
            elif rebase:
                ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                old = sorted(h for h in row["hashes"] if h != now)[0][:8]
                dest = d.with_name(f"{d.name}__stale_{old}_{ts}")
                d.rename(dest)
                row["rebased_to"] = str(dest.relative_to(ROOT))
                report["rebased"].append(row["rebased_to"])
        report["phases"].append(row)
    return report


def scan_existing(runs_dir: Path) -> dict[str, dict[str, Any]]:
    """
    tag -> {code_hash, cli, config, config_hash, complete} for every run record in
    the directory.
    """
    from absa_xai import provenance

    preds_dir = runs_dir.parent / "preds"
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(runs_dir.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SystemExit(f"REFUSING: {p} is unreadable ({exc}).")
        h = (rec.get("provenance") or {}).get("code_hash")
        if not h:
            raise SystemExit(f"REFUSING: {p} carries no code_hash -- it is not a "
                             f"result (G4) and must not sit in a round directory.")
        cfg = rec.get("config") or {}
        recorded_ch = (rec.get("provenance") or {}).get("config_hash")
        if cfg and recorded_ch and provenance.config_hash(cfg) != recorded_ch:
            raise SystemExit(
                f"REFUSING: {p}'s `config` block does not hash to its recorded "
                f"provenance.config_hash ({provenance.config_hash(cfg)} != "
                f"{recorded_ch}). The record has been altered after it was written; "
                f"nothing in this directory can be trusted.")
        out[p.stem] = {
            "code_hash": h,
            "cli": rec.get("cli_args"),
            "config": cfg,
            "config_hash": recorded_ch,
            "complete": (preds_dir / f"{p.stem}.csv").exists(),
        }
    return out


def check_homogeneous(runs_dir: Path, code_hash: str) -> dict[str, dict[str, Any]]:
    existing = scan_existing(runs_dir)
    stale = {t: r["code_hash"] for t, r in existing.items() if r["code_hash"] != code_hash}
    if stale:
        listing = "\n".join(f"    {t}  code_hash {h[:8]}" for t, h in sorted(stale.items()))
        raise SystemExit(
            f"REFUSING TO START (G4b): {runs_dir} already holds {len(stale)} run(s) "
            f"made by DIFFERENT code than the current {code_hash[:8]}:\n{listing}\n"
            f"  Pooling them would repeat the stage_a defect. Either delete them or "
            f"point this phase at a fresh out_dir.")
    return existing


def may_skip(tag: str, arm: dict[str, Any], out_dir: Path,
             existing: dict[str, dict[str, Any]],
             phase: dict[str, Any] | None = None) -> tuple[bool, str]:
    """
    Decide whether an already-present arm may be skipped, and say why.
    """
    rec = existing.get(tag)
    if rec is None:
        return False, "not present"
    if not rec["complete"]:
        return False, ("INCOMPLETE -- run record present but preds/{tag}.csv is "
                       "missing (killed mid-write); re-running").format(tag=tag)
    want = normalise_cli(arm_argv(arm, out_dir, phase=phase)[3:])
    got = rec["cli"]
    if got is None:
        raise SystemExit(
            f"REFUSING TO SKIP {tag}: its run record carries no `cli_args`, so the "
            f"hyperparameters it was run with cannot be compared with the ones this "
            f"phase declares. Records written before 2026-08-02 lack this field. "
            f"Delete the run (and its preds/*.csv) and let it re-run, or point this "
            f"phase at a fresh out_dir.")
    if normalise_cli(list(got)) != want:
        raise SystemExit(
            f"REFUSING TO CONTINUE: {tag} already exists but was run with a "
            f"DIFFERENT configuration.\n"
            f"    on disk : {' '.join(normalise_cli(list(got)))}\n"
            f"    declared: {' '.join(want)}\n"
            f"  The tag carries model/loss/encoding, the data-variant markers, "
            f"this phase's tag_keys and the seed -- and NOT epochs, patience, "
            f"weight_decay, max_length, train_frac or determinism. Editing a "
            f"config YAML does not change code_hash either, so skipping this arm "
            f"would pool two "
            f"hyperparameter settings into one reported round (through the "
            f"config door). Either restore the config that produced the runs on "
            f"disk, or delete\n"
            f"    {out_dir / 'runs'}\n"
            f"    {out_dir / 'preds'}\n"
            f"  and re-run the phase from scratch.")
    return True, "same code hash and same arm config"


G5_SHAPE_KEYS = ("model", "loss", "encoding", "aspect_input", "data_variant",
                 "train_csv")

G5_SPEC_KEYS = ("model", "loss", "encoding", "max_length", "batch_size", "gamma",
                "aspect_input", "data_variant", "train_csv")


def g5_arm_key(arm: dict[str, Any]) -> tuple:
    """The identity of an arm's SHAPE. Two arms with the same key get one check."""
    return tuple(str(arm.get(k, "aspect" if k == "aspect_input"
                             else "asc" if k == "data_variant" else ""))
                 for k in G5_SHAPE_KEYS)


def g5_spec(arm: dict[str, Any]) -> dict[str, Any]:
    """
    The spec file handed to the G5 child, as DATA.
    """
    return {k: arm[k] for k in G5_SPEC_KEYS if k in arm}


def g5_spec_name(arm: dict[str, Any]) -> str:
    """The artefact name for one G5 check. Carries the shape, so two arms that
    differ only in split family cannot overwrite each other's spec file."""
    name = f"{Path(str(arm['model'])).name}_{arm['loss']}_{arm['encoding']}"
    if str(arm.get("aspect_input", "aspect")) == "none":
        name += "_doclevel"
    variant = str(arm.get("data_variant", "asc"))
    if variant != "asc":
        name += f"_{variant}"
    tcsv = str(arm.get("train_csv") or "")
    if tcsv:
        import hashlib
        name += "_tc" + hashlib.sha256(tcsv.encode()).hexdigest()[:8]
    return name


def g5_preflight(arms: list[dict[str, Any]], work: Path) -> list[dict[str, Any]]:
    """    Each check runs in its OWN subprocess so the driver never holds a CUDA
    context while the real arms run.
    """
    work.mkdir(parents=True, exist_ok=True)
    seen: dict[tuple, dict[str, Any]] = {}
    for a in arms:
        seen.setdefault(g5_arm_key(a), a)
    out: list[dict[str, Any]] = []
    for arm in seen.values():
        spec = g5_spec(arm)
        name = g5_spec_name(arm)
        spec_path = work / f"g5_{name}.json"
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        print(f"  G5 {name} ...", end="", flush=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "absa_xai.round", "--g5", str(spec_path)],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        ok = r.returncode == 0
        print(f" {'OK' if ok else 'FAILED'} ({time.time() - t0:.0f}s)")
        if not ok:
            print(r.stdout[-2000:])
            print(r.stderr[-2000:], file=sys.stderr)
            raise SystemExit(f"G5 FAILED for {name}: the arm cannot complete one "
                             f"optimiser step. Fix before spending GPU time.")
        out.append({"arm": name, "seconds": round(time.time() - t0, 1),
                    "stdout": r.stdout.strip()[-400:]})
    return out


def _g5_child(spec_path: str) -> int:
    """The G5 check itself. Imports torch; only ever runs in a child process."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from absa_xai.dataset import AspectSentimentDataset, load_split
    from absa_xai.losses import build_loss

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8-sig"))
    model_name = spec["model"]
    enc = spec.get("encoding", "text_pair")
    bs = int(spec.get("batch_size", 16))
    from absa_xai.encoding import DEFAULT_MAX_LENGTH
    max_len = int(spec.get("max_length", DEFAULT_MAX_LENGTH))

    from absa_xai.train import DATA_VARIANTS

    variant = str(spec.get("data_variant", "asc"))
    if variant not in DATA_VARIANTS:
        raise RuntimeError(
            f"G5: unknown data_variant {variant!r}; train.DATA_VARIANTS knows "
            f"{sorted(DATA_VARIANTS)}. Refusing to fall back to the ASC split -- "
            f"that would preflight a different arm's shape.")
    split_path = ROOT / "data" / "processed" / f"{DATA_VARIANTS[variant]}train.csv"
    tcsv = str(spec.get("train_csv") or "")
    if tcsv:
        rel = tcsv.replace("\\", "/")
        cand = ROOT / rel
        if Path(rel).is_absolute() or rel.startswith("..") or ":" in rel:
            raise RuntimeError(
                f"G5: --train-csv {tcsv!r} must be RELATIVE to the repository "
                f"root.")
        if not cand.is_file():
            raise RuntimeError(
                f"G5: the arm declares train_csv {rel}, which does not exist. "
                f"Build the subsets before the round starts -- an arm whose "
                f"training file appears later is an arm G5 never checked.")
        split_path = cand

    tok = AutoTokenizer.from_pretrained(model_name)
    inst = load_split(split_path)[: max(bs * 4, 64)]
    ds = AspectSentimentDataset(inst, tok, max_len, enc,
                                spec.get("aspect_input", "aspect"))
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3, dtype=torch.float32)
    if next(model.parameters()).dtype != torch.float32:
        raise RuntimeError(f"{model_name} did not load as float32")
    if enc == "marker":
        model.resize_token_embeddings(len(tok))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    loss_fn = build_loss(spec.get("loss", "ce"),
                         class_weights=ds.class_weights().to(device),
                         gamma=float(spec.get("gamma", 2.0)))
    loss_fn.to(device)
    batch = next(iter(DataLoader(ds, batch_size=bs)))
    labels = batch.pop("labels").to(device)
    batch = {k: v.to(device) for k, v in batch.items()}
    logits = model(**batch).logits
    loss = loss_fn(logits, labels)
    if not torch.isfinite(loss):
        raise RuntimeError("loss is not finite on the first batch")
    loss.backward()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    opt.step()
    print(f"G5 ok: {model_name} / {spec.get('loss', 'ce')} / {enc}"
          f"{' / DOCUMENT-LEVEL' if spec.get('aspect_input') == 'none' else ''}"
          f" / variant {variant} ({split_path.name}, {len(inst)} rows) "
          f"| batch {tuple(logits.shape)} | loss {float(loss):.4f} "
          f"| marker_fallbacks {ds.marker_fallbacks} | device {device}")
    return 0


def run_arm(arm: dict[str, Any], out_dir: Path, code_hash: str,
            checkpoint_dir: Path | None = None,
            phase: dict[str, Any] | None = None) -> dict[str, Any]:
    tag = arm_tag(arm, phase)
    t0 = time.time()
    child_env = {**os.environ}
    r = subprocess.run(arm_argv(arm, out_dir, checkpoint_dir, phase), env=child_env)
    if r.returncode != 0:
        raise SystemExit(f"ARM FAILED: {tag} (exit {r.returncode}). The round stops "
                         f"here; completed arms are on disk and will be resumed.")
    rec_path = out_dir / "runs" / f"{tag}.json"
    if not rec_path.exists():
        raise SystemExit(f"ARM {tag} exited 0 but wrote no run record at {rec_path}.")
    if not (out_dir / "preds" / f"{tag}.csv").exists():
        raise SystemExit(f"ARM {tag} exited 0 and wrote a run record but no "
                         f"per-instance predictions at preds/{tag}.csv.")
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    got = (rec.get("provenance") or {}).get("code_hash")
    if got != code_hash:
        raise SystemExit(
            f"REFUSING TO CONTINUE: {tag} reports code_hash {str(got)[:8]} but the "
            f"round started on {code_hash[:8]}. absa_xai/ changed while the round was "
            f"running -- every arm after this point would be incomparable with the "
            f"ones before it. This is the stage_a defect; stopping.")

    si = rec.get("seed_info") or {}
    achieved = si.get("deterministic_algorithms")
    if isinstance(achieved, str) and achieved.startswith("unavailable"):
        raise SystemExit(
            f"REFUSING TO CONTINUE: {tag} records "
            f"deterministic_algorithms={achieved!r} -- the determinism machinery "
            f"did not engage, so nothing this arm produced is reproducible.")
    want = arm.get("determinism")
    if want is not None:
        expect = DETERMINISM_ACHIEVED.get(str(want))
        if expect is None:
            raise SystemExit(f"unknown determinism level {want!r} in the arm config")
        if achieved != expect:
            raise SystemExit(
                f"REFUSING TO CONTINUE: {tag} was configured `determinism: {want}` "
                f"but its record says deterministic_algorithms={achieved!r} "
                f"(expected {expect!r}). The run did not achieve what it claims.")
        if want == "strict" and si.get("cublas_workspace_config_ok") is not True:
            raise SystemExit(
                f"REFUSING TO CONTINUE: {tag} ran `determinism: strict` with "
                f"CUBLAS_WORKSPACE_CONFIG={si.get('cublas_workspace_config')!r}, "
                f"which is not one of the deterministic values. Set it in the "
                f"calling .ps1 BEFORE python starts.")

    return {"tag": tag, "seconds": round(time.time() - t0, 1),
            "checkpoint": str(checkpoint_dir) if checkpoint_dir else None,
            **arm_record_only(arm),
            "is_asc": rec.get("is_asc", True),
            "macro_f1": rec["val"]["macro_f1"], "ece": rec["val"]["ece"],
            "g6": rec["g6"]["g6_binding_fraction"],
            "g6_form_identical": rec["g6"].get("g6_binding_fraction_form_identical"),
            "g6_form_changed_pairs": rec["g6"].get("g6_form_changed_pairs"),
            "foil_digest": rec["g6"].get("foil_digest")}


def _get(rec: dict[str, Any], path: tuple[str, ...]) -> Any:
    cur: Any = rec
    for k in path:
        cur = (cur or {}).get(k)
    return cur


def assert_replay_fields_present(rec: dict[str, Any], label: str) -> None:
    missing = [".".join(p) for p in REPLAY_FIELDS if _get(rec, p) is None]
    if missing:
        raise SystemExit(
            f"REFUSING to adjudicate the replay: leg {label} has no value for "
            f"{missing} -- these fields are declared in REPLAY_FIELDS, so a "
            f"comparison that skips them is not testing what it claims to test. "
            f"Either the field was renamed in train.py or the record predates it.")


def compare_runs(rec_a: dict[str, Any], rec_b: dict[str, Any],
                 preds_a: Path, preds_b: Path) -> tuple[bool, list[str], dict[str, Any]]:
    """
    Bit-exactness, not 'close enough'. Two equalities are checked:
    """
    assert_replay_fields_present(rec_a, "a")
    problems: list[str] = []
    detail: dict[str, Any] = {}
    for path in REPLAY_FIELDS:
        va, vb = _get(rec_a, path), _get(rec_b, path)
        name = ".".join(path)
        if va != vb:
            delta = None
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                delta = abs(float(va) - float(vb))
            problems.append(f"{name}: {va!r} != {vb!r}"
                            + (f" (|delta| = {delta:.3e})" if delta is not None else ""))
            detail[name] = {"a": va, "b": vb, "abs_delta": delta}
    ha = hashlib.sha256(preds_a.read_bytes()).hexdigest() if preds_a.exists() else None
    hb = hashlib.sha256(preds_b.read_bytes()).hexdigest() if preds_b.exists() else None
    detail["preds_sha256"] = {"a": ha, "b": hb}
    if ha is None or hb is None:
        problems.append("a per-instance prediction file is missing")
    elif ha != hb:
        problems.append(f"per-instance predictions differ (sha256 {ha[:12]} != {hb[:12]})")
    return (not problems), problems, detail


def phase_replay(phase: dict[str, Any], out_dir: Path, code_hash: str,
                 authoritative: bool) -> dict[str, Any]:
    from absa_xai import qc

    arms = expand_arms(phase)
    if len(arms) != 1:
        raise SystemExit(f"a replay phase must declare exactly ONE arm, got {len(arms)}")
    arm = arms[0]
    assert_unique_tags(arms, phase)
    tag = arm_tag(arm, phase)
    legs: dict[str, dict[str, Any]] = {}
    g5: list[dict[str, Any]] = []
    for leg in ("a", "b"):
        d = out_dir / leg
        existing = check_homogeneous(d / "runs", code_hash) if (d / "runs").exists() else {}
        skip, why = may_skip(tag, arm, d, existing, phase)
        if skip:
            print(f"  [skip: {why}] replay leg {leg}: {tag}")
        else:
            if not g5:
                g5 = g5_preflight([arm], out_dir / "_g5")
            print(f"  -> replay leg {leg}: {tag} ({why})")
            run_arm(arm, d, code_hash, None, phase)
        legs[leg] = json.loads((d / "runs" / f"{tag}.json").read_text(encoding="utf-8"))

    ok, problems, detail = compare_runs(
        legs["a"], legs["b"],
        out_dir / "a" / "preds" / f"{tag}.csv",
        out_dir / "b" / "preds" / f"{tag}.csv")

    seed_info_a = legs["a"].get("seed_info") or {}
    record = {
        "arm": tag, "code_hash": code_hash,
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PASS" if ok else "FAIL",
        "message": ("identical metrics and identical per-instance predictions"
                    if ok else "; ".join(problems)),
        "determinism_requested": arm.get("determinism"),
        "determinism_achieved": seed_info_a.get("deterministic_algorithms"),
        "cublas_workspace_config": seed_info_a.get("cublas_workspace_config"),
        "cublas_workspace_config_ok": seed_info_a.get("cublas_workspace_config_ok"),
        "seed_info": seed_info_a,
        "g5": g5,
        "detail": detail,
        "authoritative": authoritative,
    }
    (out_dir / "REPLAY.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if authoritative:
        qc.G3_REPLAY_DIR.mkdir(parents=True, exist_ok=True)
        qc.G3_REPLAY_RECORD.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(("  G3b PASS -- " if ok else "  G3b FAIL -- ") + record["message"])
    return record


def phase_grid(phase: dict[str, Any], out_dir: Path, code_hash: str) -> dict[str, Any]:
    arms = apply_hyperparams(expand_arms(phase), phase)
    assert_unique_tags(arms, phase)
    existing = check_homogeneous(out_dir / "runs", code_hash) \
        if (out_dir / "runs").exists() else {}
    print(f"  {len(arms)} arm(s); {len(existing)} run record(s) already present "
          f"on this code hash")

    plan: list[tuple[dict[str, Any], bool, str]] = []
    for arm in arms:
        skip, why = may_skip(arm_tag(arm, phase), arm, out_dir, existing, phase)
        plan.append((arm, skip, why))
    todo = [a for a, skip, _ in plan if not skip]

    g5 = g5_preflight(todo, out_dir / "_g5") if todo else []
    if not todo:
        print("  nothing to run; G5 preflight skipped (no arm will be constructed)")
    rows: list[dict[str, Any]] = []
    for i, (arm, skip, why) in enumerate(plan, 1):
        tag = arm_tag(arm, phase)
        if skip:
            print(f"  [{i}/{len(arms)}] [skip: {why}] {tag}")
            continue
        ckpt = checkpoint_dir_for(arm, phase, out_dir)
        print(f"  [{i}/{len(arms)}] -> {tag} ({why})"
              + (f"  [checkpoint -> {ckpt.name}]" if ckpt else ""))
        rows.append(run_arm(arm, out_dir, code_hash, ckpt, phase))
    return {"arms": [arm_tag(a, phase) for a in arms], "g5": g5, "ran": rows,
            "checkpoint_policy": phase.get("checkpoint") or {},
            "arm_record_only": {arm_tag(a, phase): arm_record_only(a)
                                for a in arms if arm_record_only(a)},
            "skipped": [arm_tag(a, phase) for a, skip, _ in plan if skip]}


def main() -> int:
    ap = argparse.ArgumentParser(description="training driver: runs every arm of one phase of a config")
    ap.add_argument("--config")
    ap.add_argument("--phase")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the expanded arm list and exit; touches no GPU")
    ap.add_argument("--g5", help="internal: run the G5 construction check for one arm spec")
    ap.add_argument("--stale-scan", action="store_true",
                    help="name every phase directory of this config that "
                         "holds run records from a DIFFERENT code_hash, and exit "
                         "non-zero if any does. Costs seconds; the alternative is "
                         "discovering it inside a phase after the gates, the "
                         "context step and (for the replay) the GPU have all run.")
    ap.add_argument("--rebase", action="store_true",
                    help="with --stale-scan: RENAME stale phase directories under "
                         "runs_smoke/ to <name>__stale_<hash>_<utc> so a fresh "
                         "run can proceed. Nothing is deleted, and a stale "
                         "directory under runs/ is NEVER touched -- that "
                         "tree is append-only and is a deliberate decision.")
    ap.add_argument("--context", metavar="DIR",
                    help="write env.json + a copy of the config into DIR and exit "
                         "(experimental rule 4c: the round records its own config "
                         "hash, code hash and environment)")
    args = ap.parse_args()

    if args.g5:
        return _g5_child(args.g5)
    if not args.config:
        ap.error("--config is required")

    from absa_xai import provenance

    cfg = load_config(args.config)

    if args.stale_scan:
        rep = stale_scan(cfg, rebase=args.rebase)
        print(f"STALE-TREE SCAN  (code_hash now {rep['code_hash_now']})")
        for row in rep["phases"]:
            if not row["exists"]:
                print(f"  {row['phase']:<20} (no runs/ yet)")
                continue
            marks = ", ".join(f"{h[:8]}x{len(v)}" for h, v in sorted(row["hashes"].items()))
            state = "STALE" if row["stale"] else "ok"
            print(f"  {row['phase']:<20} {state:<6} {row['out_dir']}  [{marks}]"
                  + (f"  -> renamed to {row['rebased_to']}" if row.get("rebased_to") else ""))
        if rep["n_stale_main"]:
            print(f"\n{rep['n_stale_main']} STALE phase directory/ies live under "
                  f"runs/. They are NOT touched: that tree is append-only "
                  f"and a stale main phase means a closed round's code has moved. "
                  f"What to do about it is a deliberate decision, not a switch.",
                  file=sys.stderr)
        remaining = rep["n_stale"] - len(rep["rebased"])
        if remaining:
            print(f"\nREFUSING: {remaining} phase directory/ies hold runs from a "
                  f"different code_hash. G4b would fail INSIDE the phase, after "
                  f"the gates and (for a replay) the GPU had already run. Re-run "
                  f"with --rebase to move the runs_smoke/ ones aside, or "
                  f"decide what to do about the runs/ ones.",
                  file=sys.stderr)
            return 3
        print("\nno stale phase directories; every existing run matches the "
              "current code_hash")
        return 0

    if args.context:
        d = ROOT / args.context
        refuse_results_main(d, cfg)
        d.mkdir(parents=True, exist_ok=True)
        env_path = d / "env.json"
        if env_path.exists():
            old = json.loads(env_path.read_text(encoding="utf-8"))
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            side = d / f"env_{ts}.json"
            payload = provenance.env_snapshot()
            payload["config_hash"] = provenance.config_hash(cfg)
            payload["code_hash"] = provenance.code_hash()
            payload["supersedes_note"] = (
                "env.json already existed and was NOT overwritten. The round's "
                "first env.json is the record of what was fixed before the data; "
                "this file records the environment of a later invocation.")
            side.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"  env.json already exists and was NOT overwritten "
                  f". Wrote {side.name} instead.")
            if old.get("code_hash") != provenance.code_hash():
                print(f"  NOTE: code_hash has moved since env.json was written "
                      f"({old.get('code_hash')} -> {provenance.code_hash()}).")
        else:
            provenance.write_env(d, config=cfg)
        cfg_copy = d / Path(args.config).name
        cfg_text = Path(args.config).read_text(encoding="utf-8")
        if not cfg_copy.exists():
            cfg_copy.write_text(cfg_text, encoding="utf-8")
        elif cfg_copy.read_text(encoding="utf-8") != cfg_text:
            print(f"  *** {cfg_copy.name} in the round directory DIFFERS from "
                  f"{args.config} and was NOT overwritten. The archived copy is "
                  f"what the round ran. Investigate before running anything "
                  f"else.", file=sys.stderr)
        print(f"context written to {d.relative_to(ROOT)}: env.json + "
              f"{Path(args.config).name}")
        print(f"  config_hash {provenance.config_hash(cfg)}  "
              f"code_hash {provenance.code_hash()}")
        return 0

    if not args.phase:
        ap.error("--phase is required (or use --context)")
    phases = cfg["phases"]
    if args.phase not in phases:
        ap.error(f"unknown phase {args.phase!r}; config declares {sorted(phases)}")
    phase = phases[args.phase]

    out_dir = phase_out_dir(args.phase, phase)
    if not args.dry_run:
        refuse_results_main(out_dir, cfg)
    arms = expand_arms(phase)

    if args.dry_run:
        print("DRY RUN: nothing is written and the runs/ lock was not "
              "consulted (it guards writes, and this writes nothing).")
        try:
            arms = apply_hyperparams(arms, phase)
        except HyperparamsFileMissing as exc:
            print(f"  (hyper-parameters not injected -- the winners file does "
                  f"not exist yet, which is EXPECTED before the hp phase has "
                  f"run: {exc})")
        except SystemExit as exc:
            print(f"\nDRY-RUN ERROR: this phase CANNOT run as configured.\n"
                  f"  {exc}\n"
                  f"  The winners file exists and this phase's model is not in "
                  f"it. A real run would abort here, after every earlier phase "
                  f"had been paid for.", file=sys.stderr)
            raise
        print(f"round {cfg.get('round')} / phase {args.phase} -> {out_dir}")
        assert_unique_tags(arms, phase)
        for a in arms:
            print(f"  {arm_tag(a, phase):<52} {json.dumps(a, sort_keys=True)}")
        print(f"config_hash {provenance.config_hash(cfg)}  "
              f"code_hash {provenance.code_hash()}")
        return 0

    code_hash = provenance.code_hash()
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance.write_env(out_dir, config=cfg)

    print("=" * 78)
    print(f"ROUND {cfg.get('round')}  PHASE {args.phase}")
    print(f"  out_dir     {out_dir.relative_to(ROOT)}")
    print(f"  code_hash   {code_hash}")
    print(f"  config_hash {provenance.config_hash(cfg)}")
    print(f"  kind        {phase.get('kind', 'grid')}")
    print("=" * 78)

    t0 = time.time()
    if phase.get("kind") == "replay":
        result = phase_replay(phase, out_dir, code_hash,
                              bool(phase.get("authoritative", False)))
    else:
        result = phase_grid(phase, out_dir, code_hash)

    (out_dir / "ROUND.json").write_text(json.dumps({
        "round": cfg.get("round"), "phase": args.phase,
        "config_path": str(Path(args.config)),
        "config_hash": provenance.config_hash(cfg),
        "code_hash": code_hash,
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wall_seconds": round(time.time() - t0, 1),
        "phase_config": phase, "result": result,
    }, indent=2), encoding="utf-8")
    print(f"\nphase {args.phase} done in {(time.time() - t0) / 60:.1f} min "
          f"-> {out_dir.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
