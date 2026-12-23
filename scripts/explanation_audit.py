from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa_xai import explain as EX
from absa_xai import faithfulness as FA
from absa_xai import provenance
from absa_xai import qc as QC
from absa_xai import round as R
from absa_xai.dataset import load_split
from absa_xai import seal as SEAL
from absa_xai.seal import SealGuard

SPLITS = {"train": "train.csv", "val": "val.csv", "test": "test.csv"}

CORPUS_DEFAULTS: dict[str, str] = {
    "name": "edurabsa",
    "split_prefix": "",
    "seal_family": "edurabsa",
    "eval_stage": "eval_r3",
    "champion_preds_dir": "runs/classifier_benchmark/headline/preds",
}


def corpus(cfg: dict) -> dict[str, str]:
    """The corpus block, merged over the defaults, with unknown keys REFUSED.
    """
    given = dict(cfg.get("corpus") or {})
    unknown = sorted(set(given) - set(CORPUS_DEFAULTS))
    if unknown:
        raise SystemExit(
            f"REFUSING: the config's `corpus:` block names {unknown}, which this "
            f"driver does not know. Known keys: {sorted(CORPUS_DEFAULTS)}. An "
            f"ignored key here would point a test evaluation at the wrong "
            f"corpus's audit trail.")
    out = dict(CORPUS_DEFAULTS)
    out.update({k: str(v) for k, v in given.items()})
    return out


def split_path(cfg: dict, which: str) -> Path:
    """`data/processed/<prefix><which>.csv` for this config's corpus."""
    if which not in SPLITS:
        raise KeyError(f"unknown split {which!r}; known: {sorted(SPLITS)}")
    return (ROOT / "data" / "processed"
            / f"{corpus(cfg)['split_prefix']}{SPLITS[which]}")


def append_csv(path: Path, rows: list[dict], stamp: dict) -> None:
    """Append rows, writing the header (and the provenance comment) once.

    G4: `config_hash`, `code_hash`, `seed`, `timestamp` and the library versions
    are stamped onto EVERY row, not onto a sidecar. A row that gets copied into
    another file without its provenance is a row that has lost it.

    `declared` (via `qc.G11_DECLARED_COLUMNS`, keyed on the file NAME) is the
    schema the header is written from. See "THE SECOND DEFECT" below.

    The header is now the UNION of every key in the batch, in first-seen order,
    and a row missing a key writes an empty cell rather than shifting the row.
    """
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    prov = {f"prov_{k}": v for k, v in stamp.items()
            if not isinstance(v, (dict, list))}
    rows = [{**r, **prov} for r in rows]
    declared = list(QC.G11_DECLARED_COLUMNS.get(path.name, ()))
    fields: list[str] = [c for c in declared]
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    new = not path.exists()
    if not new:
        with open(path, newline="", encoding="utf-8") as fh:
            existing = next(csv.reader(fh), [])
        if existing:
            unknown = [k for k in fields if k not in existing]
            if unknown:
                raise SystemExit(
                    f"REFUSING to append to {path}: the new rows carry column(s) "
                    f"{unknown} that the file's header does not have. A CSV "
                    f"cannot grow a column halfway down, and dropping them "
                    f"silently is exactly the defect repaired. Start a new "
                    f"file or re-run the stage from clean.")
            fields = existing
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="raise",
                           restval="")
        if new:
            w.writeheader()
        w.writerows(rows)


def write_csv_fresh(path: Path, rows: list[dict], stamp: dict) -> None:
    """`append_csv`, except that an existing file is REPLACED, not appended to.

    The preflight is not resumable -- it recomputes every row on every
    invocation -- so a fresh write loses nothing. The superseded file's sha256 is
    printed before it is replaced, so the log records which measurement the
    previous token pinned.
    """
    if path.exists():
        old = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"    replacing {path.name} (superseded sha256 {old[:16]}...): "
              f"a file that is RECOMPUTED IN FULL on every invocation is "
              f"written FRESH, so that one file holds exactly one measurement "
              f"and a digest of it can be decomposed")
        path.unlink()
    append_csv(path, rows, stamp)


def _free_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def jsonl_ids(path: Path, key: str = "instance_id") -> set[str]:
    if not path.exists():
        return set()
    out: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get(key):
                out.add(str(rec[key]))
    return out


def done_ids(path: Path, key: str = "instance_id") -> set[str]:
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as fh:
        return {r[key] for r in csv.DictReader(fh) if r.get(key)}


RESUME_KEY_FAMILY = "faithfulness"
MAIN_ROW_FILES = (("agreement", "agreement.csv"),
                  ("plausibility", "plausibility.csv"),
                  ("binding", "binding.csv"),
                  ("faithfulness", "faithfulness.csv"))
A11_ROW_FILES = (("agreement", "seed_sensitivity_agreement.csv"),
                 ("plausibility", "seed_sensitivity_plausibility.csv"),
                 ("binding", "seed_sensitivity_binding.csv"),
                 ("faithfulness", "seed_sensitivity.csv"))
A12_ROW_FILES = (("agreement", "preadapted_agreement.csv"),
                 ("plausibility", "preadapted_plausibility.csv"),
                 ("binding", "preadapted_binding.csv"),
                 ("faithfulness", "preadapted.csv"))
for _fam in (MAIN_ROW_FILES, A11_ROW_FILES, A12_ROW_FILES):
    assert _fam[-1][0] == RESUME_KEY_FAMILY, (
        "the resume key must be the LAST file written")


def append_attributions(apath: Path, attr_done: set, instance_id: str,
                        attrs: dict, stratum: str) -> int:
    """Write one instance's attribution records, ONCE. Returns rows written.
    """
    if instance_id in attr_done:
        return 0
    n = 0
    with open(apath, "a", encoding="utf-8") as fh:
        for _nm, a, d in flat_attrs(attrs):
            fh.write(json.dumps(attribution_record(a, stratum, draw=d)) + "\n")
            n += 1
    attr_done.add(instance_id)
    return n


def append_instance_rows(rows_dir: Path, row_files, file_done: dict,
                         scored: dict, extra: dict, stamp: dict, mark) -> int:
    """Write ONE instance's four row files and return the faithfulness row count.

    TWO INVARIANTS, both properties of this function rather than of the order in
    which somebody happened to write four lines:

    `mark` is the row identity within the arm: the instance id for the main and
    A12 arms, and `(instance_id, seed)` for A11, which writes the same instance
    once per model seed.
    """
    n = 0
    for key, fname in row_files:
        if mark in file_done[key]:
            continue
        append_csv(rows_dir / fname,
                   [{**r, **extra} for r in scored[key]], stamp)
        file_done[key].add(mark)
        if key == RESUME_KEY_FAMILY:
            n = len(scored[key])
    return n


def done_pairs(path: Path, keys: tuple[str, ...]) -> set[tuple[str, ...]]:
    """    A11 writes the same `instance_id` once per model seed, so `instance_id` alone
    is not a resume key there and using it would silently drop three of the four
    seeds.
    """
    if not path.exists():
        return set()
    out: set[tuple[str, ...]] = set()
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if all(r.get(k) for k in keys):
                out.add(tuple(str(r[k]) for k in keys))
    return out


def _cluster_size(items, idx) -> float:
    """Mean instances per REVIEW over `idx` -- the design effect's m-bar."""
    idx = list(idx)
    if not idx:
        return 0.0
    revs = {items[int(i)].review_id for i in idx}
    return len(idx) / max(len(revs), 1)


def _draw_by_review(items, pool, n_target: int, rng) -> list[int]:
    """Draw ~`n_target` instances from `pool` by sampling WHOLE REVIEWS.

    Sampling whole reviews also makes rho estimable at all: an intra-class
    correlation cannot be estimated from singleton clusters.

    Reviews are drawn in a random order and taken whole, so the realised n
    overshoots `n_target` by at most one review's worth. Overshooting is the
    right side to err on: truncating a review mid-cluster would re-introduce the
    very bias this function exists to remove.
    """
    pool = [int(i) for i in pool]
    if not pool or n_target <= 0:
        return []
    by_rev: dict[str, list[int]] = {}
    for i in pool:
        by_rev.setdefault(items[i].review_id, []).append(i)
    keys = sorted(by_rev)
    order = rng.permutation(len(keys))
    out: list[int] = []
    for j in order:
        out += by_rev[keys[int(j)]]
        if len(out) >= n_target:
            break
    return out


def _icc_oneway(values, groups) -> float | None:
    """One-way ANOVA estimate of the intra-class correlation.
    """
    import collections

    g: dict = collections.defaultdict(list)
    for v, k in zip(values, groups):
        g[k].append(float(v))
    sizes = [len(v) for v in g.values()]
    k = len(g)
    n = sum(sizes)
    if k < 2 or n <= k or max(sizes) < 2:
        return None
    grand = sum(sum(v) for v in g.values()) / n
    ssb = sum(len(v) * (sum(v) / len(v) - grand) ** 2 for v in g.values())
    ssw = sum(sum((x - sum(v) / len(v)) ** 2 for x in v) for v in g.values())
    msb = ssb / (k - 1)
    msw = ssw / (n - k)
    m0 = (n - sum(s * s for s in sizes) / n) / (k - 1)
    if m0 <= 0 or msb + (m0 - 1) * msw == 0:
        return None
    return float((msb - msw) / (msb + (m0 - 1) * msw))


def project_power(faith_smoke: list[dict], n_by_stratum: dict,
                  pop_mbar: dict, smoke_mbar: dict,
                  primary_operator: str) -> list[dict]:
    """        the 95% half-width of the paired per-instance difference
        (explainer - random) in AOPC-COMPREHENSIVENESS under the `mask`
        operator, on the named stratum, MAXIMISED over the three explainers.

    Maximised, not averaged: the clause must hold for the explainer it is hardest
    for, or it does not hold.
    """
    by: dict = {}
    for r in faith_smoke:
        if r["value"] is None:
            continue
        if r["kind"] not in ("hard", "aopc"):
            continue
        for stratum in ("all",
                        "implicit" if r.get("is_implicit") else "explicit"):
            key = (stratum, r["kind"], r["axis"], r["operator"], r["k_frac"])
            by.setdefault(key, {}).setdefault(r["explainer"], {})[
                r["instance_id"]] = (r["value"], r["review_id"])
    power: list[dict] = []
    for key, per_expl in sorted(by.items(),
                                key=lambda kv: tuple(map(str, kv[0]))):
        stratum, kind, axis, op, kfrac = key
        n_target = n_by_stratum[stratum]
        ctrl = per_expl.get(FA.REQUIRED_CONTROL, {})
        for expl, vals in sorted(per_expl.items()):
            if expl == FA.REQUIRED_CONTROL:
                continue
            ids = sorted(set(vals) & set(ctrl))
            if len(ids) < 3:
                continue
            d = np.array([vals[i][0] - ctrl[i][0] for i in ids])
            revs = [vals[i][1] for i in ids]
            mbar_pop = float(pop_mbar[stratum])
            mbar_cell = len(ids) / max(len(set(revs)), 1)
            rho_hat = _icc_oneway(list(d), revs)
            deff = max(mbar_pop, 1.0)
            sd = float(np.std(d, ddof=1))
            n_eff = max(n_target / max(deff, 1.0), 1.0)
            hw = 1.96 * sd / np.sqrt(n_eff)
            hw90 = 1.645 * sd / np.sqrt(n_eff)
            power.append({
                "stratum": stratum, "kind": kind, "axis": axis,
                "operator": op, "k_frac": kfrac,
                "explainer": expl, "n_smoke": len(ids),
                "mean_diff_vs_random": float(np.mean(d)),
                "sd_paired_diff": sd,
                "design_effect_used": float(deff),
                "design_effect_source": "validation population cluster size of "
                                        "this stratum; deff = m_bar, i.e. rho "
                                        "ASSUMED = 1",
                "cluster_size_population_val": mbar_pop,
                "cluster_size_this_smoke_cell": float(mbar_cell),
                "cluster_size_smoke_sample": float(smoke_mbar[stratum]),
                "icc_estimate_oneway": rho_hat,
                "design_effect_if_icc_used": (
                    None if rho_hat is None
                    else float(1.0 + (mbar_pop - 1.0) * rho_hat)),
                "projected_95_half_width_at_n": float(hw),
                "projected_90_half_width_at_n": float(hw90),
                "n_effective": float(n_eff),
                "n_projected": n_target,
                "is_registered_power_statistic": int(
                    kind == "aopc" and axis == "comprehensiveness"
                    and op == primary_operator),
                "note": "PROJECTION, not a measurement: sd measured on "
                        "VALIDATION at this smoke n and scaled by sqrt(n_eff), "
                        "an assumed rate. The DESIGN EFFECT is the validation "
                        "stratum's population cluster size with rho ASSUMED = 1 "
                        "(deff = m_bar); icc_estimate_oneway is recorded but "
                        "NOT used. The test stratum's own cluster size "
                        "cannot be measured before the test split opens."})
    return power


def load_champion(cfg: dict):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ch = R.resolve_champion(cfg)
    path = ch["checkpoint"]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, torch_dtype=torch.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()
    clf = EX.AspectClassifier(
        model, tok,
        encoding=str(cfg["champion"]["encoding"]),
        max_length=int(cfg["champion"]["max_length"]),
        batch_size=int(cfg.get("inference", {}).get("batch_size", 64)),
        device=dev)
    return ch, clf


def control_draws(cfg: dict) -> int:
    return max(1, int((cfg.get("faithfulness") or {}).get("control_draws", 1)))


def explain_all(clf, inst, cfg, seed: int
                ) -> dict[str, "EX.Attribution | list[EX.Attribution]"]:
    """
    Every explainer's attribution for one instance.

    The draw seeds are derived, not consecutive: `derive_seed(seed,
    "control_draw", d)` then goes through the ordinary per-instance derivation,
    so two draws of one instance are as independent as two different instances.
    """
    ecfg = cfg.get("explainer_config") or {}
    n_draws = control_draws(cfg)
    out: dict = {}
    for name in cfg["explainers"]:
        if name == FA.REQUIRED_CONTROL and n_draws > 1:
            out[name] = [
                EX.explain_instance(
                    clf, inst, name,
                    seed=EX.derive_seed(seed, "control_draw", str(d)),
                    cfg=ecfg.get(name) or {})
                for d in range(n_draws)]
        else:
            out[name] = EX.explain_instance(clf, inst, name, seed=seed,
                                            cfg=ecfg.get(name) or {})
    return out


def _pooled_breakdown(rows: list[dict], value_key: str,
                      by_key: str) -> dict[str, float | None]:
    """
    The mean of `value_key` split by `by_key` -- REPORTED, never gated on.

    A group whose values are all absent gets None, not 0.0 -- an absent group is
    not a group that scored zero.
    """
    groups: dict[str, list[float]] = {}
    for r in rows:
        g = str(r.get(by_key))
        v = r.get(value_key)
        groups.setdefault(g, [])
        if v is not None and not isinstance(v, str):
            groups[g].append(float(v))
    return {g: (float(np.mean(v)) if v else None)
            for g, v in sorted(groups.items())}


def refuse_non_finite_gate_values(named: dict[str, Any], what: str) -> None:
    """
    REFUSE a gate input that is not a finite number.
    """
    bad = {k: v for k, v in named.items()
           if v is None or not isinstance(v, (int, float))
           or isinstance(v, bool) or not math.isfinite(float(v))}
    if bad:
        raise SystemExit(
            f"REFUSING: {what} is not a finite number for {sorted(bad)} "
            f"({bad!r}). A NaN passes every `< floor` comparison, so this would "
            f"have been recorded as a GREEN operate gate with no measurement "
            f"behind it. Either the smoke sample produced no rows for that key "
            f"or an upstream column is absent; both are defects, not results.")


class MissingStratum(RuntimeError):
    pass


def power_consequences(stat: dict, t_f: float, impl_cap: float) -> dict:
    """    The caller's `if stat:` did not protect this: `stat` can be non-empty (only
    `all`, say) while `explicit` or `implicit` is missing.

    Extracted from `stage_preflight` so that it can be CALLED by a test. The
    branch it guards is unreachable from a preflight that has a GPU and a full
    smoke sample, and a guard no test can execute is a guard nobody has checked.
    """
    missing = [s for s in ("explicit", "implicit")
               if not isinstance(stat.get(s), dict)
               or stat[s].get("half_width_95") is None
               or stat[s].get("half_width_90") is None]
    if missing:
        raise MissingStratum(
            f"the declared power statistic has no usable half-width for "
            f"stratum/strata {missing}. The two declared adaptation "
            f"consequences are decided ON those half-widths, and a missing "
            f"stratum used to default to 0.0 -- which makes BOTH flags False, "
            f"i.e. 'no widening needed' AND 'F3e is a real equivalence "
            f"result'. Both defaults point toward claiming more. Refusing "
            f"rather than defaulting.")
    hw95_explicit = float(stat["explicit"]["half_width_95"])
    hw90_implicit = float(stat["implicit"]["half_width_90"])
    refuse_non_finite_gate_values(
        {"explicit.half_width_95": hw95_explicit,
         "implicit.half_width_90": hw90_implicit},
        "a declared power half-width")
    return {
        "adaptation_clause_scope": "CONFIRMATION CLAUSES ONLY (the authors). A "
            "wider bound is conservative about CLAIMING A WIN and "
            "ANTI-CONSERVATIVE about REFUTATION -- settled lesson. "
            "The explanation audit's refutation clauses (P8, P4a, P14) are stated in the effect "
            "size and their bounds DO NOT MOVE.",
        "confirmation_bound_would_widen": bool(hw95_explicit > t_f / 2),
        "registered_effect_size": t_f,
        "f3e_inconclusive_underpowered": bool(hw90_implicit > impl_cap),
        "f3e_half_width_cap": impl_cap,
    }


def flat_attrs(attrs: dict) -> list[tuple[str, "EX.Attribution", int]]:
    """[(name, attribution, draw_index)] over single and repeated draws alike."""
    out = []
    for name, val in attrs.items():
        if isinstance(val, (list, tuple)):
            out += [(name, a, i) for i, a in enumerate(val)]
        else:
            out.append((name, val, 0))
    return out


def attribution_record(a: EX.Attribution, stratum: str, draw: int = 0,
                       model_tag: str = "champion") -> dict:
    return {"instance_id": a.instance_id, "explainer": a.explainer,
            "attr_draw": int(draw), "model_tag": model_tag,
            "stratum": stratum, "seed": a.seed, "n_words": a.n_words,
            "pred": a.pred, "pred_prob": a.pred_prob, "scores": a.scores,
            "elapsed_s": a.elapsed_s, "n_forward_rows": a.n_forward_rows,
            "aligned": int(a.aligned), "align_note": a.align_note,
            "meta": a.meta}


def seed_sensitivity_checkpoints(cfg: dict) -> dict[int, Path]:
    """{seed: checkpoint dir} for arm A11, or {} when the arm is disabled."""
    ss = cfg.get("seed_sensitivity") or {}
    if not ss.get("enabled"):
        return {}
    champ = Path(str(cfg["champion"]["checkpoint"]))
    tag = champ.name
    if "_seed" not in tag:
        raise SystemExit(
            f"cannot derive the seed-sensitivity checkpoints: the champion "
            f"checkpoint {tag!r} does not end in _seed<N>")
    stem = tag.rsplit("_seed", 1)[0]
    out: dict[int, Path] = {}
    for sd in ss.get("seeds") or []:
        d = ROOT / champ.parent / f"{stem}_seed{int(sd)}"
        if not (d / "checkpoint.json").exists():
            raise SystemExit(
                f"seed_sensitivity seed {sd}: no checkpoint at {d}. The arm is "
                f"declared and budgeted; it may not be silently skipped. Either "
                f"the checkpoint exists or `seed_sensitivity.enabled` is false "
                f"and the arm leaves the analysis plan and the cost table.")
        out[int(sd)] = d
    return out


def preadapted_checkpoint(cfg: dict) -> Path | None:
    pa = cfg.get("preadapted") or {}
    if not pa.get("enabled"):
        return None
    phase = (cfg.get("phases") or {}).get("preadapted") or {}
    defaults = dict(phase.get("defaults") or {})
    seed = int((pa.get("explain_seed")
                if pa.get("explain_seed") is not None
                else (pa.get("seeds") or [42])[0]))
    arm = {**defaults, "model": pa.get("model", defaults.get("model")),
           "seed": seed}
    root = (phase.get("checkpoint") or {}).get("root", "checkpoints")
    return (ROOT / str(phase.get("out_dir", "")) / str(root) /
            R.arm_tag(arm, phase))


def load_checkpoint_clf(cfg: dict, path: Path, *, model_id: str | None = None):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(path), torch_dtype=torch.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()
    return EX.AspectClassifier(
        model, tok,
        encoding=str(cfg["champion"]["encoding"]),
        max_length=int(cfg["champion"]["max_length"]),
        batch_size=int(cfg.get("inference", {}).get("batch_size", 64)),
        device=dev)


def explore_subsample(items, n: int, seed: int):
    if n <= 0 or n >= len(items):
        return list(items)
    rng = np.random.default_rng(int(seed))
    idx = sorted(int(i) for i in rng.choice(len(items), size=int(n),
                                            replace=False))
    return [items[i] for i in idx]


def stage_preflight(cfg: dict, out: Path, stamp: dict, args) -> int:
    print("=" * 78)
    print("The explanation audit / STAGE D -- PREFLIGHT")
    print("IS evidence of :", cfg["is_evidence_of"])
    print("is NOT evidence of:", cfg["is_not_evidence_of"])
    print("=" * 78)

    gate_list = ["G0", "G1", "G2", "G4"]
    results, ok = QC.run(gate_list)
    for r in results:
        print(f"  [{r.status}] {r.gate}: {r.message}")
    write_json(out / "gates" / "qc_gates_preflight.json",
               {"provenance": stamp, "required": gate_list,
                "results": [r.as_dict() for r in results]})
    if not ok:
        print("REFUSING: a required QC gate is RED.", file=sys.stderr)
        return 2

    with SealGuard():
        ch = R.resolve_champion(cfg)
        print(f"\n  champion arm  : {ch['arm']}  (rule {ch['arm_rule']})")
        print(f"  champion seed : {ch['seed']}   (rule {ch['seed_rule']}, "
              f"val macro-F1 {ch['val_macro_f1']:.6f})")
        print(f"  seed spread   : {ch['seed_spread']}")
        print("  NOTE: the champion ARM is inside both candidate tie thresholds "
              "so it is the champion BY RULE, not by a separation. "
              "The explanation audit says so wherever it says 'champion'.")

        reg = R.validate_contrast_registry(cfg)
        print(f"\n  contrast declared plan: {len(reg['contrasts'])} contrasts, every "
              f"arms_rule on the validation-only whitelist, declared arms == "
              f"produced arms")

        if cfg.get("gates", {}).get("g10_required", True):
            pdir = ROOT / corpus(cfg)["champion_preds_dir"]
            preds = pdir / f"{ch['arm']}_seed{ch['seed']}.csv"
            g10 = QC.g10_explained_model_identity(
                Path(ch["checkpoint"]), preds, split_path(cfg, "val"))
            print(f"\n  [{g10.status}] G10: {g10.message}")
            g10_all = {"champion": g10.as_dict()}
            for extra_seed, ckpt in sorted(seed_sensitivity_checkpoints(cfg).items()):
                pr = pdir / f"{ch['arm']}_seed{extra_seed}.csv"
                g = QC.g10_explained_model_identity(
                    Path(ckpt), pr, split_path(cfg, "val"))
                print(f"  [{g.status}] G10 seed {extra_seed}: {g.message}")
                g10_all[f"seed_{extra_seed}"] = g.as_dict()
                if g.status != QC.GREEN:
                    g10 = g
            write_json(out / "gates" / "g10_identity.json",
                       {"provenance": stamp, "result": g10_all["champion"],
                        "all_explained_checkpoints": g10_all})
            if any(v.get("status") != QC.GREEN for v in g10_all.values()):
                print("REFUSING: an explained model is not the trained model.",
                      file=sys.stderr)
                return 2

        _, clf = load_champion(cfg)
        val = load_split(split_path(cfg, "val"))
        rng = np.random.default_rng(int(cfg.get("explainer_seed", 42)))
        expl_i = [i for i, it in enumerate(val) if not it.is_implicit_aspect]
        impl_i = [i for i, it in enumerate(val) if it.is_implicit_aspect]
        n_impl = int((cfg.get("gates", {}) or {}).get(
            "power_smoke_n_implicit", max(20, int(args.smoke_n) // 2)))
        idx = sorted(set(_draw_by_review(val, expl_i, int(args.smoke_n), rng)
                         + _draw_by_review(val, impl_i, n_impl, rng)))
        smoke_ix = {"explicit": [i for i in idx
                                 if not val[i].is_implicit_aspect],
                    "implicit": [i for i in idx if val[i].is_implicit_aspect]}
        smoke_ix["all"] = list(idx)
        pop_mbar = {"explicit": _cluster_size(val, expl_i),
                    "implicit": _cluster_size(val, impl_i),
                    "all": _cluster_size(val, expl_i + impl_i)}
        smoke_mbar = {k: _cluster_size(val, v) for k, v in smoke_ix.items()}
        print(f"\n  operate-gate smoke: {len(idx)} validation instances "
              f"({sum(1 for i in idx if not val[i].is_implicit_aspect)} explicit "
              f"/ {sum(1 for i in idx if val[i].is_implicit_aspect)} implicit), "
              f"DRAWN BY REVIEW")
        for _k in ("explicit", "implicit", "all"):
            print(f"    cluster size [{_k}]: validation population "
                  f"{pop_mbar[_k]:.4f}  /  this smoke sample "
                  f"{smoke_mbar[_k]:.4f}")
        fcfg = dict(cfg["faithfulness"])
        g7a, g7b, binding, faith_smoke = [], [], [], []
        for i in idx:
            it = val[int(i)]
            attrs = explain_all(clf, it, cfg, int(cfg.get("explainer_seed", 42)))
            vis = EX.visible_word_set(clf, it)
            inv, inv_meta = EX.coalition_invariant_visible_words(clf, it)
            for _nm, a, _d in flat_attrs(attrs):
                g7b.append({**EX.g7b_non_degeneracy(a, vis, inv, inv_meta),
                            "is_implicit": int(it.is_implicit_aspect)})
                space = EX.WordSpace.build(it.text)
                cand = EX.maskable_words(clf, it, space,
                                         bool(fcfg["exclude_aspect"]))
                ks = [r["k"] for r in FA.k_schedule(len(cand),
                                                    fcfg["k_fractions"])]
                g7a += EX.g7a_masking_operability(
                    clf, it, a, [k for k in ks if k > 0],
                    exclude_aspect=bool(fcfg["exclude_aspect"]),
                    operator=str(fcfg["primary_operator"]))
            scored = FA.score_instance(clf, it, attrs, fcfg)
            binding += scored["binding"]
            faith_smoke += [{**r, "review_id": it.review_id} for r in
                            scored["faithfulness"]]

        gates_cfg = cfg.get("gates", {})
        changed = float(np.mean([r["changed"] for r in g7a])) if g7a else 0.0
        nondeg = float(np.mean([r["non_degenerate"] for r in g7b])) if g7b else 0.0
        changed_by_explainer = _pooled_breakdown(g7a, "changed", "explainer")
        changed_by_k = _pooled_breakdown(g7a, "changed", "k")
        nondeg_by_explainer = _pooled_breakdown(g7b, "non_degenerate", "explainer")
        pr = {e: float(np.mean([r["participation_ratio_frac"] for r in g7b
                                if r["explainer"] == e
                                and r.get("participation_ratio_frac") is not None]))
              for e in cfg["explainers"]}
        sep = {e: pr["random"] - pr[e] for e in pr if e != "random"}
        kbind = float(np.mean([r["k_ge_n_maskable"] for r in binding])) \
            if binding else 0.0
        refuse_non_finite_gate_values(pr, "the participation ratio")
        refuse_non_finite_gate_values(sep, "the participation-ratio separation "
                                           "from the random control")
        refuse_non_finite_gate_values(
            {"g7a_changed": changed, "g7b_non_degenerate": nondeg,
             "k_ge_n_maskable": kbind}, "a pooled operate-gate fraction")
        report = {
            "provenance": stamp, "n_smoke_instances": len(idx), "split": "val",
            "g7a_changed_fraction": changed,
            "g7a_floor": gates_cfg.get("g7a_min_changed_fraction"),
            "g7b_non_degenerate_fraction": nondeg,
            "g7b_floor": gates_cfg.get("g7b_min_non_degenerate_fraction"),
            "participation_ratio_frac": pr,
            "participation_ratio_separation_from_random": sep,
            "participation_ratio_separation_direction":
                "random MINUS explainer -- an informative explainer is more "
                "CONCENTRATED than uniform noise, so its participation ratio is "
                "lower and the difference is positive",
            "participation_ratio_separation_floor":
                gates_cfg.get("g7b_min_participation_ratio_separation"),
            "k_ge_n_maskable_fraction": kbind,
            "k_ge_n_maskable_ceiling":
                gates_cfg.get("max_k_ge_n_maskable_fraction"),
            "note": "the LEADING G7b statistic is the participation "
                    "ratio's SEPARATION from the random control, not "
                    "`non_degenerate`, which returns 1 for any two distinct "
                    "floats.",
            "g7a_changed_by_explainer_REPORTED_NOT_GATED": changed_by_explainer,
            "g7a_changed_by_k_REPORTED_NOT_GATED": changed_by_k,
            "g7b_non_degenerate_by_explainer_REPORTED_NOT_GATED":
                nondeg_by_explainer,
            "pooling_note":
                "G7a and G7b are gated on the POOLED fraction over all arms, "
                "INCLUDING the random control, because that is the form "
                "The config declares (G7b: '>= 0.95 of (instance, "
                "explainer) attributions non-degenerate'; G7a is declared "
                "'per k' and is pooled over k here). A per-explainer minimum "
                "would be a STRICTLY TIGHTER gate than the one declared, so "
                "it is reported and not enforced.",
        }
        n_by_stratum = {
            "explicit": int(cfg["sample"]["expected_n"]),
            "implicit": int(cfg["implicit_stratum"]["expected_n"]),
        }
        n_by_stratum["all"] = n_by_stratum["explicit"] + n_by_stratum["implicit"]
        power = project_power(faith_smoke, n_by_stratum, pop_mbar, smoke_mbar,
                              str(fcfg["primary_operator"]))
        write_csv_fresh(out / "gates" / "faithfulness_smoke_val.csv",
                        faith_smoke, stamp)
        write_csv_fresh(out / "gates" / "power_projection_val.csv", power, stamp)

        headline = [r for r in power if r["is_registered_power_statistic"]]
        stat = {}
        for stratum in ("explicit", "implicit", "all"):
            rows_s = [r for r in headline if r["stratum"] == stratum]
            if not rows_s:
                continue
            worst = max(rows_s, key=lambda r: r["projected_95_half_width_at_n"])
            stat[stratum] = {
                "half_width_95": worst["projected_95_half_width_at_n"],
                "half_width_90": worst["projected_90_half_width_at_n"],
                "worst_explainer": worst["explainer"],
                "sd_paired_diff": worst["sd_paired_diff"],
                "design_effect_used": worst["design_effect_used"],
                "design_effect_source": worst["design_effect_source"],
                "cluster_size_population_val": worst["cluster_size_population_val"],
                "cluster_size_smoke_sample": worst["cluster_size_smoke_sample"],
                "icc_estimate_oneway": worst["icc_estimate_oneway"],
                "n_smoke": worst["n_smoke"], "n_projected": worst["n_projected"]}
        report["registered_power_statistic"] = {
            "definition": "95% half-width of the paired per-instance difference "
                          "(explainer - random) in AOPC-comprehensiveness under "
                          f"the `{fcfg['primary_operator']}` operator, per "
                          "stratum, MAXIMISED over the three explainers",
            "design_effect_assumption": "deff = m_bar (the stratum's mean "
                                        "instances per review, measured on the "
                                        "VALIDATION population), i.e. the "
                                        "intra-class correlation is ASSUMED to "
                                        "be 1. Conservative in both declared "
                                        "uses. rho is estimated by one-way "
                                        "ANOVA and recorded as "
                                        "`icc_estimate_oneway`, and it is NOT "
                                        "used in any bound.",
            "cluster_size_population_val": pop_mbar,
            "cluster_size_smoke_sample": smoke_mbar,
            "source_file": "gates/power_projection_val.csv "
                           "(is_registered_power_statistic == 1)",
            "by_stratum": stat}
        t_f = float((cfg.get("power") or {}).get("registered_effect_size", 0.02))
        impl_cap = float((cfg.get("power") or {}).get(
            "implicit_half_width_inconclusive_above", 0.015))
        try:
            report["power_consequences"] = power_consequences(
                stat, t_f, impl_cap)
        except MissingStratum as exc:
            print(f"\n  POWER: {exc}", file=sys.stderr)
            return 3
        if stat:
            for k, v in stat.items():
                print(f"\n  POWER [{k}] 95% half-width of the paired "
                      f"AOPC-comprehensiveness difference at n = "
                      f"{v['n_projected']}: {v['half_width_95']:.5f} "
                      f"(worst explainer {v['worst_explainer']}, "
                      f"90% {v['half_width_90']:.5f})")
            print("  A declared effect size smaller than TWICE this is not "
                  "resolvable, and only a CONFIRMATION bound may widen.")
        else:
            print("\n  POWER: the declared statistic has no rows -- the smoke "
                  "produced no AOPC-comprehensiveness cell with a paired "
                  "control. That is a defect, not a small sample.", file=sys.stderr)
            return 3
        write_json(out / "gates" / "operate_gates_val.json", report)
        print(f"\n  G7a changed          {changed:.4f}  (floor "
              f"{report['g7a_floor']})")
        print(f"  G7b non-degenerate   {nondeg:.4f}  (floor "
              f"{report['g7b_floor']})")
        print(f"  participation ratio  {pr}")
        print(f"  separation vs random {sep}  (floor "
              f"{report['participation_ratio_separation_floor']})")
        print(f"  k >= n_maskable      {kbind:.4f}  (ceiling "
              f"{report['k_ge_n_maskable_ceiling']})")
        print(f"  [reported, not gated] G7a changed by explainer "
              f"{changed_by_explainer}")
        print(f"  [reported, not gated] G7a changed by k {changed_by_k}")
        print(f"  [reported, not gated] G7b non-degenerate by explainer "
              f"{nondeg_by_explainer}")

        problems = []
        if changed < float(report["g7a_floor"]):
            problems.append("G7a below its declared floor")
        if nondeg < float(report["g7b_floor"]):
            problems.append("G7b below its declared floor")
        if min(sep.values(), default=0.0) < float(
                report["participation_ratio_separation_floor"]):
            problems.append("an explainer's participation ratio does not "
                            "separate from the random control")
        if kbind > float(report["k_ge_n_maskable_ceiling"]):
            problems.append("too many (instance, k) cells mask the WHOLE "
                            "maskable set -- the round would test the clip")
        if problems:
            print("\n  OPERATE GATES FAILED:", file=sys.stderr)
            for p in problems:
                print(f"    - {p}", file=sys.stderr)
            print("  The arm is RE-SPECIFIED before compute is spent "
                  "(G7).", file=sys.stderr)
            return 3
    print("\n  PREFLIGHT GREEN.")
    return 0


_SEED_CHECK_COLUMNS_ADDED_20260902 = ("mid_ranks_identical",
                                      "attribution_degenerate")
_STABILITY_ROW_FILES = ("stability.csv", "seed_independence_check.csv",
                        "stability_cross_explainer.csv")
_TRUNCATION_ROW_FILES = ("truncation_stratum.csv",)


def _mid_ranks(v) -> np.ndarray:
    """The mid-rank vector Spearman is computed FROM (scipy, average method).
    """
    return sp_stats.rankdata(np.asarray(v, dtype=float), method="average")


def ranking_invariance_check(x, y, top_a, top_b, tol: float) -> dict:
    """The measured fields of ONE seed-independence check row.

    `x`, `y`   one explainer's attribution vector under two explainer seeds.
    `top_a`, `top_b`   their top-5 sets, from `explain.top_k` -- ONE top-k rule
               exists in this codebase and it breaks ties by word position.
    Returns the row's measured columns only; the caller adds the identifiers.

    `attribution_degenerate` marks a row that HAS NO RANKING: a constant
    attribution vector, or fewer than two words. `metrics.spearman` returns NaN
    on both by contract, and "the ranking did not change" is vacuously true of
    both. Such a row is recorded and counted separately, and
    `vacuous_seed_independence` refuses to let a whole explainer's evidence
    consist of them.
    """
    from absa_xai import metrics as M

    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if a.shape != b.shape:
        raise ValueError(
            f"ranking_invariance_check: the two seeds produced attribution "
            f"vectors of different lengths ({a.shape} vs {b.shape})")
    n = int(a.size)
    mad = float(np.max(np.abs(a - b))) if n else 0.0
    rho = M.spearman(a, b) if n >= 2 else float("nan")
    ranks_identical = bool(np.array_equal(_mid_ranks(a), _mid_ranks(b)))
    same_top = set(map(int, top_a)) == set(map(int, top_b))
    degenerate = bool(n < 2 or np.all(a == a[0]) or np.all(b == b[0]))
    return {
        "bit_identical_across_seeds": int(bool(np.array_equal(a, b))),
        "max_abs_diff": mad,
        "tolerance": float(tol),
        "spearman_across_seeds": rho,
        "top5_identical": int(same_top),
        "mid_ranks_identical": int(ranks_identical),
        "attribution_degenerate": int(degenerate),
        "ranking_invariant": int(ranks_identical and same_top and mad <= tol),
    }


def vacuous_seed_independence(checks: list[dict], declared) -> list[str]:
    """Declared seed-independent explainers with NO non-degenerate check row.
    """
    out: list[str] = []
    for nm in declared:
        rows = [c for c in checks if c["explainer"] == nm]
        if not any(not c["attribution_degenerate"] for c in rows):
            out.append(str(nm))
    return out


def _csv_header(path: Path) -> list[str]:
    """The header row of `path`, or [] if it has none."""
    with open(path, newline="", encoding="utf-8") as fh:
        return next(csv.reader(fh), [])


def _csv_data_rows(path: Path) -> int:
    """Rows after the header. -1 if the file is absent."""
    if not path.exists():
        return -1
    with open(path, newline="", encoding="utf-8") as fh:
        return max(0, sum(1 for _ in csv.reader(fh)) - 1)


def seed_independence_verdict(checks: list[dict], tol: float,
                              declared) -> tuple[int, dict, str, list[str]]:
    """(return code, counts, the stdout summary, the stderr alarm lines).
    """
    bad = [c for c in checks if not c["ranking_invariant"]]
    moved = [c for c in bad if not c["mid_ranks_identical"]]
    top_only = [c for c in bad
                if c["mid_ranks_identical"] and not c["top5_identical"]]
    over_tol = [c for c in bad
                if c["mid_ranks_identical"] and c["top5_identical"]
                and c["max_abs_diff"] > c["tolerance"]]
    unexplained = [c for c in bad
                   if c["mid_ranks_identical"] and c["top5_identical"]
                   and c["max_abs_diff"] <= c["tolerance"]]
    bucket_sum = len(moved) + len(top_only) + len(over_tol) + len(unexplained)
    if bucket_sum != len(bad):
        raise AssertionError(
            f"seed_independence_verdict: {len(bad)} flagged rows but the "
            f"cause buckets account for {bucket_sum} of them "
            f"(ranks {len(moved)}, top5 {len(top_only)}, "
            f"over-tolerance {len(over_tol)}, unexplained {len(unexplained)}). "
            f"The buckets must partition the flagged rows; a row in none of "
            f"them is a failure this stage would report without a cause, and a "
            f"row in two is a cause counted twice. The likeliest reason is a "
            f"non-finite max_abs_diff, for which every comparison is False.")
    vacuous = vacuous_seed_independence(checks, declared)
    counts = {
        "n_checks": len(checks),
        "n_bit_identical": sum(1 for c in checks
                               if c["bit_identical_across_seeds"]),
        "n_degenerate": sum(1 for c in checks if c["attribution_degenerate"]),
        "n_rho_off": sum(1 for c in checks
                         if c["ranking_invariant"]
                         and np.isfinite(c["spearman_across_seeds"])
                         and c["spearman_across_seeds"] != 1.0),
        "n_flagged": len(bad),
        "n_ranks_moved": len(moved),
        "n_top5_moved": len(top_only),
        "n_over_tol": len(over_tol),
        "n_unexplained": len(unexplained),
        "n_flagged_bit_identical": sum(1 for c in bad
                                       if c["bit_identical_across_seeds"]),
        "vacuous": list(vacuous),
    }
    summary = (
        f"seed-independence checks {counts['n_checks']}, "
        f"{counts['n_bit_identical']} bit-identical, {counts['n_rho_off']} "
        f"rank-invariant with a cross-seed Spearman within float noise of 1.0 "
        f"(NOT a failure), {counts['n_degenerate']} degenerate (no ranking: a "
        f"constant attribution or fewer than 2 words, Spearman undefined), "
        f"{counts['n_flagged']} NOT RANKING-INVARIANT")
    alarms: list[str] = []
    if vacuous:
        alarms.append(
            f"  REFUSING: {sorted(vacuous)} produced NO usable "
            f"seed-independence evidence -- either every check row was "
            f"DEGENERATE (a constant attribution or fewer than 2 words, for "
            f"which there is no ranking to be invariant and `metrics.spearman` "
            f"is NaN by contract), or no check row was produced at all. Vacuous "
            f"invariance is not evidence, argument for excluding "
            f"these explainers from the stability axis rests on this check.")
        return 3, counts, summary, alarms
    if not bad:
        return 0, counts, summary, alarms
    alarms.append(
        f"  SEED-INDEPENDENCE CHECK FAILED on {len(bad)} of {len(checks)} rows. "
        f"{len(moved)} where the MID-RANK VECTOR changed with the seed (a "
        f"genuine ranking change); {len(top_only)} where the ranking held but "
        f"the reported top-5 SET changed; {len(over_tol)} where ranking and "
        f"top-5 both held but |x-y| exceeded the declared tolerance {tol:g}.")
    if unexplained:
        alarms.append(
            f"  {len(unexplained)} flagged rows are explained by NONE of the "
            f"three: their ranks match, their top-5 sets match and their |x-y| "
            f"is inside the tolerance. The row and the predicate disagree, "
            f"which is a fault in this stage, not a finding about the "
            f"explainer.")
    alarms.append(
        f"  {counts['n_flagged_bit_identical']} of the {len(bad)} flagged rows "
        f"have attribution vectors that are equal BIT FOR BIT across seeds.")
    if counts["n_flagged_bit_identical"] == len(bad):
        alarms.append(
            "  ALL of them are. Bit-identical arrays cannot have changed their "
            "ranking, so this is an INSTRUMENT failure in the check itself, not "
            "a finding about the explainer: read `ranking_invariance_check` "
            "before touching the explainer or the config. (A cross-seed "
            "Spearman that is not exactly 1.0 is NOT a failure -- on tied "
            "attributions scipy's mid-rank arithmetic lands 1-2 ULP below 1.0, "
            "which is why the predicate is on the ranks and not on the "
            "correlation.)")
    for c in bad[:5]:
        alarms.append(
            f"    {c['instance_id']} {c['explainer']}: "
            f"mid_ranks_identical={c['mid_ranks_identical']} "
            f"top5_identical={c['top5_identical']} "
            f"max_abs_diff={c['max_abs_diff']:.3g} "
            f"spearman={c['spearman_across_seeds']!r} "
            f"bit_identical={c['bit_identical_across_seeds']}")
    if moved:
        alarms.append(
            "  A declared seed-independent explainer CHANGED ITS RANKING with "
            "the seed. That is either a config change or a library change, and "
            "it invalidates the argument for excluding it from the "
            "stability axis -- which would have to be re-declared.")
    return 3, counts, summary, alarms


def refuse_existing_stability_rows(rows_dir: Path) -> str | None:
    """A refusal message if this stage has already written into `rows_dir`.

    THE STAGE IS NOT RESUMABLE. It recomputes every instance on every invocation
    and appends all three of its row files at the end -- `stability.csv`,
    `seed_independence_check.csv` and `stability_cross_explainer.csv` -- so a
    second run into the same directory appends a SECOND COMPLETE COPY of all
    three. Nothing downstream would catch it: G11's duplicate-identity detector
    is populated for the four faithfulness families only, the README run order passes
    `--allow-results-main` with no cleanup, and there is no resume marker. Every
    n doubles, so every mean keeps its value while its confidence interval
    narrows and every paired test gains power it has not earned -- wrong in the
    direction of false confidence, on the LIME stability axis and on P9's
    comparator.
    """
    present = [(nm, _csv_data_rows(rows_dir / nm))
               for nm in _STABILITY_ROW_FILES]
    occupied = [(nm, n) for nm, n in present if n > 0]
    stale_header = [
        nm for nm, n in present
        if n >= 0 and nm == "seed_independence_check.csv"
        and any(c not in _csv_header(rows_dir / nm)
                for c in _SEED_CHECK_COLUMNS_ADDED_20260902)]
    if not occupied and not stale_header:
        return None
    parts: list[str] = []
    if occupied:
        listing = "; ".join(f"{nm} ({n} rows)" for nm, n in occupied)
        parts.append(
            f"REFUSING to start the stability stage: it has already written "
            f"into {rows_dir}. This stage is NOT resumable -- it recomputes "
            f"every instance and appends at the end -- so re-running it here "
            f"would add a SECOND COMPLETE COPY of every row, doubling every n "
            f"and narrowing every confidence interval on evidence that was "
            f"counted twice. ALL THREE of the stage's row files must be dealt "
            f"with together, not just the one that is in your way: "
            f"{', '.join(_STABILITY_ROW_FILES)}. Found: {listing}.")
        absent = [nm for nm, n in present if n <= 0]
        if absent:
            parts.append(
                f"(Currently empty or absent: {', '.join(absent)} -- they will "
                f"be written by the re-run, so they must not be left holding "
                f"half of one attempt and half of another.)")
    if stale_header:
        lead = ("Additionally, " if occupied else
                f"REFUSING to start the stability stage: in {rows_dir}, ")
        parts.append(
            f"{lead}{stale_header[0]} predates the 2026-09-02 "
            f"seed-independence repair: its header carries no "
            f"{list(_SEED_CHECK_COLUMNS_ADDED_20260902)}, so `append_csv` would "
            f"refuse it at the END of the stage -- after every GPU-hour the "
            f"stage costs -- whether or not it currently holds a single data "
            f"row.")
    parts.append(
        "Move ALL THREE files aside together, or run the stage into a fresh "
        "output directory. Moving them is a deliberate decision: runs/ is "
        "append-only and nothing in this driver deletes from it.")
    return " ".join(parts)


def stage_stability(cfg: dict, out: Path, stamp: dict, args) -> int:
    st = cfg["stability"]
    refusal = refuse_existing_stability_rows(out / "rows")
    if refusal:
        print(refusal, file=sys.stderr)
        return 3
    with SealGuard():
        _, clf = load_champion(cfg)
        val = load_split(split_path(cfg, "val"))
        order = sorted([i for i in val if not i.is_implicit_aspect],
                       key=lambda i: (len(i.text.split()), i.instance_id))
        step = max(1, len(order) // int(st["n_instances"]))
        sample = order[::step][:int(st["n_instances"])]
        fracs = list(cfg["faithfulness"]["k_fractions"])
        rows, checks, cross = [], [], []
        cross_explainers = list(st.get("cross_explainers", ["shap", "ig"]))
        tol = float(st.get("seed_independence_tolerance", 1e-6))
        for it in sample:
            space = EX.WordSpace.build(it.text)
            cand = EX.maskable_words(
                clf, it, space, bool(cfg["faithfulness"]["exclude_aspect"]))
            k_by_frac = {float(r["k_frac"]): int(r["k"])
                         for r in FA.k_schedule(len(cand), fracs)}
            k5 = min(5, len(cand))
            for name in st["explainers"]:
                a = {sd: EX.explain_instance(
                        clf, it, name, seed=int(sd),
                        cfg=(cfg["explainer_config"].get(name) or {}))
                     for sd in st["seeds"]}
                n = a[st["seeds"][0]].n_words
                for i in range(len(st["seeds"])):
                    for j in range(i + 1, len(st["seeds"])):
                        x, y = (a[st["seeds"][i]].array(),
                                a[st["seeds"][j]].array())
                        from absa_xai import metrics as M

                        row = {"instance_id": it.instance_id, "explainer": name,
                               "seed_a": st["seeds"][i], "seed_b": st["seeds"][j],
                               "n_words": n, "n_candidates": len(cand),
                               "spearman": M.spearman(x, y),
                               "kendall_tau_b": M.kendall_tau(x, y),
                               "spearman_candidates": (
                                   M.spearman(x[cand], y[cand])
                                   if len(cand) >= 2 else float("nan")),
                               "kendall_tau_b_candidates": (
                                   M.kendall_tau(x[cand], y[cand])
                                   if len(cand) >= 2 else float("nan")),
                               "top5_jaccard": M.top_k_jaccard(
                                   EX.top_k(x, k5, cand), EX.top_k(y, k5, cand))}
                        for f in fracs:
                            k = k_by_frac[float(f)]
                            row[f"jaccard_k{f:g}"] = M.top_k_jaccard(
                                EX.top_k(x, k, cand), EX.top_k(y, k, cand))
                        rows.append(row)
            if cross_explainers:
                base_seed = int(cfg.get("explainer_seed", 42))
                cattrs = {nm: EX.explain_instance(
                    clf, it, nm, seed=base_seed,
                    cfg=(cfg["explainer_config"].get(nm) or {}))
                    for nm in cross_explainers}
                cattrs["lime"] = EX.explain_instance(
                    clf, it, "lime", seed=int(st["seeds"][0]),
                    cfg=(cfg["explainer_config"].get("lime") or {}))
                for r in FA.agreement_rows(
                        it.instance_id, cattrs, cand, fracs,
                        by_absolute=bool(
                            cfg["faithfulness"].get("rank_by_absolute", False)),
                        is_implicit=it.is_implicit_aspect):
                    if "lime" in (r["explainer_a"], r["explainer_b"]):
                        cross.append({**r, "split": "val",
                                      "lime_seed": int(st["seeds"][0]),
                                      "comparator_for": "S1/P9"})

            for name in st.get("assert_seed_independent", []):
                a0 = EX.explain_instance(clf, it, name, seed=int(st["seeds"][0]),
                                         cfg=cfg["explainer_config"].get(name) or {})
                a1 = EX.explain_instance(clf, it, name, seed=int(st["seeds"][-1]),
                                         cfg=cfg["explainer_config"].get(name) or {})
                x, y = a0.array(), a1.array()
                n = a0.n_words
                chk_cand = list(range(n))
                chk_k5 = min(5, n)
                checks.append({
                    "instance_id": it.instance_id, "explainer": name,
                    **ranking_invariance_check(
                        x, y,
                        EX.top_k(x, chk_k5, chk_cand),
                        EX.top_k(y, chk_k5, chk_cand), tol)})
    append_csv(out / "rows" / "stability.csv", rows, stamp)
    append_csv(out / "rows" / "seed_independence_check.csv", checks, stamp)
    append_csv(out / "rows" / "stability_cross_explainer.csv", cross, stamp)
    rc, _, summary, alarms = seed_independence_verdict(
        checks, tol, st.get("assert_seed_independent", []))
    print(f"  cross-explainer comparator rows (same instances) {len(cross)}")
    print(f"  stability rows {len(rows)}; {summary}")
    for line in alarms:
        print(line, file=sys.stderr)
    return rc


def refuse_existing_truncation_rows(rows_dir: Path) -> str | None:
    """A refusal message if the truncation stage has already written here.

    Reads a row count and NOTHING else. Nothing under `runs/` is
    modified here; whether an aborted attempt's rows are discarded is a
    deliberate decision.
    """
    present = [(nm, _csv_data_rows(rows_dir / nm))
               for nm in _TRUNCATION_ROW_FILES]
    occupied = [(nm, n) for nm, n in present if n > 0]
    if not occupied:
        return None
    listing = "; ".join(f"{nm} ({n} rows)" for nm, n in occupied)
    return (
        f"REFUSING to start the truncation stage: it has already written into "
        f"{rows_dir} ({listing}). The stage is NOT resumable -- it recomputes "
        f"every truncating instance and appends at the end -- so re-running it "
        f"here would add a SECOND COMPLETE COPY of every row, doubling every n "
        f"while every mean holds still. Move the file aside, or run into a "
        f"fresh output directory. Moving it is a deliberate decision: runs/ is "
        f"append-only and nothing in this driver deletes from it.")


def stage_truncation(cfg: dict, out: Path, stamp: dict, args) -> int:
    ts = cfg["truncation_stratum"]
    if not ts.get("enabled"):
        return 0
    refusal = refuse_existing_truncation_rows(out / "rows")
    if refusal:
        print(refusal, file=sys.stderr)
        return 3
    with SealGuard():
        _, clf = load_champion(cfg)
        train = load_split(split_path(cfg, str(ts["split"])))
        keep = []
        for it in train:
            v = clf.view(it.text, it.aspect, align_words=False)
            if v.meta.get("truncated"):
                keep.append(it)
        rng = np.random.default_rng(20260901)
        if len(keep) > int(ts["max_n"]):
            keep = [keep[int(i)] for i in
                    rng.choice(len(keep), int(ts["max_n"]), replace=False)]
        print(f"  {len(keep)} truncating instances drawn from "
              f"{ts['split']} ({len(train)} total)")
        rows = []
        for it in keep:
            attrs = explain_all(clf, it, cfg, int(cfg.get("explainer_seed", 42)))
            vis = EX.visible_word_set(clf, it)
            inv, inv_meta = EX.coalition_invariant_visible_words(clf, it)
            for _nm, a, d in flat_attrs(attrs):
                rows.append({**EX.g7b_non_degeneracy(a, vis, inv, inv_meta),
                             "attr_draw": int(d),
                             "split": str(ts["split"]),
                             "is_implicit": int(it.is_implicit_aspect),
                             "n_visible_all_masked": inv_meta["n_visible_all_masked"],
                             "never_pool": 1,
                             "stratum_note": "TRUNCATING instances from the "
                                             "TRAIN split; non-representative by "
                                             "construction; NEVER pooled with the "
                                             "test-set numbers"})
    append_csv(out / "rows" / "truncation_stratum.csv", rows, stamp)
    defined = [r for r in rows if r.get("mass_on_invisible_invariant") is not None]
    n_draws = control_draws(cfg)
    print(f"  {len(rows)} rows over {len(keep)} instances x "
          f"{len(cfg['explainers'])} explainer(s) with the control drawn "
          f"{n_draws}x (attr_draw 0..{n_draws - 1}); the invariant-invisible "
          f"null is DEFINED on {len(defined)} of them")
    return 0




DRIVER_PATH = "scripts/explanation_audit.py"


def driver_sha256() -> str:
    """The sha256 (first 16 hex) of THIS FILE, recomputed from disk every call."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


def build_stamp(cfg: dict) -> dict:
    stamp = dict(provenance.stamp(cfg, seed=int(cfg.get("explainer_seed", 42))))
    stamp["driver_sha256"] = driver_sha256()
    stamp["driver_path"] = DRIVER_PATH
    stamp["code_hash_scope"] = ("absa_xai/**/*.py ONLY -- see driver_sha256 for "
                                "this script, which code_hash does not cover")
    return stamp




def refuse_missing_explore_checkpoints(cfg: dict) -> None:
    problems: list[str] = []
    seed_sensitivity_checkpoints(cfg)
    pa = cfg.get("preadapted") or {}
    if pa.get("enabled"):
        ck = preadapted_checkpoint(cfg)
        if ck is None or not (ck / "checkpoint.json").exists():
            problems.append(
                f"arm A12 (`preadapted`) is ENABLED but has no checkpoint at "
                f"{ck}. Train the `preadapted` phase of classifier_benchmark.yaml "
                f"first, or set `preadapted.enabled: false`")
    if problems:
        bullets = "".join(f"\n  - {q}" for q in problems)
        raise SystemExit(
            f"REFUSING to open the test split:{bullets}\n"
            "  These arms are explained in the same test-split stage, "
            "so an arm missing here would be missing from the run."
            "")


def stage_explain(cfg: dict, out: Path, stamp: dict, args) -> int:
    """THE ONE SEAL OPENING."""
    round_id = str((cfg.get("preregistration") or {}).get("round_id") or "R3")
    refuse_missing_explore_checkpoints(cfg)
    cor = corpus(cfg)
    g2 = QC.g2_test_seal(cor["eval_stage"], family=cor["seal_family"])
    print(f"  [{g2.status}] G2: {g2.message}")
    if g2.status != QC.GREEN:
        return 2

    with SealGuard():
        _, clf = load_champion(cfg)
    fcfg = dict(cfg["faithfulness"])
    row_files = MAIN_ROW_FILES
    file_done = {key: done_ids(out / "rows" / fname)
                 for key, fname in row_files}
    already = set.intersection(*file_done.values()) if file_done else set()
    partial = set().union(*file_done.values()) - already
    if already:
        print(f"  RESUMING: {len(already)} instance(s) already scored in ALL "
              f"four row files")
    if partial:
        print(f"  {len(partial)} instance(s) are PARTIALLY written (present in "
              f"some row files, absent from others). They will be re-scored and "
              f"only the missing files will be appended to -- no row is written "
              f"twice.")

    with SEAL.open_one_family(
            cor["seal_family"],
            reason=f"Stage D ({cor['name']}): the faithfulness/plausibility "
                   f"audit runs on the test split, once, after the "
                   f"champion was fixed from validation and the "
                   f"analysis plan was committed") as seal:
        test = load_split(split_path(cfg, "test"))
        explicit = [i for i in test if not i.is_implicit_aspect]
        implicit = [i for i in test if i.is_implicit_aspect]
        print(f"  test split opened: {len(test)} instances "
              f"({len(explicit)} explicit / {len(implicit)} implicit), "
              f"{len({i.review_id for i in test})} reviews")

        todo = [i for i in (explicit + implicit) if i.instance_id not in already]
        t0 = time.time()
        n_rows = 0
        apath = out / "attributions" / "attributions.jsonl"
        apath.parent.mkdir(parents=True, exist_ok=True)
        attr_done = jsonl_ids(apath)
        if attr_done:
            print(f"  {len(attr_done)} instance(s) already have attributions on "
                  f"disk; they will not be written twice")
        for n, it in enumerate(todo, 1):
            stratum = "implicit" if it.is_implicit_aspect else "explicit"
            attrs = explain_all(clf, it, cfg, int(cfg.get("explainer_seed", 42)))
            scored = FA.score_instance(clf, it, attrs, fcfg)
            append_attributions(apath, attr_done, it.instance_id, attrs,
                                stratum)
            n_rows += append_instance_rows(
                out / "rows", row_files, file_done, scored,
                {"stratum": stratum}, stamp, it.instance_id)
            if n % 250 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"    {n}/{len(todo)} instances, {el/60:.1f} min, "
                      f"{el/max(n,1):.2f} s/instance "
                      f"(projected {el/max(n,1)*len(todo)/3600:.2f} h)")
        n_a11 = n_a12 = 0
        ss = cfg.get("seed_sensitivity") or {}
        ckpts = seed_sensitivity_checkpoints(cfg)
        if ckpts:
            sample = explore_subsample(explicit, int(ss.get("n_instances", 500)),
                                       int(ss.get("sample_seed", 20260901)))
            print(f"\n  A11 SEED SENSITIVITY (EXPLORE): {len(ckpts)} further "
                  f"seeds x {len(sample)} explicit test instances. This is the "
                  f"only evidence about whether the faithfulness story belongs "
                  f"to the model or to a seed inside the tie band.")
            a11_files = A11_ROW_FILES
            a11_done = {key: done_pairs(out / "rows" / fname,
                                        ("instance_id", "model_seed"))
                        for key, fname in a11_files}
            for sd, ckpt in sorted(ckpts.items()):
                clf_s = load_checkpoint_clf(cfg, ckpt)
                for it in sample:
                    attrs = explain_all(clf_s, it, cfg,
                                        int(cfg.get("explainer_seed", 42)))
                    sc = FA.score_instance(clf_s, it, attrs, fcfg)
                    tag = {"stratum": "explicit", "arm_role": "seed_sensitivity",
                           "model_seed": int(sd), "explore": 1}
                    n_a11 += append_instance_rows(
                        out / "rows", a11_files, a11_done, sc, tag, stamp,
                        (it.instance_id, str(int(sd))))
                del clf_s
                _free_cuda()
                print(f"    seed {sd}: {len(sample)} instances scored")

        pa = cfg.get("preadapted") or {}
        pa_ckpt = preadapted_checkpoint(cfg)
        if pa.get("enabled") and pa_ckpt is not None:
            if not (pa_ckpt / "checkpoint.json").exists():
                print(f"REFUSING: arm A12 is ENABLED in the config but has no "
                      f"checkpoint at {pa_ckpt}. Train the `preadapted` phase "
                      f"of classifier_benchmark.yaml first, or set "
                      f"`preadapted.enabled: false`.",
                      file=sys.stderr)
                return 2
            else:
                sample = explore_subsample(explicit,
                                           int(pa.get("n_instances", 1000)),
                                           int(pa.get("sample_seed", 20260901)))
                print(f"\n  A12 PRE-ADAPTED (EXPLORE): {len(sample)} explicit "
                      f"test instances. Not budget-matched, pre-training data "
                      f"not auditable, NO confirmatory contrast.")
                a12_files = A12_ROW_FILES
                a12_done = {key: done_ids(out / "rows" / fname)
                            for key, fname in a12_files}
                clf_p = load_checkpoint_clf(cfg, pa_ckpt)
                for it in sample:
                    attrs = explain_all(clf_p, it, cfg,
                                        int(cfg.get("explainer_seed", 42)))
                    sc = FA.score_instance(clf_p, it, attrs, fcfg)
                    tag = {"stratum": "explicit", "arm_role": "preadapted",
                           "model": str(pa.get("model")), "explore": 1}
                    n_a12 += append_instance_rows(
                        out / "rows", a12_files, a12_done, sc, tag, stamp,
                        it.instance_id)
                del clf_p
                _free_cuda()

        summary = {
            "provenance": stamp, "round": cfg["round"], "round_id": round_id,
            "n_a11_seed_sensitivity_rows": n_a11,
            "n_a12_preadapted_rows": n_a12,
            "a11_seeds": sorted(ckpts),
            "a12_checkpoint": str(pa_ckpt) if pa_ckpt else None,
            "n_test_instances": len(test), "n_explicit": len(explicit),
            "n_implicit": len(implicit),
            "n_scored_this_invocation": len(todo),
            "n_faithfulness_rows_this_invocation": n_rows,
            "explainers": cfg["explainers"],
            "random_control_present": FA.REQUIRED_CONTROL in cfg["explainers"],
            "k_fractions": fcfg["k_fractions"], "operators": fcfg["operators"],
            "primary_operator": fcfg["primary_operator"],
            "elapsed_hours": (time.time() - t0) / 3600.0,
            "what_this_is_evidence_of": cfg["is_evidence_of"],
            "what_this_is_not_evidence_of": cfg["is_not_evidence_of"],
            "seal": seal.record(),
        }
    write_json(out / "EVAL_SUMMARY.json", summary)
    _cor = corpus(cfg)
    completion = QC.record_seal_completion(_cor["eval_stage"], round_id,
                                           family=_cor["seal_family"])
    summary["seal_completion"] = completion
    write_json(out / "EVAL_SUMMARY.json", summary)
    print(f"  test-split read marked COMPLETED: {completion}")
    return 0


def stage_summarise(cfg: dict, out: Path, stamp: dict, args) -> int:
    """Rows -> per-cell summaries, with the separation from random as a COLUMN."""
    refusal = refuse_existing_summary_rows(out / "summary")
    if refusal:
        print(refusal, file=sys.stderr)
        return 3
    min_n = int(cfg.get("gates", {}).get("min_group_n", 30))
    made = []
    for fname, keys, value in (
            ("faithfulness.csv", ["explainer", "axis", "operator", "kind",
                                  "k_frac"], "value"),
            ("plausibility.csv", ["explainer", "evaluated_set", "k_rule",
                                  "k_frac"], "token_f1"),
            ("binding.csv", ["explainer", "operator", "k_frac"], "changed")):
        p = out / "rows" / fname
        if not p.exists():
            continue
        with open(p, newline="", encoding="utf-8") as fh:
            rows = []
            for r in csv.DictReader(fh):
                d = dict(r)
                d["is_implicit"] = int(float(d.get("is_implicit") or 0))
                v = d.get(value)
                d[value] = None if v in (None, "", "None") else float(v)
                rows.append(d)
        summ = FA.summarise(rows, keys, value_key=value, min_n=min_n)
        for s in summ:
            s["value_column"] = value
        summ = FA.separation_from_random(
            summ, key=tuple(["stratum"] + [k for k in keys if k != "explainer"]))
        append_csv(out / "summary" / f"summary_{fname}", summ, stamp)
        made.append(fname)
    p = out / "rows" / "agreement.csv"
    if p.exists():
        with open(p, newline="", encoding="utf-8") as fh:
            rows = []
            for r in csv.DictReader(fh):
                d = dict(r)
                d["is_implicit"] = int(float(d.get("is_implicit") or 0))
                for k in ("feature_agreement", "rank_agreement", "sign_agreement",
                          "signed_rank_agreement", "top_k_jaccard",
                          "kendall_tau_b", "spearman_rho",
                          "feature_agreement_chance"):
                    v = d.get(k)
                    d[k] = None if v in (None, "", "None", "nan") else float(v)
                rows.append(d)
        for metric in ("feature_agreement", "rank_agreement", "sign_agreement",
                       "signed_rank_agreement", "kendall_tau_b", "top_k_jaccard"):
            summ = FA.summarise(rows, ["pair", "k_frac"], value_key=metric,
                                min_n=min_n)
            for s in summ:
                s["metric"] = metric
            append_csv(out / "summary" / "summary_agreement.csv", summ, stamp)
        made.append("agreement.csv")
    for fname, keys, value, role in (
            ("seed_sensitivity.csv",
             ["explainer", "axis", "operator", "kind", "k_frac", "model_seed"],
             "value", "seed_sensitivity"),
            ("preadapted.csv",
             ["explainer", "axis", "operator", "kind", "k_frac"],
             "value", "preadapted")):
        pth = out / "rows" / fname
        if not pth.exists():
            continue
        with open(pth, newline="", encoding="utf-8") as fh:
            rows = []
            for r in csv.DictReader(fh):
                d = dict(r)
                d["is_implicit"] = int(float(d.get("is_implicit") or 0))
                v = d.get(value)
                d[value] = None if v in (None, "", "None") else float(v)
                rows.append(d)
        summ = FA.summarise(rows, keys, value_key=value, min_n=min_n)
        summ = FA.separation_from_random(
            summ, key=tuple(["stratum"] + [k for k in keys if k != "explainer"]))
        for s_ in summ:
            s_["explore"] = 1
            s_["arm_role"] = role
            s_["value_column"] = value
        append_csv(out / "summary" / f"summary_{fname}", summ, stamp)
        made.append(fname)

    g11 = QC.g11_row_column_completeness(out / "rows")
    print(f"  [{g11.status}] G11: {g11.message}")
    write_json(out / "gates" / "g11_row_columns.json",
               {"provenance": stamp, "result": g11.as_dict()})
    if g11.status != QC.GREEN:
        print("REFUSING to declare the summary complete: a row file has lost a "
              "required column. The values are unrecoverable without "
              "re-running the round.", file=sys.stderr)
        return 3

    print(f"  summarised: {made}")
    print("  READ THE RANDOM-CONTROL ROW FIRST -- it is now a ROW with "
          "is_control = 1, not merely a subtracted column. If the "
          "explainers do not separate from random, every downstream number in "
          "this sweep is NOT-READABLE and the non-separation is the finding "
          "")
    return 0


_SUMMARY_FILES = ("summary_faithfulness.csv", "summary_plausibility.csv",
                  "summary_binding.csv", "summary_agreement.csv",
                  "summary_seed_sensitivity.csv", "summary_preadapted.csv")

_SUMMARY_FILE_CONFIG_GATE: dict[str, str | None] = {
    "summary_seed_sensitivity.csv": "seed_sensitivity",
    "summary_preadapted.csv": "preadapted",
}


def expected_summary_files(cfg: dict) -> list[str]:
    """    Raises (via `qc.arm_is_declared`) on a config that is not a mapping, so the
    caller can report "this is not a config" rather than a silent empty demand.
    """
    unknown = sorted({g for g in _SUMMARY_FILE_CONFIG_GATE.values() if g}
                     - {g for g in QC.G11_FAMILY_CONFIG_GATE.values() if g})
    if unknown:
        raise ValueError(
            f"_SUMMARY_FILE_CONFIG_GATE names section(s) {unknown} that no row "
            f"family gates on. The two tables must key on the SAME sections, or "
            f"a round could owe a summary of an arm it was never asked to run.")
    return [n for n in _SUMMARY_FILES
            if QC.arm_is_declared(cfg, _SUMMARY_FILE_CONFIG_GATE.get(n))]


def refuse_existing_summary_rows(summary_dir: Path) -> str | None:
    """A refusal message if the summarise stage has already written here.

    This became reachable the moment re-running summarise became the obvious way
    to get DONE written. Reads a row count and nothing else; moving a file aside
    is a deliberate decision, not something this driver does.
    """
    present = [(nm, _csv_data_rows(summary_dir / nm)) for nm in _SUMMARY_FILES]
    occupied = [(nm, n) for nm, n in present if n > 0]
    if not occupied:
        return None
    listing = "; ".join(f"{nm} ({n} rows)" for nm, n in occupied)
    return (
        f"REFUSING to start the summarise stage: it has already written into "
        f"{summary_dir} ({listing}). The stage APPENDS and is not resumable, so "
        f"re-running it here would add a SECOND COMPLETE COPY of every summary "
        f"row -- doubling every n while every mean holds still, which is the "
        f" defect in the summary directory and is invisible to G11 (which "
        f"covers rows/, not summary/). To CLOSE the round use `--stage close`, "
        f"which writes DONE without recomputing anything. To genuinely "
        f"re-summarise, move these files aside first: that is a deliberate decision, "
        f"and nothing in this driver deletes from runs/.")


def expected_row_families(cfg: dict) -> list[str]:
    out = QC.expected_g11_families(cfg)
    if cfg.get("stability"):
        out += list(_STABILITY_ROW_FILES)
    if bool((cfg.get("truncation_stratum") or {}).get("enabled")):
        out += list(_TRUNCATION_ROW_FILES)
    return out


def round_completeness(cfg: dict, out: Path) -> tuple[bool, list[dict]]:
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    expected: list[str] = []
    try:
        expected = expected_row_families(cfg)
        cfg_ok, cfg_why = True, (
            f"the config is a mapping and names no near-miss of a row-family "
            f"gate; {len(expected)} row families expected")
    except (TypeError, ValueError) as exc:
        cfg_ok, cfg_why = False, f"{type(exc).__name__}: {exc}"
    add("round_config_is_usable", cfg_ok, cfg_why)

    round_id = "R3"
    if cfg_ok:
        round_id = str((cfg.get("preregistration") or {}).get("round_id")
                       or cfg.get("round") or "R3")

    esum = out / "EVAL_SUMMARY.json"
    if not esum.exists():
        add("eval_summary_present", False, f"{esum} is absent")
    else:
        add("eval_summary_present", True, "present")

    missing, empty, counts = [], [], {}
    for name in expected:
        n = _csv_data_rows(out / "rows" / name)
        counts[name] = n
        if n < 0:
            missing.append(name)
        elif n == 0:
            empty.append(name)
    add("row_families_present", cfg_ok and not missing and not empty,
        f"{len(counts)} expected; missing {missing}; empty {empty}")

    rows_dir = out / "rows"
    present = (sorted(p.name for p in rows_dir.glob("*.csv"))
               if rows_dir.is_dir() else [])
    undemanded = [n for n in present if n not in set(expected)]
    unregistered = [n for n in undemanded if n not in QC.G11_REQUIRED_COLUMNS]
    registered = [n for n in undemanded if n in QC.G11_REQUIRED_COLUMNS]
    add("no_row_family_written_but_undemanded", cfg_ok and not undemanded,
        f"{len(present)} row file(s) on disk; declared-but-undemanded "
        f"{registered} (a gate section this config did not declare -- check the "
        f"spelling); undeclared {unregistered} (no column contract)")

    g11 = QC.g11_row_column_completeness(out / "rows")
    add("g11_row_column_completeness", g11.status == QC.GREEN,
        f"{g11.status}: {g11.detail}")

    if cfg_ok:
        s_expected = expected_summary_files(cfg)
    else:
        s_expected = list(_SUMMARY_FILES)
    s_missing = [nm for nm in s_expected
                 if _csv_data_rows(out / "summary" / nm) <= 0]
    s_exempt = [nm for nm in _SUMMARY_FILES if nm not in set(s_expected)]
    add("summary_files_present", cfg_ok and not s_missing,
        f"{len(_SUMMARY_FILES)} possible; {len(s_expected)} demanded by this "
        f"config (not declared, so not demanded: {s_exempt}); missing or empty "
        f"{s_missing}")

    code_hashes, driver_hashes = set(), set()
    for name in counts:
        p = out / "rows" / name
        if not p.exists():
            continue
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("prov_code_hash"):
                    code_hashes.add(r["prov_code_hash"])
                if r.get("prov_driver_sha256"):
                    driver_hashes.add(r["prov_driver_sha256"])
    add("one_code_hash_across_rows", len(code_hashes) == 1,
        f"code_hash {sorted(code_hashes)}; driver {sorted(driver_hashes)} "
        f"(the driver may legitimately differ --)")

    return all(c["ok"] for c in checks), checks


def stage_close(cfg: dict, out: Path, stamp: dict, args) -> int:
    """    Recomputes NOTHING and costs seconds. It reads the test split marker, the row
    files, the summaries and G11, prints every check, and writes the marker only
    when all of them pass. Refusing is the safe answer and is what it does on
    any doubt.
    """
    ok, checks = round_completeness(cfg, out)
    width = max(len(c["check"]) for c in checks)
    print()
    for c in checks:
        flag = "OK  " if c["ok"] else "FAIL"
        print(f"  [{flag}] {c['check']:<{width}}  {c['detail']}")
    if not ok:
        failed = [c["check"] for c in checks if not c["ok"]]
        print(f"REFUSING to write DONE: {failed} did not pass. A round marked "
              f"DONE is CLOSED -- runs/ is append-only and every stage "
              f"of this driver refuses afterwards -- so a marker written on an "
              f"incomplete round locks that state in. An unclosed round is the "
              f"recoverable failure; a falsely closed one is not.",
              file=sys.stderr)
        return 3
    marker = out / "DONE"
    body = {
        "round": cfg.get("round"),
        "round_id": str((cfg.get("preregistration") or {}).get("round_id")
                        or cfg.get("round") or "R3"),
        "closed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "closed_by": "scripts/explanation_audit.py --stage close",
        "provenance": stamp,
        "checks": checks,
        "note": ("This run is complete; the drivers refuse to write into this "
                 "directory again (move or delete it to repeat the run). "
                 "Reading it is unaffected: "
                 "round.refuse_write_into_closed_round guards WRITES only, so "
                 "the analysis stage may read every file here."),
    }
    marker.write_text(json.dumps(body, indent=2, default=str), encoding="utf-8")
    print("")
    print(f"  DONE written -> {marker}")
    print("  The round is CLOSED. Every stage of this driver, "
          "`python -m absa_xai.qc --json <a path in here>` and "
          "`scripts/classifier_report.py --out <a path in here>` now refuse. READS are "
          "unaffected, so analysis of this round is not obstructed.")
    return 0


STAGES = {"preflight": stage_preflight, "stability": stage_stability,
          "truncation": stage_truncation, "explain": stage_explain,
          "summarise": stage_summarise, "close": stage_close}


def main() -> int:
    ap = argparse.ArgumentParser(description="explanation audit driver (SHAP, LIME, IG, random reference)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--smoke-n", type=int, default=60,
                    help="preflight: validation instances for the operate gates")
    ap.add_argument("--out-dir", default="",
                    help="override the config's out_dir")
    args = ap.parse_args()

    import yaml

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8-sig"))
    _fcfg = cfg.get("faithfulness") or {}
    if "k_fractions" in _fcfg:
        _g7d = QC.g7d_declared_schedule_matches_corpus(
            corpus(cfg)["split_prefix"], _fcfg["k_fractions"])
        print(f"  [{_g7d.status}] {_g7d.gate}  {_g7d.message}")
        if _g7d.status == QC.RED:
            print("REFUSING: G7d is RED. See the message above.", file=sys.stderr)
            return 2

    out = ROOT / str(args.out_dir or cfg["out_dir"])
    R.refuse_results_main(out, cfg)
    R.refuse_write_into_closed_round(out, "explanation-audit output")
    out.mkdir(parents=True, exist_ok=True)
    stamp = build_stamp(cfg)
    t0 = time.time()
    rc = STAGES[args.stage](cfg, out, stamp, args)
    print(f"\n  stage {args.stage}: rc={rc}, {(time.time()-t0)/60:.1f} min")
    return rc


if __name__ == "__main__":
    sys.exit(main())
