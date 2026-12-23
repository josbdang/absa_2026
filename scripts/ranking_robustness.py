"""    What crosses the model boundary here is ORDER ONLY:
      (i)   the ordinal ranking of {shap, lime, ig, random} WITHIN each model;
      (ii)  the SIGN and rank-biserial of each within-model pairwise Wilcoxon;
      (iii) a per-instance Kendall tau-b between two models' OWN within-instance
            orderings of the three explainers.
    All three are order statistics computed inside one model. Rule 6b forbids
    comparing AOPC values across models; it does not forbid asking whether two
    models order the same explainers the same way, and the paper must say
    precisely that in one sentence.

    `refuse_cross_model_value_columns()` runs before anything is written and
    raises if a cross-model table has acquired a column that carries a VALUE
    rather than an order. That is the difference between a rule and a promise.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from absa_xai import metrics as ME
from absa_xai import provenance
from absa_xai import qc as QC
from absa_xai import round as R
from absa_xai.dataset import load_split
from absa_xai.seal import SealGuard

import explanation_audit as D3

DONE_MARKER = "DONE_R5_Q2"
ROW_FILES = (("agreement", "q2_agreement.csv"),
             ("plausibility", "q2_plausibility.csv"),
             ("binding", "q2_binding.csv"),
             ("faithfulness", "q2_faithfulness.csv"))
assert ROW_FILES[-1][0] == D3.RESUME_KEY_FAMILY, (
    "the resume key must be written LAST, exactly as in the explanation audit")

AXIS = "comprehensiveness"
OPERATOR = "mask"
CONTROL = "random"


def stratified_sample(instances, n: int, seed: int, min_implicit: int):
    """    The SAME instances go to every model -- the whole arm is paired per instance,
    and a model scored on a different sample would turn a ranking comparison into
    a sample comparison without anything saying so.
    """
    if n <= 0 or n >= len(instances):
        return list(instances)
    expl = sorted([i for i in instances if not i.is_implicit_aspect],
                  key=lambda i: i.instance_id)
    impl = sorted([i for i in instances if i.is_implicit_aspect],
                  key=lambda i: i.instance_id)
    share_impl = len(impl) / max(len(instances), 1)
    n_impl = max(min_implicit, int(round(share_impl * n)))
    n_impl = min(n_impl, len(impl))
    n_expl = min(n - n_impl, len(expl))
    rng = np.random.default_rng(int(seed))
    pick_e = sorted(rng.choice(len(expl), n_expl, replace=False).tolist())
    pick_i = sorted(rng.choice(len(impl), n_impl, replace=False).tolist())
    out = [expl[k] for k in pick_e] + [impl[k] for k in pick_i]
    return sorted(out, key=lambda i: i.instance_id)


def aopc_by_instance(rows_path: Path, model: str) -> dict[str, dict[str, float]]:
    """{instance_id: {explainer: AOPC}} for ONE model, from its own rows.
    """
    out: dict[str, dict[str, float]] = {}
    if not rows_path.exists():
        return out
    with open(rows_path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("model") != model:
                continue
            if r.get("axis") != AXIS or r.get("operator") != OPERATOR:
                continue
            if r.get("kind") != "aopc":
                continue
            v = r.get("value")
            if v in (None, ""):
                continue
            x = float(v)
            if not np.isfinite(x):
                raise SystemExit(
                    f"REFUSING: {rows_path.name} carries a non-finite AOPC "
                    f"({v!r}) for instance {r.get('instance_id')!r} / explainer "
                    f"{r.get('explainer')!r} under model {model}. This arm "
                    f"reports an ORDER obtained by sorting means; a NaN makes "
                    f"that order arbitrary without changing how the output "
                    f"looks.")
            out.setdefault(r["instance_id"], {})[r["explainer"]] = x
    return out


def within_model_readout(per_inst: dict[str, dict[str, float]],
                         model: str, clusters: dict[str, str],
                         explainers: list[str], boot_seed: int,
                         n_resamples: int) -> list[dict[str, Any]]:
    """Ranking + pairwise Wilcoxon, ALL INSIDE ONE MODEL.
    """
    stray = sorted(set(per_inst) - set(clusters))
    if stray:
        raise SystemExit(
            f"REFUSING the {model} read-out: the rows file holds "
            f"{len(stray)} instance(s) that are not in this run's sample "
            f"(e.g. {stray[:3]}). That means two different draws are pooled in "
            f"one output directory -- a resume with a changed `--smoke run` or a "
            f"changed `sample.n`. Every mean, Wilcoxon and clustered bootstrap "
            f"below would silently mix them. Use a fresh output directory.")
    ids = sorted(i for i, d in per_inst.items()
                 if all(e in d for e in explainers))
    rows: list[dict[str, Any]] = []
    means = {e: float(np.mean([per_inst[i][e] for i in ids])) for e in explainers}
    order = sorted(explainers, key=lambda e: -means[e])
    for rank, e in enumerate(order, 1):
        rows.append({"kind": "within_model_rank", "model": model,
                     "explainer": e, "rank": rank,
                     "mean_aopc_within_model": means[e],
                     "n_instances": len(ids),
                     "n_reviews": len({clusters[i] for i in ids})})
    for a in explainers:
        for b in explainers:
            if a >= b:
                continue
            x = np.array([per_inst[i][a] for i in ids])
            y = np.array([per_inst[i][b] for i in ids])
            w = ME.wilcoxon(x, y, alternative="two-sided")
            rb = float(w["rank_biserial"])
            rows.append({"kind": "within_model_pair", "model": model,
                         "explainer_a": a, "explainer_b": b,
                         "sign": int(np.sign(rb)) if rb == rb else 0,
                         "rank_biserial": w["rank_biserial"],
                         "p_value": w["p_value"], "n_nonzero": w["n_nonzero"],
                         "n_instances": len(ids)})
    if CONTROL in explainers:
        for e in explainers:
            if e == CONTROL:
                continue
            d = [per_inst[i][e] - per_inst[i][CONTROL] for i in ids]
            ci = ME.cluster_bootstrap_statistic(
                [clusters[i] for i in ids],
                lambda idx, _d=np.array(d): float(np.mean(_d[idx])),
                n_resamples=n_resamples, seed=boot_seed)
            rows.append({"kind": "within_model_vs_control", "model": model,
                         "explainer": e, "mean_minus_random": float(np.mean(d)),
                         "ci95_lo": ci["lo"], "ci95_hi": ci["hi"],
                         "separates": int(ci["lo"] > 0),
                         "n_instances": len(ids),
                         "n_reviews": len({clusters[i] for i in ids})})
    return rows


def cross_model_readout(per_model: dict[str, dict[str, dict[str, float]]],
                        explainers: list[str],
                        champion: str) -> list[dict[str, Any]]:
    """ORDER ONLY. No AOPC value crosses a model boundary here.
    """
    from scipy import stats

    models = sorted(per_model)
    if champion not in per_model:
        raise SystemExit(
            f"REFUSING the cross-model read-out: the champion {champion!r} "
            f"produced no AOPC rows, so `matches_champion_ranking` would have "
            f"nothing to match. Models with rows: {models}.")
    rows: list[dict[str, Any]] = []
    orders = {}
    for m in models:
        pi = per_model[m]
        ids = sorted(i for i, d in pi.items() if all(e in d for e in explainers))
        means = {e: float(np.mean([pi[i][e] for i in ids])) for e in explainers}
        orders[m] = tuple(sorted(explainers, key=lambda e: -means[e]))
    for m in models:
        rows.append({"kind": "model_ranking", "model": m,
                     "ranking_high_to_low": ">".join(orders[m]),
                     "champion_model": champion,
                     "matches_champion_ranking":
                         int(orders[m] == orders[champion])})
    rows.append({"kind": "ranking_agreement",
                 "n_models": len(models),
                 "all_models_agree": int(len(set(orders.values())) == 1),
                 "distinct_rankings": len(set(orders.values())),
                 "rankings": " | ".join(sorted({">".join(o) for o in orders.values()}))})
    real = [e for e in explainers if e != CONTROL]
    for a_i, a in enumerate(models):
        for b in models[a_i + 1:]:
            common = sorted(set(per_model[a]) & set(per_model[b]))
            taus = []
            for i in common:
                da, db = per_model[a][i], per_model[b][i]
                if not all(e in da and e in db for e in real):
                    continue
                ra = stats.rankdata([da[e] for e in real])
                rb = stats.rankdata([db[e] for e in real])
                t = stats.kendalltau(ra, rb).statistic
                if t == t:
                    taus.append(float(t))
            rows.append({"kind": "cross_model_instance_tau",
                         "model_a": a, "model_b": b,
                         "mean_kendall_tau_b": float(np.mean(taus)) if taus else None,
                         "share_tau_eq_1": (float(np.mean([np.isclose(t, 1.0, atol=1e-9) for t in taus]))
                                            if taus else None),
                         "n_instances": len(taus),
                         "explainers_ordered": ",".join(real),
                         "note": ("ORDER ONLY -- no AOPC value crosses the model "
                                  "boundary")})
    return rows


FORBIDDEN_CROSS_MODEL_SUBSTRINGS = ("aopc_diff", "delta_aopc", "aopc_a", "aopc_b",
                                    "mean_aopc_a", "mean_aopc_b", "aopc_ratio")


def refuse_cross_model_value_columns(rows: list[dict[str, Any]]) -> None:
    """    The cross-model table may carry ranks, signs, taus and counts. It may NOT
    carry a column that is an AOPC value, a difference of two models' AOPC, or a
    ratio of them. Checked before anything is written, because the prohibition is
    easy to state and easy to violate by adding one convenient column later.
    """
    bad = set()
    for r in rows:
        for k in r:
            kl = k.lower()
            if any(s in kl for s in FORBIDDEN_CROSS_MODEL_SUBSTRINGS):
                bad.add(k)
            if "aopc" in kl and r.get("kind", "").startswith("cross_model"):
                bad.add(k)
    if bad:
        raise SystemExit(
            f"REFUSING to write the cross-model table: column(s) {sorted(bad)} "
            f"carry an AOPC VALUE across a model boundary. Raw AOPC is "
            f"model-sensitive, so that comparison is forbidden. This arm compares ORDERS. If a value comparison is "
            f"genuinely wanted it needs NAOPC, which is not implemented."
            f"")


def main() -> int:
    ap = argparse.ArgumentParser(description="explainer ordering on further checkpoints")
    ap.add_argument("--config",
                    default=str(ROOT / "absa_xai" / "config" / "ranking_robustness.yaml"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--pilot", type=int, default=0,
                    help="score only the first N instances, write into "
                         "runs_smoke/, and print a measured cost projection. "
                         "Run this first to measure the cost of a full run.")
    ap.add_argument("--bootstrap-seed", type=int, default=20260908)
    ap.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8-sig"))

    out = Path(args.out_dir) if args.out_dir else (
        ROOT / ("runs_smoke/ranking_robustness_smoke" if args.pilot else cfg["out_dir"]))
    if (out / DONE_MARKER).exists():
        print(f"REFUSING: {out} is closed ({DONE_MARKER} exists).")
        return 2
    if not args.pilot:
        R.refuse_results_main(out, cfg)
    out.mkdir(parents=True, exist_ok=True)

    for g in (QC.g0_data_integrity(), QC.g1_no_leakage(),
              QC.g2_test_seal("ranking_robustness"), QC.g4_provenance()):
        print(f"  [{g.status}] {g.gate}: {g.message[:110]}")
        if g.status != QC.GREEN:
            print("REFUSING TO START: a QC gate is red.")
            return 3

    split_name = str(cfg["sample"]["split"])
    if split_name != "val":
        print(f"REFUSING: this arm runs on VALIDATION. The config says "
              f"{split_name!r}. A ranking-robustness check needs no data "
              f"and the generalisation runs's one EduRABSA opening is spent on the LLM test run.")
        return 4

    models = list(cfg["models"])
    encs = {(m["encoding"], int(m["max_length"])) for m in models}
    if len(encs) != 1:
        print(f"REFUSING: the models differ in (encoding, max_length) {encs}. "
              f"Architecture must be the only thing that moves.")
        return 5
    enc, mlen = next(iter(encs))
    load_cfg = dict(cfg, champion={"encoding": enc, "max_length": mlen})

    champions = [str(m["name"]) for m in models
                 if str(m.get("role") or "") == "champion"]
    if len(champions) != 1:
        print(f"REFUSING: exactly one model must carry `role: champion`; the "
              f"config names {champions}. `matches_champion_ranking` has no "
              f"meaning without it, and picking one by sort order produces a "
              f"column whose name lies.")
        return 8
    champion = champions[0]

    explainers = list(cfg["explainers"])
    if CONTROL not in explainers:
        print("REFUSING: the random-attribution control is mandatory "
              "")
        return 6

    stamp = provenance.stamp(cfg, seed=int(cfg.get("explainer_seed", 42)))
    cfg_hash = provenance.config_hash(cfg)

    with SealGuard():
        inst = load_split(ROOT / "data" / "processed" / "val.csv")
        sample = stratified_sample(inst, int(cfg["sample"]["n"]),
                                   int(cfg["sample"]["sample_seed"]),
                                   int(cfg["sample"].get("min_implicit", 0)))
        if args.pilot:
            sample = sample[:args.pilot]
        clusters = {i.instance_id: i.review_id for i in sample}
        n_impl = sum(1 for i in sample if i.is_implicit_aspect)
        print(f"  sample: {len(sample)} validation instances "
              f"({len(sample) - n_impl} explicit / {n_impl} implicit), "
              f"{len(set(clusters.values()))} reviews")

        fcfg = dict(cfg["faithfulness"])
        file_done = {k: D3.done_pairs(out / "rows" / f, ("instance_id", "model"))
                     for k, f in ROW_FILES}
        t0 = time.time()
        for m in models:
            name = str(m["name"])
            ck = ROOT / str(m["checkpoint"])
            if not (ck / "config.json").exists():
                print(f"REFUSING: no checkpoint at {ck}")
                return 7
            print(f"\n  === {name} ({m.get('role')}) ===")
            clf = D3.load_checkpoint_clf(load_cfg, ck)
            for n, it in enumerate(sample, 1):
                key = (it.instance_id, name)
                if all(key in file_done[k] for k, _ in ROW_FILES):
                    continue
                attrs = D3.explain_all(clf, it, cfg,
                                       int(cfg.get("explainer_seed", 42)))
                scored = D3.FA.score_instance(clf, it, attrs, fcfg)
                D3.append_instance_rows(
                    out / "rows", ROW_FILES, file_done, scored,
                    {"model": name, "model_role": str(m.get("role") or ""),
                     "split": "val", "explore": 1,
                     "stratum": "implicit" if it.is_implicit_aspect else "explicit"},
                    stamp, key)
                if n % 50 == 0 or n == len(sample):
                    el = time.time() - t0
                    print(f"    {n}/{len(sample)}  {el/60:.1f} min elapsed "
                          f"({el/max(n,1):.2f} s/instance)")
            del clf
            D3._free_cuda()
        elapsed = time.time() - t0

    rows_path = out / "rows" / dict(ROW_FILES)["faithfulness"]
    per_model = {str(m["name"]): aopc_by_instance(rows_path, str(m["name"]))
                 for m in models}
    within: list[dict[str, Any]] = []
    for name, pi in per_model.items():
        if not pi:
            print(f"  WARNING: no AOPC rows for {name}")
            continue
        within += within_model_readout(pi, name, clusters, explainers,
                                       args.bootstrap_seed,
                                       args.bootstrap_resamples)
    cross = cross_model_readout({k: v for k, v in per_model.items() if v},
                                explainers, champion)
    refuse_cross_model_value_columns(cross)
    readout = out / "readout"
    readout.mkdir(parents=True, exist_ok=True)
    (readout / "READ_THIS_FIRST.txt").write_text(
        "q2_within_model.csv carries mean_aopc_within_model, a WITHIN-model\n"
        "quantity. Differencing it across two `model` rows is forbidden: raw\n"
        "AOPC is model-sensitive (Edin et al. 2025).\n"
        "What this arm compares across models is ORDER, in q2_cross_model.csv.\n"
        "Both files are rewritten in full on every invocation.\n",
        encoding="utf-8", newline="\n")
    D3.write_csv_fresh(readout / "q2_within_model.csv", within, stamp)
    D3.write_csv_fresh(readout / "q2_cross_model.csv", cross, stamp)

    provenance.write_env(out, cfg, extra={
        "harness_sha256": {
            rel: provenance.sha256_file(ROOT / rel)
            for rel in ("scripts/ranking_robustness.py", "scripts/explanation_audit.py",
                        "absa_xai/config/ranking_robustness.yaml")
            if (ROOT / rel).exists()},
        "round_is_for": ("Q2: does the explainer RANKING survive a change of "
                         "architecture? Measured on validation, read out as a "
                         "ranking of rankings."),
        "round_is_not_evidence_of": [
            "any comparison of AOPC VALUES across models",
            "any claim that one architecture is more explainable than another",
            "anything about the test split",
        ],
        "elapsed_seconds": elapsed,
        "gpu_hours_measured": elapsed / 3600.0,
        "config_hash": cfg_hash,
    })

    print("\n================ Q2 ================")
    for r in cross:
        if r["kind"] == "model_ranking":
            print(f"  {r['model']:46s} {r['ranking_high_to_low']}")
    for r in cross:
        if r["kind"] == "ranking_agreement":
            print(f"  all models agree: {bool(r['all_models_agree'])} "
                  f"({r['distinct_rankings']} distinct ranking(s))")
        if r["kind"] == "cross_model_instance_tau":
            print(f"  tau_b {r['model_a'][:22]} vs {r['model_b'][:22]}: "
                  f"{r['mean_kendall_tau_b']}")
    print(f"  measured cost: {elapsed/3600:.3f} GPU-h for {len(models)} model(s) "
          f"x {len(sample)} instances")
    if args.pilot:
        full = int(cfg["sample"]["n"])
        print(f"  PROJECTION to n={full}: "
              f"{elapsed/3600 * full/max(len(sample),1):.2f} GPU-h. "
              f"This is a SMOKE RUN: runs_smoke/, no number here is citable.")
        print(f"  the projection is CONSERVATIVE: `elapsed` includes "
              f"{len(models)} checkpoint load(s), which the full arm pays once "
              f"each and not per instance, and it is scaled linearly in n.")
        print(f"  the smoke run's {len(sample)} instances are NOT stratified: "
              f"`--smoke run` truncates the stratified draw, which is sorted by "
              f"instance_id, so the implicit share here "
              f"({n_impl}/{len(sample)}) is an accident of the first ids. That "
              f"is fine for a COST projection and is evidence of nothing else.")
        return 0

    (out / DONE_MARKER).write_text(
        f"closed {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n"
        f"config_hash {cfg_hash}\ncode_hash {provenance.code_hash()}\n"
        f"models {len(models)}  instances {len(sample)}  split val\n"
        f"EXPLORE -- robustness appendix to C1; no confirmatory contrast.\n"
        f"NOT CITABLE until independent code review on scripts/ranking_robustness.py lands.\n",
        encoding="utf-8", newline="\n")
    print(f"\nwrote {DONE_MARKER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
