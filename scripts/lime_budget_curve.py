"""WHAT IT IS *NOT*
    A SMOKE RUN. No number it produces may enter the manuscript, analysis/tables/ or
    a figure. It samples VALIDATION only; the test split is guarded by
    `absa_xai.seal`, which raises on any attempt to open it.

    It is also not a independent code review-cleared instrument: this file was written by
    `research` and has not been independently read. Its numbers are provisional
    in exactly the way task 0.8's were, and the recommendation it supports says
    so.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa_xai import explain as EX
from absa_xai import metrics as M
from absa_xai import provenance
from absa_xai.dataset import load_split
from absa_xai.seal import SealGuard


def load_model(path: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, torch_dtype=torch.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(dev).eval(), tok, dev


def main() -> int:
    ap = argparse.ArgumentParser(description="LIME sample-budget curve on validation instances")
    ap.add_argument("--checkpoint", required=True,
                    help="the explanation audit champion checkpoint -- the probe must measure "
                         "the model the explanation audit will actually explain, not a proxy")
    ap.add_argument("--out", default="runs_smoke/lime_budget")
    ap.add_argument("--budgets", default="1000,2000,4000,8000")
    ap.add_argument("--seeds", default="20260901,20260902,20260903")
    ap.add_argument("--n-instances", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--k-fractions", default="0.05,0.10,0.20,0.50")
    args = ap.parse_args()

    budgets = [int(b) for b in args.budgets.split(",") if b]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    fracs = [float(f) for f in args.k_fractions.split(",") if f]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("LIME BUDGET PROBE (SMOKE RUN -- no number here may enter the manuscript)")
    print("FOR: How much of LIME's disagreement is its own seed noise,")
    print("      as a function of num_samples, and what does each budget cost?")
    print("NOT:  evidence about explanation quality or about any explainer being")
    print("      better than any other. VALIDATION only; the test split is guarded.")
    print("=" * 78)

    with SealGuard():
        val = load_split(ROOT / "data" / "processed" / "val.csv")
        explicit = [i for i in val if not i.is_implicit_aspect]
        order = sorted(explicit, key=lambda i: (len(i.text.split()), i.instance_id))
        step = max(1, len(order) // args.n_instances)
        sample = order[::step][:args.n_instances]
        print(f"  {len(sample)} explicit validation instances, "
              f"{min(len(i.text.split()) for i in sample)}-"
              f"{max(len(i.text.split()) for i in sample)} words")

        model, tok, dev = load_model(args.checkpoint)
        clf = EX.AspectClassifier(model, tok, max_length=args.max_length,
                                  batch_size=args.batch_size, device=dev)

        EX.explain_instance(clf, sample[0], "lime", seed=1,
                            cfg={"num_samples": 200})

        rows, cost_rows = [], []
        for B in budgets:
            per_inst_s = []
            for inst in sample:
                attrs = {}
                for sd in seeds:
                    t0 = time.perf_counter()
                    a = EX.explain_instance(clf, inst, "lime", seed=sd,
                                            cfg={"num_samples": B,
                                                 "kernel_width": 25,
                                                 "distance_metric": "cosine"})
                    per_inst_s.append(time.perf_counter() - t0)
                    attrs[sd] = a
                n = attrs[seeds[0]].n_words
                cand = list(range(n))
                for a_i in range(len(seeds)):
                    for b_i in range(a_i + 1, len(seeds)):
                        x = attrs[seeds[a_i]].array()
                        y = attrs[seeds[b_i]].array()
                        row = {"instance_id": inst.instance_id, "num_samples": B,
                               "seed_a": seeds[a_i], "seed_b": seeds[b_i],
                               "n_words": n,
                               "spearman": M.spearman(x, y),
                               "kendall_tau_b": M.kendall_tau(x, y),
                               "surrogate_r2_a":
                                   attrs[seeds[a_i]].meta.get("surrogate_r2"),
                               "top5_jaccard": M.top_k_jaccard(
                                   EX.top_k(x, 5, cand), EX.top_k(y, 5, cand))}
                        for f in fracs:
                            k = min(max(1, int(round(f * n))), n)
                            row[f"jaccard_k{f:g}"] = M.top_k_jaccard(
                                EX.top_k(x, k, cand), EX.top_k(y, k, cand))
                        rows.append(row)
            cost_rows.append({"num_samples": B,
                              "mean_s_per_call": float(np.mean(per_inst_s)),
                              "median_s_per_call": float(np.median(per_inst_s)),
                              "n_calls": len(per_inst_s)})
            done = [r for r in rows if r["num_samples"] == B]
            print(f"  B={B:>5}  spearman {np.nanmean([r['spearman'] for r in done]):.3f}"
                  f"  top5-jaccard {np.nanmean([r['top5_jaccard'] for r in done]):.3f}"
                  f"  {cost_rows[-1]['mean_s_per_call']:.2f} s/call")

    stamp = provenance.stamp({"probe": "lime_budget", "budgets": budgets,
                              "seeds": seeds, "n": len(sample)}, seed=seeds[0])
    summary = []
    for B in budgets:
        sel = [r for r in rows if r["num_samples"] == B]
        c = next(c for c in cost_rows if c["num_samples"] == B)
        s = {"num_samples": B, "n_pairs": len(sel),
             "spearman_mean": float(np.nanmean([r["spearman"] for r in sel])),
             "spearman_sd": float(np.nanstd([r["spearman"] for r in sel], ddof=1)),
             "kendall_mean": float(np.nanmean([r["kendall_tau_b"] for r in sel])),
             "top5_jaccard_mean": float(np.nanmean([r["top5_jaccard"] for r in sel])),
             "surrogate_r2_mean":
                 float(np.nanmean([r["surrogate_r2_a"] for r in sel])),
             "s_per_call": c["mean_s_per_call"]}
        for f in fracs:
            s[f"jaccard_k{f:g}_mean"] = float(
                np.nanmean([r[f"jaccard_k{f:g}"] for r in sel]))
        s["r3_lime_hours_9624"] = c["mean_s_per_call"] * 9624 / 3600.0
        s["r3_stability_extra_hours_1000x2"] = c["mean_s_per_call"] * 2000 / 3600.0
        summary.append(s)

    import csv

    with open(out / "lime_budget_rows.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "lime_budget_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (out / "SUMMARY.json").write_text(json.dumps({
        "provenance": stamp, "is_pilot": True,
        "job6_status": "PENDING -- scripts/lime_budget_curve.py has not been "
                       "independently read; its numbers are provisional",
        "checkpoint": args.checkpoint, "max_length": args.max_length,
        "n_instances": len(sample), "budgets": budgets, "seeds": seeds,
        "what_this_is_for": "the LIME budget decision, with a "
                            "measurement rather than an assertion",
        "what_this_is_not": "evidence about explanation quality; no number here "
                            "may enter the manuscript",
        "test_split_used_for_sampling_or_explanation": False,
        "summary": summary, "cost": cost_rows,
    }, indent=2), encoding="utf-8")
    print(f"\n  -> {out}")
    print("  SMOKE RUN. Provisional until independent code review reads this script.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
