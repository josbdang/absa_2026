"""
Absolute (not vs-random-difference) token-F1 plausibility levels, per stratum
and explainer -- the review's wording condition on P12: report the raw levels
beside the P1/P1i differences so "explainers separate from random" is not
misread as "the explanations are plausible in an absolute sense".

READ-ONLY over runs/. Writes analysis/tables/28b_absolute_levels.csv.
"""
import os
import sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import manifest

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
ROWS = os.path.join(ROOT, "runs", "explanation_audit", "rows")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "analysis", "tables")
os.makedirs(OUT, exist_ok=True)

usecols = ["instance_id", "explainer", "evaluated_set", "k_rule", "token_f1", "has_gold", "stratum"]
chunks = []
for chunk in pd.read_csv(os.path.join(ROWS, "plausibility.csv"), usecols=usecols, chunksize=300000):
    chunks.append(chunk[(chunk.evaluated_set == "all_words") & (chunk.k_rule == "gold_length")])
plaus = pd.concat(chunks, ignore_index=True)
locatable = plaus[plaus.has_gold == 1]

summary = locatable.groupby(["stratum", "explainer"]).token_f1.agg(["mean", "std", "count"]).reset_index()
summary = summary.rename(columns={"mean": "token_f1_mean", "std": "token_f1_sd", "count": "n_instances"})
summary["note"] = ("Absolute token-F1 at gold length, evaluated_set=all_words, has_gold(locatable)==1. NOT a "
                    "vs-random difference (see P1/P1i in tables 28/29 for that). Review wording condition: a "
                    "best-case ~0.29 token-F1 against a human opinion span is not 'plausibility' in a sense an "
                    "educator would recognise -- the defensible claim is that all three explainers exceed their "
                    "own random control on both strata, not that they are plausible in absolute terms.")
summary.to_csv(os.path.join(OUT, "28b_absolute_levels.csv"), index=False)
manifest.record("28b_absolute_levels.csv")
print(summary)
