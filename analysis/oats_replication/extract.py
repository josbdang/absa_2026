"""CLUSTER-ID DTYPE: review_id MUST be cast to `str` before it is handed to
`absa_xai.metrics.cluster_bootstrap_statistic` -- see analysis/generalisation/extract.py's
module docstring for the reproducibility finding this turn made. Every loader
below returns review_id as `str`.
"""
import os
import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
ROWS = os.path.join(ROOT, "runs", "oats_replication", "faithfulness", "rows")
EVALUATED_SET_PRIMARY = "all_words"
K_RULE_PRIMARY = "gold_length"


def load_test_lookup():
    path = os.path.join(ROOT, "data", "processed", "oats_test.csv")
    df = pd.read_csv(path, usecols=["instance_id", "review_id", "is_implicit_aspect"],
                     dtype={"review_id": str})
    assert df.instance_id.is_unique
    return df


def load_val_lookup():
    path = os.path.join(ROOT, "data", "processed", "oats_val.csv")
    df = pd.read_csv(path, dtype={"review_id": str})
    return df


def load_faithfulness_aopc():
    usecols = ["instance_id", "explainer", "operator", "axis", "kind", "value", "is_implicit"]
    chunks = []
    for chunk in pd.read_csv(os.path.join(ROWS, "faithfulness.csv"), usecols=usecols, chunksize=300000):
        chunks.append(chunk[(chunk.operator == "mask") & (chunk.axis == "comprehensiveness") &
                            (chunk.kind == "aopc")].copy())
    return pd.concat(chunks, ignore_index=True)


def load_plausibility_primary():
    usecols = ["instance_id", "explainer", "evaluated_set", "k_rule", "auprc", "token_f1",
              "n_gold", "n_words", "has_gold_annotation", "is_implicit"]
    chunks = []
    for chunk in pd.read_csv(os.path.join(ROWS, "plausibility.csv"), usecols=usecols, chunksize=300000):
        sub = chunk[(chunk.evaluated_set == EVALUATED_SET_PRIMARY) &
                    (chunk.k_rule == K_RULE_PRIMARY)].copy()
        chunks.append(sub)
    return pd.concat(chunks, ignore_index=True)
