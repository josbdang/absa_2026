import os
import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
Q2_ROWS = os.path.join(ROOT, "runs", "generalisation", "ranking_robustness", "rows")
A2_PREDS = os.path.join(ROOT, "runs", "generalisation", "training_composition", "testeval", "preds")
W6_DIR = os.path.join(ROOT, "runs", "generalisation", "prompted_llm_test")
R1_PREDS = os.path.join(ROOT, "runs", "classifier_benchmark", "evaluation", "preds")
LABEL2ID = {"Pos": 0, "Neg": 1, "Neu": 2}


def load_val_lookup():
    path = os.path.join(ROOT, "data", "processed", "val.csv")
    df = pd.read_csv(path, usecols=["instance_id", "review_id", "is_implicit_aspect"],
                     dtype={"review_id": str})
    assert df.instance_id.is_unique
    return df


def load_q2_faithfulness():
    usecols = ["instance_id", "explainer", "operator", "axis", "kind", "k_frac", "value",
               "is_implicit", "stratum", "model", "prov_config_hash", "prov_code_hash",
               "prov_seed", "prov_timestamp_utc"]
    chunks = []
    for chunk in pd.read_csv(os.path.join(Q2_ROWS, "q2_faithfulness.csv"), usecols=usecols,
                             chunksize=300000):
        chunks.append(chunk[(chunk.operator == "mask") &
                            (chunk.kind.isin(["aopc", "hard"]))].copy())
    return pd.concat(chunks, ignore_index=True)


def load_q2_binding():
    usecols = ["instance_id", "explainer", "operator", "k_frac", "n_maskable", "changed",
               "k_ge_n_maskable", "no_candidates", "is_implicit", "stratum", "model",
               "prov_config_hash", "prov_code_hash", "prov_seed"]
    return pd.read_csv(os.path.join(Q2_ROWS, "q2_binding.csv"), usecols=usecols)


def load_a2_preds(condition, seed):
    path = os.path.join(A2_PREDS, f"{condition}_seed{seed}.csv")
    df = pd.read_csv(path, dtype={"review_id": str})
    return df


def load_w6_preds(arm):
    path = os.path.join(W6_DIR, f"preds_{arm}.csv")
    df = pd.read_csv(path, dtype={"review_id": str})
    return df


def load_r1_champion_preds(seed):
    path = os.path.join(R1_PREDS, f"deberta-v3-base_wce_text_pair_seed{seed}.csv")
    df = pd.read_csv(path, dtype={"review_id": str})
    return df


def load_r3_plausibility_dedup():
    """runs/explanation_audit/rows/plausibility.csv, PRIMARY evaluated_set
    ('all_words') / k_rule ('gold_length'), deduplicated to one row per
    instance_id (M1/table 52 needs n_gold, n_words, is_implicit only -- these
    are constant across explainer/k_rule/k_frac rows within one instance, and
    the code checks that assumption rather than assuming it)."""
    path = os.path.join(ROOT, "runs", "explanation_audit", "rows", "plausibility.csv")
    usecols = ["instance_id", "explainer", "evaluated_set", "k_rule", "n_gold", "n_words",
              "is_implicit", "prov_config_hash", "prov_code_hash"]
    chunks = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=300000):
        sub = chunk[(chunk.evaluated_set == "all_words") & (chunk.k_rule == "gold_length")].copy()
        chunks.append(sub)
    df = pd.concat(chunks, ignore_index=True)
    dedup = df.drop_duplicates(subset=["instance_id"]).reset_index(drop=True)
    check = df.groupby("instance_id")[["n_gold", "n_words", "is_implicit"]].nunique()
    n_inconsistent = int((check > 1).any(axis=1).sum())
    return dedup, n_inconsistent, len(df)
