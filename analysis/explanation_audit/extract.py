import os
import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
ROWS = os.path.join(ROOT, "runs", "explanation_audit", "rows")

EVALUATED_SET_PRIMARY = "all_words"
K_RULE_PRIMARY = "gold_length"


def load_lookup(split):
    path = os.path.join(ROOT, "data", "processed", f"{split}.csv")
    df = pd.read_csv(path, usecols=["instance_id", "review_id", "is_implicit_aspect", "category"])
    assert df.instance_id.is_unique, f"{path}: instance_id not unique"
    return df


def join_verify(family, path, lookup_df, id_col="instance_id"):
    ids = pd.read_csv(path, usecols=[id_col])
    uniq = ids[id_col].unique()
    matched = pd.Index(uniq).isin(lookup_df.instance_id)
    return dict(family=family, n_rows=len(ids), n_unique_instances=len(uniq),
                n_matched=int(matched.sum()), n_unmatched=int((~matched).sum()),
                expected_n=len(lookup_df))


def cluster_sizes(lookup_df):
    rows = []
    for strat_name, code in [("explicit", 0), ("implicit", 1)]:
        sub = lookup_df[lookup_df.is_implicit_aspect == code]
        g = sub.groupby("review_id").size()
        rows.append(dict(stratum=strat_name, n_instances=len(sub),
                          n_reviews=g.shape[0], mean_cluster_size=float(g.mean())))
    return pd.DataFrame(rows)


def load_faith_aopc(id2rev, id2impl):
    usecols = ["instance_id", "explainer", "operator", "axis", "kind", "value",
               "is_implicit", "stratum", "value_draw_sd", "n_draws"]
    chunks = []
    for chunk in pd.read_csv(os.path.join(ROWS, "faithfulness.csv"), usecols=usecols, chunksize=300000):
        chunks.append(chunk[chunk.kind.isin(["aopc", "soft"])].copy())
    faith = pd.concat(chunks, ignore_index=True)
    faith["review_id"] = faith.instance_id.map(id2rev)
    mismatch = int((faith["is_implicit"] != faith.instance_id.map(id2impl)).sum())
    assert mismatch == 0, f"faithfulness.csv is_implicit disagrees with test.csv on {mismatch} rows"
    return faith


def load_plaus_gold(id2rev):
    """plausibility.csv, filtered to the PRIMARY evaluated_set/k_rule. The
    'evaluated_set' and 'k_rule' columns are KEPT (not dropped) so every
    downstream table can stamp which parameter selected the rows."""
    usecols = ["instance_id", "explainer", "evaluated_set", "k_rule", "token_f1", "iou_f1", "auprc",
               "n_gold", "n_gold_in_set", "has_gold", "has_gold_annotation",
               "gold_annotated_not_locatable", "is_implicit", "stratum"]
    chunks = []
    for chunk in pd.read_csv(os.path.join(ROWS, "plausibility.csv"), usecols=usecols, chunksize=300000):
        sub = chunk[(chunk.evaluated_set == EVALUATED_SET_PRIMARY) & (chunk.k_rule == K_RULE_PRIMARY)].copy()
        chunks.append(sub)
    plaus = pd.concat(chunks, ignore_index=True)
    plaus["review_id"] = plaus.instance_id.map(id2rev)
    assert (plaus.evaluated_set == EVALUATED_SET_PRIMARY).all()
    assert (plaus.k_rule == K_RULE_PRIMARY).all()
    return plaus


def load_agree_k02(id2rev):
    usecols = ["instance_id", "pair", "explainer_a", "explainer_b", "involves_random", "k_frac",
               "feature_agreement", "rank_agreement", "sign_agreement", "signed_rank_agreement",
               "top_k_jaccard", "kendall_tau_b", "spearman_rho", "feature_agreement_chance",
               "is_control_pair", "is_implicit", "stratum"]
    chunks = []
    for chunk in pd.read_csv(os.path.join(ROWS, "agreement.csv"), usecols=usecols, chunksize=300000):
        chunks.append(chunk[chunk.k_frac == 0.2].copy())
    agree = pd.concat(chunks, ignore_index=True)
    agree["review_id"] = agree.instance_id.map(id2rev)
    return agree
