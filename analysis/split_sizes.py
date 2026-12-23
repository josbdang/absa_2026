"""READ-ONLY over data/processed/manifest.json. Writes only
analysis/tables/00b_split_sizes.csv (or --out <dir> if given, e.g. a scratch
directory -- never written straight over analysis/tables/ by default; compare
first).
"""
import json
import os
import sys

import pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1])
MANIFEST = os.path.join(ROOT, "data", "processed", "manifest.json")


def build():
    with open(MANIFEST, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    prov = manifest["provenance"]
    splits = manifest["splits"]

    rows = []
    for split in ["train", "val", "test"]:
        s = splits[split]
        n_instances = s["quadruplets"]
        pos = s["sentiment"]["Pos"]
        neg = s["sentiment"]["Neg"]
        neu = s["sentiment"]["Neu"]
        implicit = s["implicit_aspects"]
        source = "data/processed/manifest.json"
        if split == "test":
            source += (" (G2-sealed file test.csv itself was NOT read; counts are from the "
                      "manifest written at split-creation time before the test split took effect)")
        rows.append(dict(
            split=split,
            n_reviews=s["reviews"],
            n_instances=n_instances,
            pos=pos, neg=neg, neu=neu,
            pos_pct=f"{pos / n_instances * 100:.2f}",
            neg_pct=f"{neg / n_instances * 100:.2f}",
            neu_pct=f"{neu / n_instances * 100:.2f}",
            review_type_teacher=s["review_type"]["teacher review"],
            review_type_course=s["review_type"]["course review"],
            review_type_university=s["review_type"]["university review"],
            implicit_aspects=implicit,
            implicit_aspects_pct=f"{implicit / n_instances * 100:.4f}",
            with_gold_rationale=s["with_gold_rationale"],
            source=source,
            config_hash=prov["config_hash"], code_hash=prov["code_hash"],
            seed=prov["seed"], timestamp_utc=prov["timestamp_utc"],
        ))
    return pd.DataFrame(rows)


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = build()
    path = os.path.join(out_dir, "00b_split_sizes.csv")
    df.to_csv(path, index=False)
    print("wrote", path, df.shape)
    return df


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "analysis", "tables")
    main(out)
