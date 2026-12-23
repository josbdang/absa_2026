import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from common import *

PC = ["instance_id", "explainer", "evaluated_set", "k_rule", "token_f1", "iou_f1", "auprc", "n_gold_in_set", "has_gold", "stratum",
      "chance_token_f1_exact", "chance_iou_exact", "chance_ap_exact"]
def _load(path, has_chance):
    cols = PC if has_chance else [c for c in PC if not c.startswith("chance")]
    parts = []
    for ch in pd.read_csv(path, usecols=cols, chunksize=300000):
        parts.append(ch[ch.k_rule == "gold_length"])
    return pd.concat(parts, ignore_index=True)

def load_all():
    cache = SCR / "plaus.pkl"
    if cache.exists(): return pd.read_pickle(cache)
    A = _load(RL / "arms/original_s42/rows/plausibility.csv", True); A["src"] = "orig500"
    Bc = _load(RL / "arms/aspect_category_s46/rows/plausibility.csv", True); Bc["src"] = "cat500"
    R = _load(R3 / "rows/plausibility.csv", False); R["src"] = "r3"
    d = pd.concat([A, Bc, R], ignore_index=True)
    d.to_pickle(cache); return d

def wide(d, src, expl, evalset, col):
    s = d[(d.src == src) & (d.explainer == expl) & (d.evaluated_set == evalset)].set_index("instance_id")[col]
    return s

INST = pd.read_csv(RL / "predict/original_s42.csv", usecols=["instance_id", "review_id", "stratum"]).set_index("instance_id")
