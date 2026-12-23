from __future__ import annotations
import hashlib, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RL = ROOT / "runs" / "ig500_category_eval"
R3 = ROOT / "runs" / "explanation_audit"
R1P = ROOT / "runs" / "classifier_benchmark" / "evaluation" / "preds"
TAB = ROOT / "analysis" / "tables"
SCR = Path(os.environ.get("ANALYSIS_CACHE") or str(__import__("pathlib").Path(__file__).resolve().parents[2] / "runs_smoke" / "analysis_cache"))
B = 20000
SEED = 42
LABEL = {"Pos": 0, "Neg": 1, "Neu": 2}

_info = json.loads((RL / "EVAL_SUMMARY.json").read_text())["provenance"]
PROV = {"prov_config_hash": _info["config_hash"], "prov_code_hash": _info["code_hash"],
        "prov_round": "runs/ig500_category_eval (+ explanation_audit / classifier_benchmark where named)"}

def writer_sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16]

def save(name, df, writer):
    df = df.copy()
    for k, v in PROV.items():
        df[k] = v
    df["prov_writer_sha256"] = writer_sha(writer)
    df["prov_seed"] = SEED
    df["prov_timestamp_utc"] = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%S+00:00")
    p = TAB / name
    df.to_csv(p, index=False)
    print("wrote", p.name, df.shape)

def preds(path):
    return pd.read_csv(path)

class Clusters:
    def __init__(self, review_ids, B=B, seed=SEED):
        self.u, self.inv = np.unique(np.asarray(review_ids, dtype=np.int64), return_inverse=True)
        R = len(self.u); self.R = R
        rng = np.random.default_rng(seed)
        W = np.empty((B, R), dtype=np.float64)
        for b in range(B):
            W[b] = np.bincount(rng.integers(0, R, R), minlength=R)
        self.W = W
    def sums(self, v, mask=None):
        v = np.asarray(v, dtype=float)
        m = np.ones(len(v), bool) if mask is None else np.asarray(mask, bool)
        S = np.bincount(self.inv[m], weights=v[m], minlength=self.R)
        N = np.bincount(self.inv[m], minlength=self.R).astype(float)
        return S, N
    def mean_reps(self, v, mask=None):
        S, N = self.sums(v, mask)
        return (self.W @ S) / (self.W @ N)
    def point(self, v, mask=None):
        S, N = self.sums(v, mask); return S.sum() / N.sum()

def ci(reps, a=0.05):
    lo, hi = np.quantile(reps, [a / 2, 1 - a / 2]); return float(lo), float(hi)
