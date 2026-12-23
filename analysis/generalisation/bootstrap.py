"""CLUSTER IDS MUST BE `str` -- see analysis/generalisation/extract.py's module docstring.
"""
import sys
import numpy as np

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from absa_xai import metrics as MM

A2_BOOT_SEED = 20260915
A2_B = 2000
W6_BOOT_SEED = 20260908
W6_B = 2000
D55_CALIB_SEED = 20260908
D55_CALIB_B = 2000
Q2_BOOT_SEED = 20260908
Q2_B = 20000


def boot(cluster_ids, statistic, n_resamples, alpha, seed):
    cluster_ids = np.asarray(cluster_ids).astype(str)
    return MM.cluster_bootstrap_statistic(cluster_ids, statistic,
                                          n_resamples=n_resamples, alpha=alpha, seed=seed)


def holm(pvals):
    pvals = np.asarray(pvals, dtype=np.float64)
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (n - rank) * pvals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(running_max, 1.0)
    return adj
