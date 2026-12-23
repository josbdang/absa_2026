import sys
import numpy as np

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from absa_xai import metrics as MM

BOOT_SEED = 20260917
B = 20000


def boot(cluster_ids, statistic, n_resamples=B, alpha=0.05, seed=BOOT_SEED):
    cluster_ids = np.asarray(cluster_ids).astype(str)
    return MM.cluster_bootstrap_statistic(cluster_ids, statistic,
                                          n_resamples=n_resamples, alpha=alpha, seed=seed)


def wilson95(k, m):
    if m == 0:
        return None
    z = 1.959963984540054
    p = k / m
    d = 1 + z * z / m
    c = (p + z * z / (2 * m)) / d
    h = z * ((p * (1 - p) / m + z * z / (4 * m * m)) ** 0.5) / d
    return (c - h, c + h)
