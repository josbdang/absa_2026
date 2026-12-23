import sys, os
import numpy as np

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from absa_xai import metrics as MM

B = 20000
BOOT_SEED = 42
MC_SD_RESAMPLES = 3000
MC_SD_SEED = 12345


def replicates(cluster_ids, statistic, n_resamples=B, seed=BOOT_SEED):
    """Public entry point to `_replicates`, for a caller that needs the raw
    per-replicate draws themselves (e.g. to check none are non-finite before
    trusting a percentile CI built from them) rather than only the summary
    `boot_with_mc_sd` returns."""
    return _replicates(cluster_ids, statistic, n_resamples, seed)


def _replicates(cluster_ids, statistic, n_resamples, seed):
    ids = np.asarray(cluster_ids)
    uniq, inv = np.unique(ids, return_inverse=True)
    idx_by_cluster = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        pick = rng.integers(0, len(uniq), len(uniq))
        vals[i] = float(statistic(np.concatenate([idx_by_cluster[k] for k in pick])))
    return vals


def boot_with_mc_sd(cluster_ids, statistic, n_resamples=B, alpha=0.05, seed=BOOT_SEED):
    """Registry CI (via absa_xai.metrics.cluster_bootstrap_statistic) + the
    bootstrap SE of the point estimate (`boot_se`, the std of the replicate
    distribution -- NOT a Monte-Carlo draw-level SD) + the Monte-Carlo SD of
    each CI endpoint (`mc_sd_lo` / `mc_sd_hi`, estimated by resampling the
    replicates themselves, i.e. a bootstrap-of-the-bootstrap)."""
    r = MM.cluster_bootstrap_statistic(cluster_ids, statistic,
                                       n_resamples=n_resamples, alpha=alpha, seed=seed)
    v = _replicates(cluster_ids, statistic, n_resamples, seed)
    lo, hi = np.quantile(v, [alpha / 2, 1 - alpha / 2])
    assert lo == r["lo"] and hi == r["hi"], (
        "replicate mirror diverged from absa_xai.metrics.cluster_bootstrap_statistic "
        "(%r vs %r / %r vs %r)" % (lo, r["lo"], hi, r["hi"]))
    rng = np.random.default_rng(MC_SD_SEED)
    n_boot = len(v)
    qlo = np.empty(MC_SD_RESAMPLES)
    qhi = np.empty(MC_SD_RESAMPLES)
    for i in range(MC_SD_RESAMPLES):
        w = v[rng.integers(0, n_boot, n_boot)]
        a, b = np.quantile(w, [alpha / 2, 1 - alpha / 2])
        qlo[i] = a
        qhi[i] = b
    out = dict(r)
    out["boot_se"] = float(np.std(v, ddof=1))
    out["mc_sd_lo"] = float(np.std(qlo, ddof=1))
    out["mc_sd_hi"] = float(np.std(qhi, ddof=1))
    return out


def mc_sd_gate(ci, bound, side):
    """Same rule as analysis/classifier/common.py's mc_sd_gate: an interval whose
    deciding endpoint sits closer to `bound` than 2 x its Monte-Carlo SD is
    UNDECIDED-AT-B at this B -- declared plan response is to raise B once to
    200,000 before any other change, never to read the point estimate alone."""
    end = ci["lo"] if side == "lo" else ci["hi"]
    sd = ci["mc_sd_lo"] if side == "lo" else ci["mc_sd_hi"]
    d = abs(end - bound)
    n_mc_sd = float(d / sd) if sd > 0 else float("inf")
    return float(d), n_mc_sd, bool(d < 2 * sd)


def assert_aligned(cluster_ids, *data_arrays, context=""):
    n = len(np.asarray(cluster_ids))
    for a in data_arrays:
        m = len(np.asarray(a))
        if m != n:
            raise AssertionError(
                "assert_aligned failed%s: cluster_ids has length %d but a data array has "
                "length %d. This is a known defect class: the cluster-id array and the "
                "value array were built from two DIFFERENT pivot tables that do not have the "
                "same row set (most commonly because kendall_tau_b is NaN, and dropped by "
                "pivot_table, for some instances where feature_agreement/rank_agreement/"
                "sign_agreement are not). Rebuild the cluster-id array from the SAME pivot as "
                "the data." % ((" (" + context + ")") if context else "", n, m))


def deciding_side(point, bound):
    return "lo" if point > bound else "hi"


def diff_of_diff_with_mc_sd(cluster_ids_a, statistic_a, cluster_ids_b, statistic_b,
                            n_resamples=B, alpha=0.05, seed_a=BOOT_SEED, seed_b=BOOT_SEED + 500):
    """Bootstrap the difference of two INDEPENDENT cluster-bootstrapped
    quantities (e.g. F3/P3's explicit-stratum diff minus implicit-stratum
    diff). Valid because the two replicate sequences are independent RNG
    draws: pairing replicate i of A with replicate i of B gives an iid sample
    of A* - B*. Both halves individually go through the same
    absa_xai.metrics.cluster_bootstrap_statistic mirror-and-assert path."""
    ra = boot_with_mc_sd(cluster_ids_a, statistic_a, n_resamples, alpha, seed_a)
    rb = boot_with_mc_sd(cluster_ids_b, statistic_b, n_resamples, alpha, seed_b)
    va = _replicates(cluster_ids_a, statistic_a, n_resamples, seed_a)
    vb = _replicates(cluster_ids_b, statistic_b, n_resamples, seed_b)
    vd = va - vb
    lo, hi = np.quantile(vd, [alpha / 2, 1 - alpha / 2])
    rng = np.random.default_rng(MC_SD_SEED)
    n_boot = len(vd)
    qlo = np.empty(MC_SD_RESAMPLES)
    qhi = np.empty(MC_SD_RESAMPLES)
    for i in range(MC_SD_RESAMPLES):
        w = vd[rng.integers(0, n_boot, n_boot)]
        a, b = np.quantile(w, [alpha / 2, 1 - alpha / 2])
        qlo[i] = a
        qhi[i] = b
    return dict(point=float(ra["point"] - rb["point"]), lo=float(lo), hi=float(hi),
                boot_se=float(np.std(vd, ddof=1)),
                mc_sd_lo=float(np.std(qlo, ddof=1)), mc_sd_hi=float(np.std(qhi, ddof=1)),
                n_resamples=int(n_resamples), alpha=float(alpha),
                a=ra, b=rb)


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
