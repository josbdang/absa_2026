from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, asdict
from typing import Any, Callable, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import f1_score, precision_recall_fscore_support


IntVector = Sequence[int] | np.ndarray
FloatVector = Sequence[float] | np.ndarray


ALL_LABELS = [0, 1, 2]


def macro_f1(y_true: IntVector, y_pred: IntVector,
             labels: IntVector | None = None) -> float:
    """
    3-class macro-F1, ALWAYS over all three labels.
    """
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0,
                          labels=list(labels) if labels is not None else ALL_LABELS))


def per_class(y_true: IntVector, y_pred: IntVector, labels: IntVector) -> dict:
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0)
    return {"precision": p.tolist(), "recall": r.tolist(),
            "f1": f.tolist(), "support": s.tolist()}


def expected_calibration_error(probs: np.ndarray, y_true: IntVector,
                               n_bins: int = 15,
                               preds: IntVector | None = None) -> float:
    probs = np.asarray(probs, dtype=float)
    if probs.size == 0:
        raise ValueError("expected_calibration_error: empty probability matrix")
    if not np.isfinite(probs).all():
        n_bad = int((~np.isfinite(probs)).any(axis=1).sum())
        raise ValueError(
            f"expected_calibration_error: {n_bad}/{probs.shape[0]} rows contain NaN/inf. "
            f"The model diverged; ECE is undefined. Refusing to return 0.0."
        )
    if preds is None:
        pred = probs.argmax(axis=1)
        conf = probs.max(axis=1)
    else:
        pred = np.asarray(preds, dtype=int)
        if pred.shape[0] != probs.shape[0]:
            raise ValueError("expected_calibration_error: preds and probs disagree in length")
        if pred.size and (int(pred.min()) < 0
                          or int(pred.max()) >= probs.shape[1]):
            raise ValueError(
                f"expected_calibration_error: preds contains a class index "
                f"outside [0, {probs.shape[1] - 1}] (min {int(pred.min())}, "
                f"max {int(pred.max())}). A negative index would wrap round and "
                f"score the last class's confidence instead of refusing.")
        conf = probs[np.arange(probs.shape[0]), pred]
    correct = (pred == np.asarray(y_true)).astype(float)
    n = int(conf.shape[0])
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    lows, highs = edges[:-1], edges[1:]
    masks = [((conf >= lo) if i == 0 else (conf > lo)) & (conf <= hi)
             for i, (lo, hi) in enumerate(zip(lows, highs))]
    covered = int(sum(int(m.sum()) for m in masks))
    if covered != n:
        raise ValueError(
            f"expected_calibration_error: the {n_bins} bins covered {covered} of "
            f"{n} rows. The bins must PARTITION the sample -- a row in no bin is "
            f"silently dropped and the bin weights no longer sum to 1, which "
            f"biases ECE downwards (i.e. towards 'better calibrated'). "
            f"conf range [{float(conf.min())!r}, {float(conf.max())!r}].")
    ece = 0.0
    for m in masks:
        if m.sum() == 0:
            continue
        ece += (m.mean()) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


@dataclass
class McNemarResult:
    b: int
    c: int
    p_value: float
    method: str
    alternative: str = "two-sided"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


MCNEMAR_ALTERNATIVES = ("two-sided", "greater", "less")


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool],
                  alternative: str = "two-sided") -> McNemarResult:
    """
    Exact McNemar on the discordant pairs. Reports (b, c) because a p-value
    without them hides how thin the evidence is.

    `alternative="greater"` means A IS BETTER THAN B: it tests b > c, i.e. that
    the instances A gets right and B gets wrong outnumber the reverse. `less` is
    the mirror. The direction is stated here in terms of the arms rather than in
    terms of `b`, because "greater" on a count is the kind of thing a reader
    silently gets backwards.
    """
    if alternative not in MCNEMAR_ALTERNATIVES:
        raise ValueError(
            f"mcnemar_exact: alternative must be one of {MCNEMAR_ALTERNATIVES}, "
            f"got {alternative!r}. The sidedness is a DECLARED quantity "
            f"; it is not chosen at analysis time.")
    a = np.asarray(correct_a, dtype=bool)
    b_ = np.asarray(correct_b, dtype=bool)
    if a.shape != b_.shape:
        raise ValueError("paired inputs must have the same length")
    b = int(np.sum(a & ~b_))
    c = int(np.sum(~a & b_))
    n = b + c
    if n == 0:
        return McNemarResult(b, c, 1.0, "exact-binomial (no discordant pairs)",
                             alternative)
    p = float(stats.binomtest(b, n, 0.5, alternative=alternative).pvalue)
    return McNemarResult(b, c, p, "exact-binomial", alternative)


def bootstrap_ci(y_true: IntVector, y_pred: IntVector,
                 statistic: Callable[[Any, Any], float] = macro_f1,
                 n_resamples: int = 1000, alpha: float = 0.05,
                 seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    n = len(yt)
    vals = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, n)
        vals[i] = statistic(yt[idx], yp[idx])
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"point": float(statistic(yt, yp)), "lo": float(lo), "hi": float(hi),
            "n_resamples": n_resamples, "alpha": float(alpha), "seed": int(seed)}


def cluster_bootstrap(values: FloatVector, cluster_ids: Sequence[Any] | np.ndarray,
                      n_resamples: int = 1000, alpha: float = 0.05,
                      seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=float)
    ids = np.asarray(cluster_ids)
    uniq = np.unique(ids)
    by_cluster = {u: vals[ids == u] for u in uniq}
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        means[i] = np.concatenate([by_cluster[u] for u in pick]).mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    naive_n, eff_n = len(vals), len(uniq)
    return {"point": float(vals.mean()), "lo": float(lo), "hi": float(hi),
            "naive_n": naive_n, "effective_n": eff_n,
            "design_effect": float(naive_n / max(eff_n, 1)),
            "n_resamples": int(n_resamples), "alpha": float(alpha),
            "seed": int(seed)}


def cluster_bootstrap_statistic(cluster_ids: Sequence[Any],
                                statistic: Callable[[np.ndarray], float],
                                n_resamples: int = 1000, alpha: float = 0.05,
                                seed: int = 42) -> dict[str, Any]:
    """
    Review-clustered percentile bootstrap for ANY statistic of the instances.
    """
    ids = np.asarray(cluster_ids)
    n = ids.shape[0]
    if n == 0:
        raise ValueError("cluster_bootstrap_statistic: no instances")
    if ids.dtype == object:
        elem_types = {type(x) for x in ids}
        if len(elem_types) > 1:
            raise ValueError(
                "cluster_bootstrap_statistic: cluster_ids has object dtype with mixed element "
                f"types {sorted(t.__name__ for t in elem_types)} -- np.unique's ordering over a "
                "mixed-type object array is undefined/unstable; cast to a single dtype (e.g. "
                "str) before calling.")

    n_uniq_str_cast = len(np.unique(np.asarray(ids).astype("U")))
    uniq, inv = np.unique(ids, return_inverse=True)
    if len(uniq) != n_uniq_str_cast:
        raise ValueError(
            "cluster_bootstrap_statistic: cluster POPULATION is not cast-invariant -- "
            f"{len(uniq)} unique clusters under cluster_ids' own dtype ({ids.dtype}) but "
            f"{n_uniq_str_cast} under a string cast. Casting would MERGE or SPLIT clusters "
            "(e.g. leading zeros, a mixed int/str representation), which changes the estimator "
            "and is a correctness defect, not merely a different valid labelling -- fix "
            "cluster_ids upstream before bootstrapping.")

    idx_by_cluster = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([idx_by_cluster[k] for k in pick])
        vals[i] = float(statistic(idx))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    cluster_order_digest = hashlib.sha1(np.asarray(uniq).astype("U").tobytes()).hexdigest()[:16]
    return {"point": float(statistic(np.arange(n))),
            "lo": float(lo), "hi": float(hi),
            "n_resamples": int(n_resamples),
            "naive_n": int(n), "effective_n": int(len(uniq)),
            "design_effect": float(n / max(len(uniq), 1)),
            "resample_unit": "review (cluster)",
            "alpha": float(alpha), "seed": int(seed),
            "statistic": getattr(statistic, "__name__", "callable"),
            "cluster_id_dtype": str(ids.dtype),
            "cluster_order_digest": cluster_order_digest}


def cluster_bootstrap_macro_f1(y_true: IntVector, y_pred: IntVector,
                               cluster_ids: Sequence[Any],
                               n_resamples: int = 1000, alpha: float = 0.05,
                               seed: int = 42) -> dict[str, Any]:
    """The honest CI for the headline metric: macro-F1, resampled BY REVIEW."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.shape != yp.shape:
        raise ValueError("cluster_bootstrap_macro_f1: inputs must have the same length")

    def _macro_f1_on(idx: np.ndarray) -> float:
        return macro_f1(yt[idx], yp[idx])

    out = cluster_bootstrap_statistic(cluster_ids, _macro_f1_on,
                                      n_resamples=n_resamples, alpha=alpha, seed=seed)
    out["statistic"] = "macro_f1"
    return out


def wilcoxon(x: FloatVector, y: FloatVector,
             alternative: str = "two-sided") -> dict[str, Any]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    nz = d[d != 0]
    if len(nz) == 0:
        return {"statistic": float("nan"), "p_value": 1.0,
                "rank_biserial": 0.0, "n_nonzero": 0, "alternative": alternative}
    res = stats.wilcoxon(x, y, alternative=alternative, zero_method="wilcox")
    n = len(nz)
    total = n * (n + 1) / 2
    ranks = stats.rankdata(np.abs(nz))
    w_plus = float(ranks[nz > 0].sum())
    rb = float(2 * w_plus / total - 1) if total else 0.0
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue),
            "rank_biserial": rb, "w_plus": w_plus, "n_nonzero": n,
            "alternative": alternative}


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni within a declared family. Multiplicity is counted across sister arms.
    """
    bad = sorted(k for k, v in p_values.items() if v is None or v != v)
    if bad:
        raise ValueError(
            f"holm: {bad} carry no p-value (None or NaN). A correction family is "
            f"counted over its DECLARED members; dropping one silently shrinks m "
            f"and inflates every surviving member. Decide what the undecidable "
            f"member is, in the declared plan, before correcting.")
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


def tost(x: FloatVector, y: FloatVector, bound: float) -> dict[str, Any]:
    """
    Two one-sided tests for EQUIVALENCE within +/- bound. This is how every null
    claim in this project is stated -- never a failed significance test.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    d = x - y
    n = len(d)
    if n < 2:
        return {"p_value": 1.0, "equivalent": False,
                "mean_diff": float(d.mean()) if n else 0.0,
                "bound": float(bound), "n": n, "degenerate": "n < 2"}
    se = float(d.std(ddof=1) / math.sqrt(n))
    if se == 0:
        return {"p_value": None, "equivalent": None,
                "mean_diff": float(d.mean()), "bound": float(bound), "n": n,
                "se": 0.0,
                "mean_diff_within_bound": bool(abs(float(d.mean())) < bound),
                "degenerate": (
                    "ZERO VARIANCE: all {n} paired differences are identical, so "
                    "the standard error is 0 and both one-sided t statistics are "
                    "infinite. TOST is undefined here. No equivalence claim may "
                    "be made from this sample; `mean_diff_within_bound` is the "
                    "descriptive fact and is NOT a test result."
                ).format(n=n)}
    df = n - 1
    t_lo = (d.mean() + bound) / se
    t_hi = (d.mean() - bound) / se
    p = max(float(stats.t.sf(t_lo, df)), float(stats.t.cdf(t_hi, df)))
    return {"p_value": p, "equivalent": bool(p < 0.05), "mean_diff": float(d.mean()),
            "bound": float(bound), "n": n, "se": se, "degenerate": None}


def friedman_nemenyi(arms: dict[str, FloatVector]) -> dict[str, Any]:
    """Omnibus across >=3 arms, reported as the conservative caveat."""
    names = list(arms)
    mat = np.asarray([arms[n] for n in names], dtype=float)
    if mat.shape[0] < 3:
        raise ValueError("Friedman needs >= 3 arms")
    stat, p = stats.friedmanchisquare(*mat)
    ranks = np.apply_along_axis(stats.rankdata, 0, -mat)
    mean_ranks = ranks.mean(axis=1)
    k, n = mat.shape
    Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
           8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268}
    if k not in Q05:
        raise ValueError(f"no tabulated Nemenyi q_0.05 for k={k}; add it rather than guess")
    cd = Q05[k] * math.sqrt(k * (k + 1) / (6 * n))
    return {"statistic": float(stat), "p_value": float(p),
            "mean_ranks": dict(zip(names, mean_ranks.tolist())),
            "k": k, "n_blocks": n, "q_alpha05": Q05[k],
            "critical_difference": float(cd)}


def spearman(x: FloatVector, y: FloatVector) -> float:
    """Spearman rho with proper mid-rank tie handling. NaN if either is constant."""
    a, b = np.asarray(x, float), np.asarray(y, float)
    if a.shape != b.shape:
        raise ValueError("spearman: inputs must have the same length")
    if a.size < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(stats.spearmanr(a, b).statistic)


def kendall_tau(x: FloatVector, y: FloatVector, variant: str = "b") -> float:
    a, b = np.asarray(x, float), np.asarray(y, float)
    if a.shape != b.shape:
        raise ValueError("kendall_tau: inputs must have the same length")
    if a.size < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(stats.kendalltau(a, b, variant=variant).statistic)


def top_k_jaccard(top_a: IntVector, top_b: IntVector) -> float:
    """|A n B| / |A u B| over two top-k index sets. NaN when both are empty.
    """
    A, B = set(int(i) for i in top_a), set(int(i) for i in top_b)
    if not A and not B:
        return float("nan")
    return len(A & B) / len(A | B)


TIE_FLOOR = 0.0077


def tie_threshold(seed_std: float, floor: float = TIE_FLOOR) -> float:
    return max(float(floor), float(seed_std))


def is_tie(delta: float, seed_std: float, floor: float = TIE_FLOOR) -> bool:
    return abs(float(delta)) < tie_threshold(seed_std, floor)


def seed_summary(values: FloatVector) -> dict[str, float]:
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "n_seeds": int(len(v))}
