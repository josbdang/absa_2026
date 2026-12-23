from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from absa_xai import explain as EX
from absa_xai import faithfulness as FA
from absa_xai import metrics as M


def spearman(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Mid-rank Spearman; None (not NaN) when undefined (constant or < 2 words)."""
    v = M.spearman(a, b)
    return None if not np.isfinite(v) else float(v)


def topk_jaccards(a: np.ndarray, b: np.ndarray, candidates: Sequence[int],
                  fractions: Sequence[float]) -> dict[float, float | None]:
    out: dict[float, float | None] = {}
    for row in FA.k_schedule(len(candidates), fractions):
        k = int(row["k"])
        if k == 0:
            out[float(row["k_frac"])] = None
            continue
        ta = EX.top_k(a, k, candidates)
        tb = EX.top_k(b, k, candidates)
        out[float(row["k_frac"])] = float(M.top_k_jaccard(ta, tb))
    return out


def gold_length_jaccard(a: np.ndarray, b: np.ndarray, k: int) -> float | None:
    """Top-k Jaccard over ALL words at k = gold length (the plausibility cell)."""
    if k <= 0:
        return None
    allw = list(range(len(a)))
    return float(M.top_k_jaccard(EX.top_k(a, k, allw), EX.top_k(b, k, allw)))


def mc_se_of_mean(draw_var: Sequence[float], m_draws: int) -> float:
    """
    MC SE of (1/n) sum_i  mean_{d<M} r_{i,d}, the draws independent across d:
        Var = (1/n^2) sum_i s_i^2 / M     ->  SE = sqrt(sum_i s_i^2 / M) / n.
    `draw_var` holds each instance's across-draw variance s_i^2 (ddof=1).
    """
    v = np.asarray(draw_var, dtype=np.float64)
    if v.size == 0 or m_draws < 1:
        raise ValueError("mc_se_of_mean: need >= 1 instance and M >= 1")
    if (v < 0).any() or not np.isfinite(v).all():
        raise ValueError("mc_se_of_mean: variances must be finite and >= 0")
    return float(np.sqrt(v.sum() / m_draws) / v.size)


def cluster_bootstrap_se(values: Sequence[float], clusters: Sequence[Any],
                         n_resamples: int, seed: int) -> float:
    """SD of the stratum mean over review-clustered bootstrap resamples (resample
    reviews with replacement; a review's instances travel together). Ratio-of-sums
    mean, so a resample with more instances weighs them accordingly."""
    x = np.asarray(values, dtype=np.float64)
    ids = np.asarray([str(c) for c in clusters])
    if x.size != ids.size or x.size == 0:
        raise ValueError("cluster_bootstrap_se: values and clusters must align, non-empty")
    uniq, inv = np.unique(ids, return_inverse=True)
    sums = np.bincount(inv, weights=x, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    rng = np.random.default_rng(seed)
    reps = np.empty(int(n_resamples))
    for b in range(int(n_resamples)):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        reps[b] = float(w @ sums) / float(w @ cnts)
    return float(reps.std(ddof=1))


def reliability(per_instance_mean_full: Sequence[float], draw_var: Sequence[float],
                n_full: int, m_draws: int, fixed_part: Sequence[float] | None = None
                ) -> dict[str, float | None]:
    mu = np.asarray(per_instance_mean_full, dtype=np.float64)
    s2 = np.asarray(draw_var, dtype=np.float64)
    f = np.zeros_like(mu) if fixed_part is None else np.asarray(fixed_part, dtype=np.float64)
    y = f - mu
    noise_mean = float(s2.mean())
    var_true = float(y.var(ddof=1)) - noise_mean / n_full
    if var_true <= 0:
        return {"var_true": var_true, "noise_var_M": noise_mean / m_draws, "reliability": None}
    return {"var_true": var_true, "noise_var_M": noise_mean / m_draws,
            "reliability": var_true / (var_true + noise_mean / m_draws)}


def quantiles(x: Sequence[float], qs: Sequence[float] = (0.5, 0.9, 0.95)
              ) -> dict[str, float | None]:
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=np.float64)
    if a.size == 0:
        return {f"q{int(round(q * 100))}": None for q in qs}
    return {f"q{int(round(q * 100))}": float(np.quantile(a, q)) for q in qs}


def ordering(means: dict[str, float], higher_is_better: bool = True) -> list[str]:
    """Explainer names sorted best-first; ties broken by name (stable, declared)."""
    sgn = -1.0 if higher_is_better else 1.0
    return [k for k, _ in sorted(means.items(), key=lambda kv: (sgn * kv[1], kv[0]))]
