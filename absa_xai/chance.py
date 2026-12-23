"""WHAT THIS MODULE IS
    Closed-form (or exact finite-sum) expectations of token-F1, IOU-F1, full-list
    average precision and AP@k when the explainer is replaced by a UNIFORMLY RANDOM
    ranking of the n ranked words. Every function is per INSTANCE: the expectations
    are non-linear in (n, m, k) and must never be evaluated at averaged arguments
    (plan 3.3(e)). Average the per-instance values afterwards.

NOTATION (plan 3.3(a); kept verbatim so a reader can check one against the other)
    n   number of words in the ranked (eligible) universe
    k   number of words the explainer selects (its top-k)
    m   full length of the reference span, in words (the F1 / IOU denominator)
    g   number of reference words that lie INSIDE the ranked universe (g <= m)
    X   overlap |top-k  intersect  reference-in-universe| under a uniform random
        k-subset of the n words; X ~ Hypergeometric(n, g, k), E[X] = k g / n.

    token-F1 = 2X / (k + m)        (linear in X, hence E[F1] = 2kg / (n(k+m)))
    IOU      = X / (k + m - X)     (non-linear; exact via the hypergeometric pmf)
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _check_kgmn(k: int, g: int, m: int, n: int) -> tuple[int, int, int, int]:
    vals = []
    for name, v in (("k", k), ("g", g), ("m", m), ("n", n)):
        if isinstance(v, bool) or int(v) != v:
            raise ValueError(f"{name}={v!r} is not an integer count")
        vals.append(int(v))
    k, g, m, n = vals
    if n < 0 or k < 0 or g < 0 or m < 0:
        raise ValueError(f"negative count: k={k} g={g} m={m} n={n}")
    if k > n:
        raise ValueError(f"k={k} > n={n}: cannot select more words than are ranked")
    if g > n:
        raise ValueError(f"g={g} > n={n}: more reference words in the universe "
                         f"than words in the universe")
    if g > m:
        raise ValueError(f"g={g} > m={m}: more reference words in the universe "
                         f"than in the reference")
    return k, g, m, n


def harmonic(j: int) -> float:
    """H_j = sum_{i=1..j} 1/i; H_0 = 0. Exact summation (j is tens here)."""
    j = int(j)
    if j < 0:
        raise ValueError(f"harmonic number of a negative index {j}")
    return float(math.fsum(1.0 / i for i in range(1, j + 1)))


def expected_overlap(k: int, g: int, n: int) -> float:
    """E[X] = k g / n for X ~ Hypergeometric(population n, successes g, draws k)."""
    k, g, _, n = _check_kgmn(k, g, max(g, 0), n)
    if n == 0:
        raise ValueError("n = 0: an empty ranked universe has no random ranking")
    return k * g / n


def expected_token_f1(k: int, g: int, m: int, n: int) -> float | None:
    """
    E[token-F1] under a uniformly random top-k of the n ranked words, with the
    FULL reference length m in the denominator (plan 3.3(a), primary rule).

        E[F1] = 2 k g / (n (k + m))
    """
    k, g, m, n = _check_kgmn(k, g, m, n)
    if m == 0 or n == 0:
        return None
    if k == 0:
        return 0.0
    return 2.0 * k * g / (n * (k + m))


def expected_token_f1_g_denominator(k: int, g: int, n: int) -> float | None:
    """        E[F1_g] = 2 k g / (n (k + g))

    None when g = 0 (no reachable reference: undefined, never 0.0).
    """
    k, g, _, n = _check_kgmn(k, g, g, n)
    if g == 0 or n == 0:
        return None
    if k == 0:
        return 0.0
    return 2.0 * k * g / (n * (k + g))


def _hypergeom_pmf(n: int, g: int, k: int) -> list[tuple[int, float]]:
    """[(x, P(X = x))] for X ~ Hypergeometric(n, g, k), exact via math.comb."""
    total = math.comb(n, k)
    lo, hi = max(0, k - (n - g)), min(k, g)
    return [(x, math.comb(g, x) * math.comb(n - g, k - x) / total)
            for x in range(lo, hi + 1)]


def expected_iou(k: int, g: int, m: int, n: int) -> float | None:
    """
    E[IOU] = E[ X / (k + m - X) ], exact by summing over the hypergeometric pmf.
    Mirrors `faithfulness.iou_f1`: None if m = 0; if k = 0 the IOU is 0 / m = 0.
    """
    k, g, m, n = _check_kgmn(k, g, m, n)
    if m == 0 or n == 0:
        return None
    if k == 0:
        return 0.0
    return float(math.fsum(p * (x / (k + m - x)) for x, p in _hypergeom_pmf(n, g, k)))


def token_f1_chance_for_instance(n_ranked: int, k: int, gold_in_ranked: int,
                                 gold_total: int, denominator: str = "m"
                                 ) -> float | None:
    if denominator == "m":
        return expected_token_f1(k, gold_in_ranked, gold_total, n_ranked)
    if denominator == "g":
        return expected_token_f1_g_denominator(k, gold_in_ranked, n_ranked)
    raise ValueError(f"denominator must be 'm' or 'g', got {denominator!r}")


def _check_nm(n: int, m: int) -> tuple[int, int]:
    for name, v in (("n", n), ("m", m)):
        if isinstance(v, bool) or int(v) != v:
            raise ValueError(f"{name}={v!r} is not an integer count")
    n, m = int(n), int(m)
    if n < 1:
        raise ValueError(f"n={n}: AP needs at least one ranked item")
    if not (0 <= m <= n):
        raise ValueError(f"m={m} outside [0, n={n}]")
    return n, m


def expected_ap(n: int, m: int) -> float | None:
    """
    Exact E[AP] of a uniformly random STRICT ranking of n items, m relevant
    (Bestgen 2015 eq. 1; Manzhos et al. 2026 Thm 1 at k = n):

        E[AP] = (1/n) [ n (m-1)/(n-1) + (n-m)/(n-1) H_n ]

    m = 0 -> None (AP undefined; such instances are EXCLUDED, never scored 0).
    n = 1 -> 1.0 when m = 1 (the only ranking puts the relevant item first);
             the formula's (n-1) denominator is special-cased, not evaluated.
    m = n -> 1.0 (every prefix is all-relevant; the formula also gives 1).
    """
    n, m = _check_nm(n, m)
    if m == 0:
        return None
    if n == 1:
        return 1.0
    return (n * (m - 1) / (n - 1) + (n - m) / (n - 1) * harmonic(n)) / n


def expected_ap_at_k(n: int, m: int, k: int) -> float | None:
    """
    Exact E[AP@k] of a uniformly random strict ranking, AP@k normalised by
    min(k, m) (Manzhos et al. 2026 eq. 1-2 and Theorem 1, eq. 4):

        E[AP@k] = m / (n min(k,m)) [ (m-1)/(n-1) k + (n-m)/(n-1) H_k ]

    Tuple order is (n, m, k), as in the paper's Table 2. k = n reduces to
    `expected_ap`. m = 0 -> None; n = 1 -> 1.0 (with m = k = 1).
    """
    n, m = _check_nm(n, m)
    if isinstance(k, bool) or int(k) != k or not (1 <= int(k) <= n):
        raise ValueError(f"k={k!r} outside [1, n={n}]")
    k = int(k)
    if m == 0:
        return None
    if n == 1:
        return 1.0
    return m / (n * min(k, m)) * ((m - 1) / (n - 1) * k + (n - m) / (n - 1) * harmonic(k))


def ap_of_ranking(relevance_in_rank_order: Sequence[int], k: int | None = None
                  ) -> float | None:
    """
    AP (k=None) or AP@k of ONE strict ranking given as 0/1 relevance in rank order:
    (1 / min(k, m)) * sum_{i <= k} P@i * rel_i  (Manzhos eq. 1-2; Bestgen eq. 1
    when k = n). None when m = 0. Used by the tests and by the sklearn check.
    """
    rel = [int(r) for r in relevance_in_rank_order]
    if any(r not in (0, 1) for r in rel):
        raise ValueError("relevance must be 0/1")
    n, m = len(rel), sum(rel)
    if m == 0:
        return None
    kk = n if k is None else int(k)
    hits, acc = 0, 0.0
    for i, r in enumerate(rel[:kk], start=1):
        if r:
            hits += 1
            acc += hits / i
    return acc / min(kk, m)


def has_ties(scores: Sequence[float], evaluated: Sequence[int] | None = None) -> bool:
    """True if two evaluated scores are exactly equal (the case the AP formulas
    and the top-k chance formulas do not model)."""
    s = np.asarray(scores, dtype=np.float64)
    if evaluated is not None:
        s = s[list(map(int, evaluated))]
    return bool(s.size != np.unique(s).size)


def tie_report(vectors: Sequence[Sequence[float]]) -> dict[str, Any]:
    n_vec = n_tied = 0
    tied_share = []
    for v in vectors:
        a = np.asarray(v, dtype=np.float64)
        if a.size == 0:
            continue
        n_vec += 1
        _, counts = np.unique(a, return_counts=True)
        in_ties = int(counts[counts > 1].sum())
        if in_ties:
            n_tied += 1
        tied_share.append(in_ties / a.size)
    return {"n_vectors": n_vec, "n_vectors_with_ties": n_tied,
            "frac_vectors_with_ties": (n_tied / n_vec) if n_vec else None,
            "mean_share_of_words_in_ties": float(np.mean(tied_share)) if tied_share else None}


def mc_token_f1(k: int, g: int, m: int, n: int, n_draws: int,
                rng: np.random.Generator) -> float:
    """Monte Carlo E[token-F1]: draw a uniform k-subset of range(n), reference
    words in the universe are positions 0..g-1, F1 = 2X/(k+m)."""
    k, g, m, n = _check_kgmn(k, g, m, n)
    if k == 0:
        return 0.0
    tot = 0.0
    for _ in range(int(n_draws)):
        sel = rng.choice(n, size=k, replace=False)
        x = int(np.sum(sel < g))
        tot += 2.0 * x / (k + m)
    return tot / n_draws


def mc_ap(n: int, m: int, n_draws: int, rng: np.random.Generator,
          k: int | None = None) -> float:
    """Monte Carlo E[AP] / E[AP@k] over uniform random permutations."""
    n, m = _check_nm(n, m)
    base = np.array([1] * m + [0] * (n - m))
    tot = 0.0
    for _ in range(int(n_draws)):
        v = ap_of_ranking(rng.permutation(base), k=k)
        tot += float(v) if v is not None else 0.0
    return tot / n_draws
