"""      surfaces = list({i.aspect_surface for i in group})   # <-- a SET of str
      other    = [s for s in surfaces if s != inst.aspect_surface]
      foil     = other[0]

  The iteration order of a Python `set` of strings is a function of `str.__hash__`,
  and CPython randomises the string hash per process (PEP 456 SipHash with a random
  key) unless `PYTHONHASHSEED` is set. `other[0]` therefore names a DIFFERENT foil
  in every interpreter, for every review with >= 3 distinct aspect surfaces.

      run  n_pairs  sha256(instance_id|foil)   sha256(instance_id) only
      1    2071     e665b00573df2023           3628858794b6b3c0
      2    2071     46178b47c3b563c8           3628858794b6b3c0
      3    2071     0cf1f312d215186b           3628858794b6b3c0
      4    2071     cd7de3718f9079f7           3628858794b6b3c0
      5    2071     11fb71a81c0d65b4           3628858794b6b3c0

THE POLICY (declared, not incidental)
  For one review, let S = the distinct aspect surfaces that occur in it, sorted by
  (Unicode code point) `sorted(S)`. An instance whose surface is S[k] is paired
  with the foil S[(k + 1) mod |S|]. Reviews with |S| < 2 contribute no pair.

  Optional sub-sampling (`max_pairs`) is by sorting on a `hashlib` digest of
  (sample_seed, instance_id, foil) -- NOT on `hash()`, which is the randomised
  builtin this module exists to remove, and NOT on an RNG whose stream is only
  conventionally stable. Default is 0 = use every pair; on EduRABSA's validation
  split that is 2,071 pairs, ~4 s of forward passes, so sampling buys nothing.

This module deliberately imports neither torch nor numpy: G3's foil check must be
runnable from `absa_xai.qc` in under a second, with no CUDA context.
"""
from __future__ import annotations

import hashlib
from typing import Any, Callable, Iterable, Protocol, Sequence

FOIL_POLICY = "sorted-cyclic-next/v1"


class _HasAspect(Protocol):
    review_id: str
    instance_id: str

    @property
    def aspect_surface(self) -> str: ...


def sentence_group_key(inst: Any) -> str:
    """The SENTENCE an instance belongs to, for a sentence-annotated corpus.

    `absa_xai.oats` builds `instance_id` as
    `OATS_Coursera:{rid}:{sentence_index}:{opinion_index}`, precisely so that the
    sentence is a prefix of the id and this is a one-line derivation rather than
    a schema change. It is deliberately NOT `review_id`: see `foil_pairs`.
    """
    return str(inst.instance_id).rsplit(":", 1)[0]


def foil_pairs(
    instances: Iterable[Any],
    *,
    max_pairs: int = 0,
    sample_seed: int = 0,
    group_key: Callable[[Any], str] | None = None,
) -> list[tuple[Any, str]]:
    """
    Return [(instance, foil_surface)] in a canonical, process-independent order.

    `max_pairs = 0` means "every admissible pair" (the default, and the only value
    that makes G6 an exact quantity rather than an estimate).

    `group_key` NAMES THE UNIT WITHIN WHICH A FOIL IS DRAWN, and it defaults to
    `review_id`, which is the EduRABSA behaviour, unchanged.

    Pass `group_key=sentence_group_key` for any sentence-annotated corpus.
    """
    key = group_key or (lambda i: str(i.review_id))
    by_review: dict[str, list[Any]] = {}
    for inst in instances:
        by_review.setdefault(key(inst), []).append(inst)

    pairs: list[tuple[Any, str]] = []
    for review_id in sorted(by_review):
        group = sorted(by_review[review_id], key=lambda i: i.instance_id)
        surfaces = sorted({i.aspect_surface for i in group})
        m = len(surfaces)
        if m < 2:
            continue
        index_of = {s: k for k, s in enumerate(surfaces)}
        for inst in group:
            k = index_of[inst.aspect_surface]
            pairs.append((inst, surfaces[(k + 1) % m]))

    if max_pairs < 0:
        raise ValueError(f"max_pairs must be >= 0 (0 = every pair), got {max_pairs}")

    if max_pairs and len(pairs) > max_pairs:
        def _key(p: tuple[Any, str]) -> str:
            return hashlib.sha256(
                f"{sample_seed}|{p[0].instance_id}|{p[1]}".encode("utf-8")
            ).hexdigest()
        keep = {p[0].instance_id for p in sorted(pairs, key=_key)[:max_pairs]}
        pairs = [p for p in pairs if p[0].instance_id in keep]
        if len(pairs) != max_pairs:
            raise AssertionError(
                f"foil sub-sampling selected {len(pairs)} pairs for max_pairs="
                f"{max_pairs}. The `instance_id` filter over-selected, which means "
                f"instance ids are not unique in this split.")

    return pairs


def foil_digest(pairs: Sequence[tuple[Any, str]]) -> str:
    h = hashlib.sha256()
    h.update(f"{FOIL_POLICY}\n".encode("utf-8"))
    for inst, foil in pairs:
        h.update(f"{inst.review_id}|{inst.instance_id}|"
                 f"{inst.aspect_surface}|{foil}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def foil_summary(pairs: Sequence[tuple[Any, str]]) -> dict[str, Any]:
    """Everything a run record needs to make its G6 number re-derivable."""
    return {
        "foil_policy": FOIL_POLICY,
        "foil_digest": foil_digest(pairs),
        "n_pairs": len(pairs),
        "n_reviews": len({p[0].review_id for p in pairs}),
    }
