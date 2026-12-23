"""WHAT THIS MODULE IS
    Three target-input modes over EduRABSA quadruplets, and the review-side
    invariant that makes the category arm a TARGET-INFORMATION intervention and
    nothing else:

    If the assertion fails the instance is refused (ReviewWindowMismatch); nothing
    downstream may describe such a pair as a target-only intervention.
    `exceeds_base_max_length` records every input whose total length grows past
    256 because of the category segment (expected rare: reviews average ~58 words).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from absa_xai import encoding as ENC
from absa_xai.encoding import IMPLICIT_PLACEHOLDER

TARGET_INPUTS = ("aspect", "aspect_category", "category_only")

PAD_RESERVE = 32


class ReviewWindowMismatch(AssertionError):
    """The category input does not carry the original review-side window."""


def _require_category(category: str | None, where: str) -> str:
    cat = (category or "").strip()
    if not cat:
        raise ValueError(f"{where}: empty aspect category -- every EduRABSA "
                         f"quadruplet carries one (measured on train/val; the "
                         f"pre-seal profile covers test), so this is a data defect")
    return cat


def second_segment(aspect: str | None, category: str | None, mode: str,
                   sep_token: str,
                   implicit_placeholder: str = IMPLICIT_PLACEHOLDER) -> str:
    """The string placed in the second segment for `aspect_category`."""
    if mode != "aspect_category":
        raise ValueError(f"second_segment is defined for aspect_category only, "
                         f"not {mode!r}")
    surface = aspect if aspect else implicit_placeholder
    return f"{surface} {sep_token} {_require_category(category, 'second_segment')}"


def _n_tokens(tokenizer, s: str) -> int:
    return len(tokenizer(s, add_special_tokens=False)["input_ids"])


def encode_target(tokenizer, text: str, aspect: str | None, category: str | None,
                  *, mode: str, max_length: int = ENC.DEFAULT_MAX_LENGTH,
                  implicit_placeholder: str = IMPLICIT_PLACEHOLDER,
                  align_words: bool = True) -> ENC.TokenView:
    """
    One instance under `mode`, with the review-side invariant enforced.

    `aspect`: identical to `encoding.encode` (returned unchanged).
    `aspect_category`: see the module docstring; meta carries
        `base_n_tokens`, `max_length_effective`, `exceeds_base_max_length`,
        `category_tokens_added` and `review_window_invariant: "asserted"`.
    `category_only`: review absent; `text_positions` is EMPTY and `n_words` is 0,
        so no word-level attribution can be read from it by mistake.
    """
    if mode not in TARGET_INPUTS:
        raise ValueError(f"unknown target-input mode {mode!r}; expected {TARGET_INPUTS}")
    if mode == "aspect":
        return ENC.encode(tokenizer, text, aspect, max_length=max_length,
                          implicit_placeholder=implicit_placeholder,
                          align_words=align_words)
    cat = _require_category(category, "encode_target")
    if mode == "category_only":
        enc = tokenizer(implicit_placeholder, cat, truncation="only_first",
                        max_length=max_length, return_token_type_ids=True)
        return ENC.TokenView(
            encoding="category_only", input_ids=list(enc["input_ids"]),
            attention_mask=list(enc["attention_mask"]),
            token_type_ids=list(enc["token_type_ids"]) if "token_type_ids" in enc else None,
            text_positions=[], text_token_ids=[], word_of_token=[], n_words=0,
            aspect_word_ids=[],
            meta={"target_input": "category_only", "category": cat,
                  "review_in_input": False, "max_length": max_length,
                  "truncated": len(enc["input_ids"]) >= max_length,
                  "word_alignment": "computed" if align_words else "skipped"})

    base = ENC.encode(tokenizer, text, aspect, max_length=max_length,
                      implicit_placeholder=implicit_placeholder, align_words=align_words)
    surface = aspect if aspect else implicit_placeholder
    seg = second_segment(aspect, cat, mode, tokenizer.sep_token, implicit_placeholder)
    added = _n_tokens(tokenizer, seg) - _n_tokens(tokenizer, surface)
    if added <= 0:
        raise ValueError(f"category segment added {added} tokens to the second "
                         f"segment; expected a positive number")
    eff = int(max_length) + added
    view = ENC.encode(tokenizer, text, seg, max_length=eff,
                      implicit_placeholder=implicit_placeholder, align_words=align_words)
    problems = []
    if view.text_token_ids != base.text_token_ids:
        problems.append(f"review token ids differ ({len(view.text_token_ids)} vs "
                        f"{len(base.text_token_ids)} tokens)")
    if view.text_positions != base.text_positions:
        problems.append("review token positions differ")
    if align_words and view.word_of_token != base.word_of_token:
        problems.append("token->word map differs (ranked-word universe changed)")
    if view.n_words != base.n_words:
        problems.append("n_words differs")
    if problems:
        raise ReviewWindowMismatch(
            f"category input breaks the review-side invariant: {'; '.join(problems)}. "
            f"This pair is NOT a target-information-only intervention ("
            f"revision rule 5).")
    meta = dict(view.meta)
    for k in ("aspect_is_implicit", "implicit_placeholder", "aspect_span_match_mode",
              "aspect_span_word_boundary", "aspect_span_occurrences"):
        meta[k] = base.meta.get(k)
    meta.update({"target_input": "aspect_category", "category": cat,
                 "review_in_input": True,
                 "base_n_tokens": len(base.input_ids),
                 "base_truncated": bool(base.meta.get("truncated")),
                 "max_length_effective": eff, "category_tokens_added": added,
                 "exceeds_base_max_length": len(view.input_ids) > int(max_length),
                 "review_window_invariant": "asserted"})
    return ENC.TokenView(
        encoding="aspect_category", input_ids=view.input_ids,
        attention_mask=view.attention_mask, token_type_ids=view.token_type_ids,
        text_positions=view.text_positions, text_token_ids=view.text_token_ids,
        word_of_token=view.word_of_token, n_words=view.n_words,
        aspect_word_ids=list(base.aspect_word_ids), meta=meta)


def truncation_report(tokenizer, instances: Iterable[Any],
                      max_length: int = ENC.DEFAULT_MAX_LENGTH) -> dict[str, Any]:
    n = n_base_trunc = n_exceeds = 0
    max_total = 0
    for inst in instances:
        v = encode_target(tokenizer, inst.text, inst.aspect, inst.category,
                          mode="aspect_category", max_length=max_length,
                          align_words=False)
        n += 1
        n_base_trunc += int(v.meta["base_truncated"])
        n_exceeds += int(v.meta["exceeds_base_max_length"])
        max_total = max(max_total, len(v.input_ids))
    return {"n_instances": n, "max_length": int(max_length),
            "n_original_truncated": n_base_trunc,
            "n_category_input_exceeds_max_length": n_exceeds,
            "max_total_tokens_category_input": max_total,
            "invariant_asserted_on": n}


@dataclass
class CategoryPrior:
    by_category: dict[str, str]
    global_majority: str
    counts: dict[str, dict[str, int]]
    subset: str

    @classmethod
    def fit(cls, train: Sequence[Any], subset: str = "all") -> "CategoryPrior":
        if subset not in ("all", "implicit"):
            raise ValueError(f"subset must be 'all' or 'implicit', got {subset!r}")
        rows = [i for i in train if subset == "all" or i.is_implicit_aspect]
        if not rows:
            raise ValueError("CategoryPrior.fit: no training rows")
        glob = Counter(i.sentiment for i in train)
        order = sorted(glob, key=lambda y: (-glob[y], y))
        per: dict[str, Counter] = {}
        for i in rows:
            per.setdefault(_require_category(i.category, "CategoryPrior.fit"),
                           Counter())[i.sentiment] += 1
        rank = {y: r for r, y in enumerate(order)}
        by = {c: min(cnt, key=lambda y: (-cnt[y], rank.get(y, 99), y))
              for c, cnt in per.items()}
        return cls(by_category=by, global_majority=order[0],
                   counts={c: dict(v) for c, v in sorted(per.items())}, subset=subset)

    def predict(self, category: str | None) -> tuple[str, bool]:
        """(label, seen) -- `seen` False means the global fallback fired."""
        c = (category or "").strip()
        if c in self.by_category:
            return self.by_category[c], True
        return self.global_majority, False


def make_category_dataset(instances, tokenizer, max_length: int, mode: str):
    """A torch Dataset over `encode_target`. Imported lazily (torch) so that the
    pure functions above stay importable without it."""
    import torch
    from torch.utils.data import Dataset

    from absa_xai.dataset import ID2LABEL, LABEL2ID

    if mode not in ("aspect_category", "category_only"):
        raise ValueError(f"make_category_dataset is for the category modes, not {mode!r}")

    class CategoryDataset(Dataset):
        def __init__(self) -> None:
            self.instances = list(instances)
            if not self.instances:
                raise ValueError("empty dataset")
            self.tokenizer, self.max_length, self.mode = tokenizer, max_length, mode
            self.pad_to = int(max_length) + PAD_RESERVE
            self.encoding = mode
            self.is_asc = True
            self.marker_fallbacks = 0
            self.n_exceeds_max_length = 0
            self._views = []
            for inst in self.instances:
                v = encode_target(tokenizer, inst.text, inst.aspect, inst.category,
                                  mode=mode, max_length=max_length, align_words=False)
                if len(v.input_ids) > self.pad_to:
                    raise ValueError(f"{inst.instance_id}: {len(v.input_ids)} tokens > "
                                     f"pad width {self.pad_to}; raise PAD_RESERVE")
                self.n_exceeds_max_length += int(bool(v.meta.get("exceeds_base_max_length")))
                self._views.append(v)
            self.pass_token_type = "token_type_ids" in getattr(
                tokenizer, "model_input_names", ["input_ids", "attention_mask"])
            self.assert_target_reaches_input()

        def assert_target_reaches_input(self) -> None:
            inst = self.instances[0]
            a = encode_target(tokenizer, inst.text, inst.aspect, inst.category,
                              mode=mode, max_length=max_length, align_words=False)
            b = encode_target(tokenizer, inst.text, inst.aspect, "zzz probe category",
                              mode=mode, max_length=max_length, align_words=False)
            if a.input_ids == b.input_ids:
                raise AssertionError(f"{mode}: the category does not reach input_ids")
            if mode == "category_only":
                c = encode_target(tokenizer, inst.text + " extra words", inst.aspect,
                                  inst.category, mode=mode, max_length=max_length,
                                  align_words=False)
                if c.input_ids != a.input_ids:
                    raise AssertionError("category_only: the review reaches input_ids")

        def __len__(self) -> int:
            return len(self.instances)

        def __getitem__(self, idx: int):
            v, inst = self._views[idx], self.instances[idx]
            n, pad = len(v.input_ids), tokenizer.pad_token_id
            ids = list(v.input_ids) + [pad] * (self.pad_to - n)
            att = list(v.attention_mask) + [0] * (self.pad_to - n)
            item = {"input_ids": torch.tensor(ids, dtype=torch.long),
                    "attention_mask": torch.tensor(att, dtype=torch.long)}
            if self.pass_token_type:
                tti = list(v.token_type_ids or [0] * n) + [0] * (self.pad_to - n)
                item["token_type_ids"] = torch.tensor(tti, dtype=torch.long)
            item["labels"] = torch.tensor(LABEL2ID[inst.sentiment], dtype=torch.long)
            return item

        def class_counts(self) -> dict[str, int]:
            counts = {k: 0 for k in LABEL2ID}
            for inst in self.instances:
                counts[inst.sentiment] += 1
            return counts

        def class_weights(self):
            """Identical rule to AspectSentimentDataset.class_weights."""
            counts = self.class_counts()
            n, c = len(self.instances), len(LABEL2ID)
            return torch.tensor([n / (c * max(counts[ID2LABEL[i]], 1)) for i in range(c)],
                                dtype=torch.float)

    return CategoryDataset()
