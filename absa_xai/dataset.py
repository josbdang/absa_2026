"""
AspectSentimentDataset. The aspect is ALWAYS a model input.

  * both encodings take the aspect explicitly and fail loudly without it;
  * `assert_aspect_is_input` is called at construction;
  * G6 permutes the aspect and checks predictions actually move.

  TEXT-PAIR   [CLS] review [SEP] aspect [SEP]
              The aspect occupies its own segment. Text token positions are
              identical across aspects of one review -- which is what makes any
              cross-aspect attribution comparison well defined.

  MARKER      review with the aspect span wrapped in place: ... [A] aspect [/A] ...
              Often stronger for localisation, but the text token sequence
              DIFFERS between two aspects of the same review, so attributions for
              two aspects are not vectors over the same features.

Implicit aspects (aspect is null, ~9.4%) use the literal placeholder token; the
marker encoding cannot mark a span that does not exist, so it falls back to
text-pair for those instances and records that it did.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal

import torch
from torch.utils.data import Dataset

from absa_xai.encoding import DEFAULT_MAX_LENGTH
from absa_xai.encoding import IMPLICIT_PLACEHOLDER as IMPLICIT_TOKEN

LABEL2ID = {"Pos": 0, "Neg": 1, "Neu": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

MARKER_OPEN, MARKER_CLOSE = "[A]", "[/A]"

Encoding = Literal["text_pair", "marker"]
AspectInput = Literal["aspect", "none"]


@dataclass
class Instance:
    instance_id: str
    review_id: str
    text: str
    aspect: str | None
    opinion: str | None
    category: str | None
    sentiment: str
    review_type: str | None
    is_implicit_aspect: bool
    is_collision: bool
    collision_group_id: int

    @property
    def label(self) -> int:
        return LABEL2ID[self.sentiment]

    @property
    def aspect_surface(self) -> str:
        return self.aspect if self.aspect else IMPLICIT_TOKEN


def load_split(path: str | Path) -> list[Instance]:
    """
    Read a split written by data_pipeline.py.
    """
    out: list[Instance] = []
    seen: dict[str, int] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row_no, r in enumerate(csv.DictReader(fh), start=2):
            iid = r["instance_id"]
            if iid in seen:
                raise ValueError(
                    f"{path}: instance_id {iid!r} appears twice (rows {seen[iid]} "
                    f"and {row_no}). Downstream code keys per-instance results on "
                    f"this id while writing predictions by position, so a "
                    f"duplicate silently collapses one arm's correctness vector "
                    f"and makes mcnemar_inputs.csv disagree with preds/*.csv.")
            seen[iid] = row_no
            out.append(Instance(
                instance_id=r["instance_id"], review_id=r["review_id"],
                text=r["text"], aspect=r["aspect"] or None, opinion=r["opinion"] or None,
                category=r["category"] or None, sentiment=r["sentiment"],
                review_type=r["review_type"] or None,
                is_implicit_aspect=r["is_implicit_aspect"] == "1",
                is_collision=r["is_collision"] == "1",
                collision_group_id=int(r["collision_group_id"]),
            ))
    return out


def marker_text(inst: Instance) -> tuple[str, bool]:
    """
    Wrap the aspect span in place. Returns (text, applied). `applied` is False for
    implicit aspects and for spans not found in the text -- those fall back to the
    text-pair form, and the fallback is COUNTED, never silent.
    """
    if inst.aspect is None:
        return inst.text, False
    idx = inst.text.lower().find(inst.aspect.lower())
    if idx < 0:
        return inst.text, False
    end = idx + len(inst.aspect)
    return f"{inst.text[:idx]}{MARKER_OPEN} {inst.text[idx:end]} {MARKER_CLOSE}{inst.text[end:]}", True


class AspectSentimentDataset(Dataset):

    def __init__(
        self,
        instances: Iterable[Instance],
        tokenizer: Any,
        max_length: int = DEFAULT_MAX_LENGTH,
        encoding: Encoding = "text_pair",
        aspect_input: AspectInput = "aspect",
    ) -> None:
        if aspect_input not in ("aspect", "none"):
            raise ValueError(f"aspect_input must be 'aspect' or 'none', got {aspect_input!r}")
        if aspect_input == "none" and encoding != "text_pair":
            raise ValueError(
                "aspect_input='none' is only defined for encoding='text_pair': "
                "the marker encoding puts the aspect INSIDE the text, so an "
                "aspect-blind marker arm is a contradiction, not a configuration.")
        self.instances = list(instances)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.encoding = encoding
        self.aspect_input = aspect_input
        self.is_asc = aspect_input == "aspect"
        self.marker_fallbacks = 0
        if encoding == "marker":
            tokenizer.add_tokens([MARKER_OPEN, MARKER_CLOSE], special_tokens=True)
            for inst in self.instances:
                if not marker_text(inst)[1]:
                    self.marker_fallbacks += 1
        if not self.instances:
            raise ValueError("empty dataset")
        if self.is_asc:
            self.assert_aspect_is_input()
        else:
            self.assert_aspect_is_NOT_input()

    def __len__(self) -> int:
        return len(self.instances)

    def encode(self, inst: Instance) -> dict[str, torch.Tensor]:
        if self.aspect_input == "none":
            enc = self.tokenizer(
                inst.text, max_length=self.max_length, padding="max_length",
                truncation=True, return_tensors="pt")
            return {k: v.squeeze(0) for k, v in enc.items()}
        if self.encoding == "text_pair":
            enc = self.tokenizer(
                inst.text, inst.aspect_surface,
                max_length=self.max_length, padding="max_length",
                truncation="only_first", return_tensors="pt",
            )
        else:
            txt, applied = marker_text(inst)
            if applied:
                enc = self.tokenizer(txt, max_length=self.max_length, padding="max_length",
                                     truncation=True, return_tensors="pt")
            else:
                enc = self.tokenizer(inst.text, inst.aspect_surface,
                                     max_length=self.max_length, padding="max_length",
                                     truncation="only_first", return_tensors="pt")
        return {k: v.squeeze(0) for k, v in enc.items()}

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        inst = self.instances[idx]
        item = self.encode(inst)
        item["labels"] = torch.tensor(inst.label, dtype=torch.long)
        return item

    def assert_aspect_is_input(self) -> None:
        """        SCOPE OF THE PRE-CHECK, stated because it is not free: it requires at
        least one row with a non-empty `aspect` STRING. A hypothetical split in
        which every row is an implicit aspect would be refused even though the
        `[implicit]` placeholder is a legitimate aspect input. That case does not
        occur in EduRABSA (implicit is 8.7-9.4% of rows, never 100%), and the
        refusal message says how to ask for the other check explicitly.
        """
        if not any((i.aspect or "").strip() for i in self.instances):
            raise AssertionError(
                f" GUARD FAILED ({self.encoding}): not one of "
                f"{len(self.instances)} rows carries a non-empty `aspect`, so "
                f"there is no aspect for the model to be conditioned on. The "
                f"synthetic probe below would pass on this split and would prove "
                f"only that the ENCODER can see an aspect -- not that these rows "
                f"have one. That is exactly the confusion is about. If the "
                f"arm is deliberately aspect-blind, build it with "
                f"aspect_input='none' and call assert_aspect_is_NOT_input().")
        by_text: dict[tuple[str, str], list[Instance]] = {}
        for inst in self.instances:
            by_text.setdefault((str(inst.review_id), inst.text), []).append(inst)
        for group in by_text.values():
            surfaces = {i.aspect_surface: i for i in group}
            if len(surfaces) >= 2:
                a, b = list(surfaces.values())[:2]
                assert a.text == b.text, "grouping key failed to hold the text fixed"
                ia, ib = self.encode(a)["input_ids"], self.encode(b)["input_ids"]
                if torch.equal(ia, ib):
                    raise AssertionError(
                        f" GUARD FAILED ({self.encoding}): two different aspects of review "
                        f"{a.review_id}, ON THE SAME TEXT, produce identical input_ids. The "
                        f"aspect is not reaching the model -- this is the thesis defect. "
                        f"Refusing to build the dataset."
                    )
                return
        inst = self.instances[0]
        alt = Instance(**{**inst.__dict__, "aspect": "zzz_probe_aspect"})
        if torch.equal(self.encode(inst)["input_ids"], self.encode(alt)["input_ids"]):
            raise AssertionError(f" GUARD FAILED ({self.encoding}): aspect does not affect input_ids.")

    def assert_aspect_is_NOT_input(self) -> None:
        """        If two different aspects of one review produced different input_ids here,
        the arm would be a weak ASC model wearing the document-level label and the
        comparison it exists to support would be meaningless. Prove the opposite,
        and refuse to build otherwise.
        """
        by_review: dict[str, list[Instance]] = {}
        for inst in self.instances:
            by_review.setdefault(inst.review_id, []).append(inst)
        for group in by_review.values():
            surfaces = {i.aspect_surface: i for i in group}
            if len(surfaces) >= 2:
                a, b = list(surfaces.values())[:2]
                if not torch.equal(self.encode(a)["input_ids"], self.encode(b)["input_ids"]):
                    raise AssertionError(
                        f"aspect_input='none' but two aspects of review {a.review_id} "
                        f"produce DIFFERENT input_ids -- the aspect is still reaching "
                        f"the model, so this is not the document-level arm.")
                return
        inst = self.instances[0]
        alt = Instance(**{**inst.__dict__, "aspect": "zzz_probe_aspect"})
        if not torch.equal(self.encode(inst)["input_ids"], self.encode(alt)["input_ids"]):
            raise AssertionError("aspect_input='none' but the aspect changes input_ids.")

    def class_counts(self) -> dict[str, int]:
        counts = {k: 0 for k in LABEL2ID}
        for inst in self.instances:
            counts[inst.sentiment] += 1
        return counts

    def class_weights(self) -> torch.Tensor:
        """w_c = N / (C * n_c), ordered by label id. Used by WeightedCE and Focal."""
        counts = self.class_counts()
        n, c = len(self.instances), len(LABEL2ID)
        return torch.tensor(
            [n / (c * max(counts[ID2LABEL[i]], 1)) for i in range(c)], dtype=torch.float,
        )
