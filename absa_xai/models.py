"""    also not trained: majority, SVM+TF-IDF, VADER, LLM zero-/few-shot.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from absa_xai.dataset import ID2LABEL, LABEL2ID, Instance

@dataclass(frozen=True)
class EncoderSpec:
    key: str
    hf_id: str
    family: str
    note: str
    explore: bool = False
    budget_matched: bool = True
    provenance_auditable: bool = True


ENCODERS: dict[str, EncoderSpec] = {
    "bert": EncoderSpec("bert", "bert-base-uncased", "wordpiece",
                        "the reference encoder of the thesis era"),
    "roberta": EncoderSpec("roberta", "roberta-base", "bpe",
                           "BPE; no token_type_ids -- explain.AspectClassifier "
                           "drops the key to match training"),
    "deberta": EncoderSpec("deberta", "microsoft/deberta-v3-base", "sentencepiece",
                           "SHIPS IN float16: train.py forces float32 explicitly, "
                           "because AdamW on fp16 weights produced NaN on the "
                           "first optimiser step and recorded it as a result "
                           "(2026-08-01)"),
    "distilbert": EncoderSpec("distilbert", "distilbert-base-uncased", "wordpiece",
                              "the cheap arm; also the one where a null is most "
                              "informative"),
    "absa_adapted": EncoderSpec(
        "absa_adapted", "yangheng/deberta-v3-base-absa-v1.1", "sentencepiece",
        "EXPLORE ARM. Already adapted to ABSA on other corpora, so it is "
        "NOT budget-matched to the four controlled encoders and may not be "
        "reported as if it were. Its question is whether domain pre-adaptation "
        "changes explanation faithfulness, not whether it wins on macro-F1. "
        "PROVENANCE CAVEAT: a third-party checkpoint whose training data we "
        "cannot audit -- if any EduRABSA-adjacent data were in it, an accuracy "
        "comparison is contaminated; the faithfulness question is not.",
        explore=True, budget_matched=False, provenance_auditable=False),
}


def arm_scope_flags(model_id: str) -> dict[str, Any]:
    """
    The machine-readable scope of an arm, keyed off the declared plan by HF id.
    """
    spec = next((e for e in ENCODERS.values() if e.hf_id == model_id), None)
    if spec is None:
        return {"explore": True, "budget_matched": False,
                "provenance_auditable": False, "registered": False,
                "scope_note": f"{model_id!r} is not in models.ENCODERS. Flagged "
                              f"exploratory by default: an undeclared arm does "
                              f"not get the benefit of the doubt."}
    return {"explore": bool(spec.explore),
            "budget_matched": bool(spec.budget_matched),
            "provenance_auditable": bool(spec.provenance_auditable),
            "registered": True,
            "scope_note": spec.note}

LOSSES = ("ce", "wce", "focal_g2")


class MajorityBaseline:
    """
    Predict the training-majority class for everything.

    The floor that makes every other number readable. On EduRABSA (Pos 57.6%) it
    scores accuracy ~0.58 and macro-F1 ~0.24 -- the gap between those two is the
    single clearest statement of why this paper reports macro-F1.
    """

    name = "majority"
    is_asc = False
    aspect_blind = True

    def fit(self, train: Sequence[Instance]) -> "MajorityBaseline":
        counts = np.zeros(len(LABEL2ID), dtype=int)
        for inst in train:
            counts[inst.label] += 1
        self.cls_ = int(np.argmax(counts))
        self.counts_ = counts.tolist()
        return self

    def predict_proba(self, insts: Sequence[Instance]) -> np.ndarray:
        p = np.zeros((len(insts), len(LABEL2ID)))
        p[:, self.cls_] = 1.0
        return p


class TfidfSvmBaseline:
    """
    Linear SVM over TF-IDF of the (review text, aspect term) PAIR.

    ASPECT-CONDITIONED ON PURPOSE. The obvious implementation -- TF-IDF of the
    text alone -- would be the document-level arm with a different classifier, and
    two aspect-blind floors is one floor and one wasted arm. The aspect is
    concatenated as its own feature block with a distinguishing prefix so that
    "exams" as an aspect and "exams" in the text are different features; the
    implicit placeholder is the same string the encoders are shown.

    Honest bound: a linear bag-of-n-grams cannot represent "which words describe
    THIS aspect", so this floor is expected to be weak in exactly the way that
    makes it a floor rather than a competitor. That is the point.
    """

    name = "svm_tfidf"
    is_asc = True
    aspect_blind = False

    def __init__(self, seed: int = 42, C: float = 1.0,
                 ngram_max: int = 2, min_df: int = 2) -> None:
        self.seed, self.C = seed, C
        self.ngram_max, self.min_df = ngram_max, min_df

    @staticmethod
    def _texts(insts: Sequence[Instance]) -> list[str]:
        return [f"{i.text} || ASPECT_{i.aspect_surface.replace(' ', '_')}"
                for i in insts]

    def fit(self, train: Sequence[Instance]) -> "TfidfSvmBaseline":
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        from sklearn.svm import LinearSVC

        self.pipe_ = make_pipeline(
            TfidfVectorizer(ngram_range=(1, self.ngram_max), min_df=self.min_df,
                            sublinear_tf=True, strip_accents="unicode"),
            CalibratedClassifierCV(LinearSVC(C=self.C, random_state=self.seed),
                                   cv=3, method="sigmoid"))
        self.pipe_.fit(self._texts(train), [i.label for i in train])
        return self

    def predict_proba(self, insts: Sequence[Instance]) -> np.ndarray:
        proba = self.pipe_.predict_proba(self._texts(insts))
        out = np.zeros((len(insts), len(LABEL2ID)))
        for j, c in enumerate(self.pipe_.classes_):
            out[:, int(c)] = proba[:, j]
        return out


class VaderBaseline:
    """    It answers one question and no other: how much of EduRABSA's polarity is
    carried by review-level lexical sentiment, with no aspect and no learning? A
    reader who sees it beside the encoders without the label would read it as a
    weak ASC baseline, which it is not -- it cannot be, because it never sees the
    aspect.

    Thresholds are the author's published defaults (compound >= 0.05 Positive,
    <= -0.05 Negative, else Neutral). They are NOT tuned on our data: tuning a
    floor makes it a model, and a tuned floor on validation would then need its
    own selection story.
    """

    name = "vader"
    is_asc = False
    aspect_blind = True
    POS_T, NEG_T = 0.05, -0.05

    def fit(self, train: Sequence[Instance]) -> "VaderBaseline":
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        except ImportError as exc:
            raise ImportError(
                "the VADER floor needs `vaderSentiment` (MIT licence, ships its "
                "own lexicon, no download at run time). It is NOT in "
                "requirements.txt: adding a dependency is a deliberate decision. Pin "
                "`vaderSentiment==3.3.2` and re-run, or drop the arm from the "
                "config -- do not let it disappear silently.") from exc
        self.an_ = SentimentIntensityAnalyzer()
        return self

    def predict_proba(self, insts: Sequence[Instance]) -> np.ndarray:
        out = np.zeros((len(insts), len(LABEL2ID)))
        for r, inst in enumerate(insts):
            c = self.an_.polarity_scores(inst.text)["compound"]
            lab = ("Pos" if c >= self.POS_T else "Neg" if c <= self.NEG_T else "Neu")
            out[r, LABEL2ID[lab]] = 1.0
        return out


NONNEURAL = {"majority": MajorityBaseline, "svm_tfidf": TfidfSvmBaseline,
             "vader": VaderBaseline}


@dataclass
class DecisionRule:
    """A fitted post-hoc adjustment, plus everything needed to audit it."""
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    val_macro_f1: float = float("nan")
    fitted_on: str = "validation"
    grid_size: int = 0
    candidates: list[dict[str, Any]] = field(default_factory=list)

    def apply(self, probs: np.ndarray) -> np.ndarray:
        return apply_decision_rule(probs, self)


def _macro_f1(y_true, y_pred) -> float:
    from absa_xai import metrics as M
    return M.macro_f1(y_true, y_pred)


def apply_decision_rule(probs: np.ndarray, rule: DecisionRule) -> np.ndarray:
    """Predicted label ids under a fitted rule. Pure; no state, no fitting."""
    p = np.asarray(probs, dtype=np.float64)
    if not np.isfinite(p).all():
        raise ValueError("apply_decision_rule: non-finite probabilities")
    if rule.kind == "argmax":
        return p.argmax(1)
    logp = np.log(np.clip(p, 1e-12, 1.0))
    if rule.kind == "prior_correction":
        prior = np.asarray(rule.params["train_prior"], dtype=np.float64)
        tau = float(rule.params["tau"])
        return (logp - tau * np.log(np.clip(prior, 1e-12, 1.0))).argmax(1)
    if rule.kind == "class_offsets":
        return (logp + np.asarray(rule.params["offsets"], dtype=np.float64)).argmax(1)
    raise ValueError(f"unknown decision rule {rule.kind!r}")


def fit_decision_rule(val_probs: np.ndarray, val_labels: Sequence[int],
                      train_labels: Sequence[int],
                      tau_grid: Sequence[float] = tuple(np.round(np.arange(0.0, 1.01, 0.05), 2)),
                      offset_grid: Sequence[float] = (-1.5, -1.0, -0.5, -0.25, 0.0,
                                                      0.25, 0.5, 1.0, 1.5, 2.0),
                      rounds: int = 3) -> DecisionRule:
    """    TWO FAMILIES, ONE SELECTION RULE, BOTH DECLARED BEFORE THE DATA:

    SELECTION: the higher validation macro-F1 wins; **ties (< 1e-6) go to
    prior_correction**, the simpler family. Declared here rather than decided
    later, because "we tried both and reported the better one" with no rule is how
    a decision rule becomes a garden of forking paths. Every candidate's score is
    returned in `candidates`, so the choice is auditable and the reader can see
    how flat the surface was.
    """
    p = np.asarray(val_probs, dtype=np.float64)
    y = np.asarray(val_labels, dtype=int)
    if p.ndim != 2 or p.shape[0] != y.shape[0]:
        raise ValueError(f"shape mismatch: probs {p.shape}, labels {y.shape}")
    if not np.isfinite(p).all():
        raise ValueError("fit_decision_rule: non-finite validation probabilities")
    n_cls = p.shape[1]
    counts = np.bincount(np.asarray(train_labels, dtype=int), minlength=n_cls)
    prior = counts / max(counts.sum(), 1)
    logp = np.log(np.clip(p, 1e-12, 1.0))
    log_prior = np.log(np.clip(prior, 1e-12, 1.0))

    candidates: list[dict[str, Any]] = []

    base = _macro_f1(y, logp.argmax(1))
    candidates.append({"kind": "argmax", "val_macro_f1": base})

    best_tau, best_tau_f1 = 0.0, -1.0
    for tau in tau_grid:
        f1 = _macro_f1(y, (logp - float(tau) * log_prior).argmax(1))
        candidates.append({"kind": "prior_correction", "tau": float(tau),
                           "val_macro_f1": f1})
        if f1 > best_tau_f1:
            best_tau, best_tau_f1 = float(tau), f1

    offsets = np.zeros(n_cls)
    best_off_f1 = _macro_f1(y, (logp + offsets).argmax(1))
    for _ in range(int(rounds)):
        improved = False
        for c in range(n_cls):
            for b in offset_grid:
                trial = offsets.copy()
                trial[c] = float(b)
                f1 = _macro_f1(y, (logp + trial).argmax(1))
                if f1 > best_off_f1 + 1e-12:
                    offsets, best_off_f1, improved = trial, f1, True
        if not improved:
            break
    candidates.append({"kind": "class_offsets", "offsets": offsets.tolist(),
                       "val_macro_f1": best_off_f1})

    if best_off_f1 > best_tau_f1 + 1e-6:
        return DecisionRule("class_offsets", {"offsets": offsets.tolist()},
                            best_off_f1, grid_size=len(candidates),
                            candidates=candidates)
    return DecisionRule("prior_correction",
                        {"tau": best_tau, "train_prior": prior.tolist()},
                        best_tau_f1, grid_size=len(candidates), candidates=candidates)


@dataclass(frozen=True)
class ArmSpec:
    key: str
    kind: str
    is_asc: bool
    aspect_blind: bool
    trained: bool
    seeds: int
    note: str


def r1_arm_manifest(seeds: int = 5) -> list[ArmSpec]:
    arms: list[ArmSpec] = []
    for enc in ("bert", "roberta", "deberta", "distilbert"):
        for loss in LOSSES:
            arms.append(ArmSpec(f"{enc}_{loss}", "encoder", True, False, True, seeds,
                                f"{ENCODERS[enc].hf_id} / {loss}"))
        arms.append(ArmSpec(f"{enc}_threshold", "posthoc", True, False, False, seeds,
                            "post-hoc decision rule over the CE checkpoint; "
                            "NOT a training run"))
    arms.append(ArmSpec("roberta_doclevel", "encoder", False, True, True, seeds,
                        "document-level reference arm: review text only"))
    arms.append(ArmSpec("absa_adapted_ce", "encoder", True, False, True, seeds,
                        "EXPLORE; not budget-matched"))
    arms.append(ArmSpec("majority", "nonneural", False, True, False, 1, "floor"))
    arms.append(ArmSpec("svm_tfidf", "nonneural", True, False, False, seeds,
                        "floor over the (text, aspect) pair"))
    arms.append(ArmSpec("vader", "nonneural", False, True, False, 1,
                        "ASPECT-BLIND floor, never a fair comparator"))
    arms.append(ArmSpec("llm_zeroshot", "llm", True, False, False, 1, "prompted LLM baseline"))
    arms.append(ArmSpec("llm_fewshot", "llm", True, False, False, 1, "prompted LLM baseline"))
    return arms


def r1_training_runs(seeds: int = 5, hp_grid: int = 4) -> dict[str, int]:
    """
    The run count, derived rather than asserted.

    `hp_grid` is the number of (lr, batch) cells in the per-MODEL hyper-parameter
    selection phase (lr {2e-5, 3e-5} x batch {16, 32} = 4), run at ONE seed, per
    model -- not per model x loss, which would multiply the selection cost by 3
    for a choice the loss does not change.
    """
    models = 4
    trained_arms = [a for a in r1_arm_manifest(seeds) if a.trained]
    return {
        "hp_selection_runs": models * hp_grid,
        "headline_runs": sum(a.seeds for a in trained_arms),
        "trained_arms": len(trained_arms),
        "total_training_runs": models * hp_grid + sum(a.seeds for a in trained_arms),
    }
