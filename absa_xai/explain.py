"""THE ONE ENCODING PATH
    Every forward pass in this module, including the ~1,500 perturbed forwards an
    explainer needs per instance, is built by `absa_xai.encoding.encode`. There is
    deliberately no second tokenisation path here: a masked review that reached the
    model through a different encoder than the unmasked one would make every
    sufficiency/comprehensiveness number a comparison of two instruments.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from absa_xai import encoding as ENC
from absa_xai.dataset import IMPLICIT_TOKEN, Instance

WORD_SPLIT_PATTERN = r"\s+"

EXPLAINERS = ("shap", "lime", "ig", "random")

DEGEN_ABS_EPS = 1e-12
DEGEN_REL_EPS = 1e-9
DEGEN_REL_SCALE_FLOOR = 1.0
ONEHOT_REL_FLOOR = 0.01

G7B_COLUMNS: tuple[str, ...] = (
    "instance_id", "explainer", "n_words", "max_abs", "spread",
    "n_exact_zero", "frac_exact_zero", "n_carrying_1pct",
    "participation_ratio", "participation_ratio_frac",
    "all_zero", "constant", "effective_onehot", "non_degenerate",
    "n_non_finite", "mass_on_invisible", "n_invisible_words",
    "mass_on_invisible_invariant", "n_invisible_words_invariant", "aligned",
)


def derive_seed(seed: int, *parts: str) -> int:
    """
    A stable 63-bit seed from a base seed and string parts.

    blake2b, NOT the builtin `hash`: CPython randomises `str.__hash__` per
    process, and this project has already lost a gate to exactly that
    (G6's foil selection iterated a `set` of `str`; five interpreters produced
    five foil sets while every recorded number looked stable). Anything that
    seeds an explainer must survive a process boundary.
    """
    h = hashlib.blake2b("|".join((str(seed),) + parts).encode("utf-8"), digest_size=8)
    return int.from_bytes(h.digest(), "big") >> 1


@dataclass
class WordSpace:
    """
    The whitespace words of one review, plus the renderers every perturbation in
    this project uses.

    `roundtrip_ok` is the assertion that " ".join(words) == text. It holds for all
    16,491 train+val rows of EduRABSA (no leading/trailing whitespace, no runs of
    whitespace, no tabs or newlines -- measured, not assumed), but it is checked
    per instance because if it ever fails, the rendered masked string is not the
    original string with k words replaced, and every deletion metric built on it is
    silently wrong.
    """
    text: str
    words: list[str]
    roundtrip_ok: bool

    @classmethod
    def build(cls, text: str) -> "WordSpace":
        words = text.split()
        return cls(text=text, words=words, roundtrip_ok=(" ".join(words) == text))

    def __len__(self) -> int:
        return len(self.words)

    def render_mask(self, masked: Sequence[int], mask_token: str) -> str:
        """Replace each masked word position with `mask_token`, one for one."""
        m = {int(i) for i in masked}
        return " ".join(mask_token if i in m else w for i, w in enumerate(self.words))

    def render_delete(self, masked: Sequence[int]) -> str:
        """Drop each masked word position entirely."""
        m = {int(i) for i in masked}
        return " ".join(w for i, w in enumerate(self.words) if i not in m)

    def render_keep_only(self, keep: Sequence[int], mask_token: str) -> str:
        """Keep only `keep`; everything else becomes `mask_token` (sufficiency)."""
        k = {int(i) for i in keep}
        return " ".join(w if i in k else mask_token for i, w in enumerate(self.words))


def _check_word_alignment(observed: Sequence[str], space: WordSpace) -> tuple[bool, str]:
    """Did the third-party explainer split the text into the words we think it did?"""
    obs = [str(w).strip() for w in observed]
    if len(obs) != len(space.words):
        return False, f"n_features {len(obs)} != n_words {len(space.words)}"
    for i, (a, b) in enumerate(zip(obs, space.words)):
        if a != b:
            return False, f"feature {i} is {a!r}, word {i} is {b!r}"
    return True, "ok"


class AspectClassifier:
    """
    (review text, aspect) -> class probabilities, batched, through
    `absa_xai.encoding.encode` and nothing else.

    `implicit_placeholder` defaults to `absa_xai.dataset.IMPLICIT_TOKEN`
    ("[implicit]") and NOT to `encoding.encode`'s own default ("aspect").
    Those two modules disagree, and the training path (`dataset.py`) is the one
    that decides what the model was ever shown; explaining an instance with a
    surface form the model was never trained on would make the explanation an
    explanation of a different input. The value is carried explicitly so that it
    is visible in the config hash.
    """

    TARGET_INPUTS = ("aspect", "aspect_category", "category_only")

    def __init__(self, model, tokenizer, *, encoding: str = ENC.TEXT_PAIR,
                 max_length: int = ENC.DEFAULT_MAX_LENGTH,
                 batch_size: int = 64, device=None,
                 implicit_placeholder: str = IMPLICIT_TOKEN,
                 target_input: str = "aspect") -> None:
        import torch

        if target_input not in self.TARGET_INPUTS:
            raise ValueError(f"unknown target_input {target_input!r}; expected "
                             f"{self.TARGET_INPUTS}")
        if target_input != "aspect" and encoding != ENC.TEXT_PAIR:
            raise ValueError("the category target inputs are defined for the "
                             "text_pair encoding only (category.encode_target)")
        self.model = model
        self.tokenizer = tokenizer
        self.encoding = encoding
        self.max_length = max_length
        self.batch_size = batch_size
        self.implicit_placeholder = implicit_placeholder
        self.target_input = target_input
        self._bound_category: str | None = None
        self.device = device or next(model.parameters()).device
        self.model.eval()
        self.pass_token_type = "token_type_ids" in getattr(
            tokenizer, "model_input_names", ["input_ids", "attention_mask"])
        self.mask_token = tokenizer.mask_token
        if self.mask_token is None:
            raise ValueError(
                f"{tokenizer.__class__.__name__} has no mask_token; the mask "
                f"perturbation operator is undefined for it. Choose the delete "
                f"operator explicitly in the config rather than silently "
                f"substituting a different string.")
        self.n_forward_calls = 0
        self.n_forward_rows = 0
        self._torch = torch

    def bound_category(self, category: str | None):
        """Context manager: every view/probs/predict call inside it uses
        `category` (category modes only; a no-op for `aspect`)."""
        from contextlib import contextmanager

        @contextmanager
        def _cm():
            prev = self._bound_category
            self._bound_category = category
            try:
                yield self
            finally:
                self._bound_category = prev
        return _cm()

    def _category_for(self, category: str | None) -> str:
        cat = category if category is not None else self._bound_category
        if not (cat or "").strip():
            raise RuntimeError(
                f"AspectClassifier(target_input={self.target_input!r}) was asked for "
                f"an input with no category. Pass category= or use "
                f"`with clf.bound_category(inst.category):` -- encoding an "
                f"aspect-only input for a category checkpoint would explain an input "
                f"the model was never trained on.")
        return str(cat)

    def view(self, text: str, aspect: str | None,
             align_words: bool = True, category: str | None = None) -> ENC.TokenView:
        """
        One TokenView. `align_words=False` is used ONLY for the perturbed forward
        passes, which never read `word_of_token`; it withholds the O(tokens x words)
        offset scan and changes no token id. See `encoding.encode`.
        For `target_input='aspect'` this is exactly the pre-existing call and
        `category` is ignored.
        """
        if self.target_input == "aspect":
            return ENC.encode(self.tokenizer, text, aspect, encoding=self.encoding,
                              max_length=self.max_length,
                              implicit_placeholder=self.implicit_placeholder,
                              align_words=align_words)
        from absa_xai import category as CAT
        return CAT.encode_target(self.tokenizer, text, aspect,
                                 self._category_for(category), mode=self.target_input,
                                 max_length=self.max_length,
                                 implicit_placeholder=self.implicit_placeholder,
                                 align_words=align_words)

    @staticmethod
    def require_alignment(view: ENC.TokenView, where: str) -> ENC.TokenView:
        """Refuse to read `word_of_token` from a view that never computed it."""
        if view.meta.get("word_alignment") != "computed":
            raise RuntimeError(
                f"{where}: this TokenView was built with align_words=False, so its "
                f"word_of_token is all -1. Reading it would silently produce an "
                f"empty word-level attribution.")
        return view

    def probs(self, texts: Sequence[str], aspect: str | None,
              category: str | None = None) -> np.ndarray:
        """(n_texts, n_labels) softmax probabilities. One TokenView per text."""
        torch = self._torch
        texts = [str(t) for t in texts]
        out = np.zeros((len(texts), int(self.model.config.num_labels)), dtype=np.float64)
        pad = self.tokenizer.pad_token_id
        if pad is None:
            raise ValueError("tokenizer has no pad_token_id; cannot batch")
        for lo in range(0, len(texts), self.batch_size):
            chunk = texts[lo:lo + self.batch_size]
            views = [self.view(t, aspect, align_words=False, category=category)
                     for t in chunk]
            width = max(len(v.input_ids) for v in views)
            ids = np.full((len(views), width), pad, dtype=np.int64)
            att = np.zeros((len(views), width), dtype=np.int64)
            tti = np.zeros((len(views), width), dtype=np.int64)
            for r, v in enumerate(views):
                n = len(v.input_ids)
                ids[r, :n] = v.input_ids
                att[r, :n] = v.attention_mask
                if v.token_type_ids is not None:
                    tti[r, :n] = v.token_type_ids
            batch = {"input_ids": torch.tensor(ids, device=self.device),
                     "attention_mask": torch.tensor(att, device=self.device)}
            if self.pass_token_type:
                batch["token_type_ids"] = torch.tensor(tti, device=self.device)
            with torch.no_grad():
                logits = self.model(**batch).logits.float()
            if not torch.isfinite(logits).all():
                raise RuntimeError(
                    "non-finite logits during explanation -- refusing to attribute "
                    "a diverged model (the DeBERTa float16 defect, 2026-08-01)")
            out[lo:lo + len(chunk)] = torch.softmax(logits, dim=-1).cpu().numpy()
            self.n_forward_calls += 1
            self.n_forward_rows += len(chunk)
        return out

    def predict_one(self, text: str, aspect: str | None,
                    category: str | None = None) -> tuple[int, np.ndarray]:
        p = self.probs([text], aspect, category=category)[0]
        return int(np.argmax(p)), p

    def probs_targets(self, triples: Sequence[tuple[str, str | None, str | None]]
                      ) -> np.ndarray:
        """(n, n_labels) probabilities for (text, aspect, category) triples with
        DIFFERENT targets per row (G6t pairs). Batched like `probs`."""
        torch = self._torch
        out = np.zeros((len(triples), int(self.model.config.num_labels)), dtype=np.float64)
        pad = self.tokenizer.pad_token_id
        for lo in range(0, len(triples), self.batch_size):
            chunk = triples[lo:lo + self.batch_size]
            views = [self.view(t, a, align_words=False, category=c) for t, a, c in chunk]
            width = max(len(v.input_ids) for v in views)
            ids = np.full((len(views), width), pad, dtype=np.int64)
            att = np.zeros((len(views), width), dtype=np.int64)
            tti = np.zeros((len(views), width), dtype=np.int64)
            for r, v in enumerate(views):
                n = len(v.input_ids)
                ids[r, :n] = v.input_ids
                att[r, :n] = v.attention_mask
                if v.token_type_ids is not None:
                    tti[r, :n] = v.token_type_ids
            batch = {"input_ids": torch.tensor(ids, device=self.device),
                     "attention_mask": torch.tensor(att, device=self.device)}
            if self.pass_token_type:
                batch["token_type_ids"] = torch.tensor(tti, device=self.device)
            with torch.no_grad():
                logits = self.model(**batch).logits.float()
            if not torch.isfinite(logits).all():
                raise RuntimeError("non-finite logits")
            out[lo:lo + len(chunk)] = torch.softmax(logits, dim=-1).cpu().numpy()
            self.n_forward_calls += 1
            self.n_forward_rows += len(chunk)
        return out


@dataclass
class Attribution:
    instance_id: str
    explainer: str
    seed: int
    n_words: int
    scores: list[float]
    pred: int
    pred_prob: float
    elapsed_s: float
    n_forward_rows: int
    aligned: bool
    align_note: str
    meta: dict[str, Any] = field(default_factory=dict)

    def array(self) -> np.ndarray:
        return np.asarray(self.scores, dtype=np.float64)


def _word_masker(mask_token: str, collapse: bool):
    """
    `shap.maskers.Text` with its string reconstruction repaired.

        the lecturer was really great this term
        mask "really"  ->  'the lecturer was <mask>great this term'

    and `re.sub(r"[\\s]+", " ", out)` cannot repair it because there is no
    whitespace left to collapse. It is not cosmetic. On roberta-base
    '<mask> great' tokenises as [<mask>, Ġgreat] = [50264, 372] while
    '<mask>great' tokenises as [<mask>, great] = [50264, 12338]: a DIFFERENT
    token. So every SHAP perturbation silently corrupted the word after every
    masked word, and the measured effect of masking word i was contaminated by an
    unintended change to word i+1. Attribution then smears across adjacent pairs
    -- on a probe where exactly one word carried the whole signal, SHAP split the
    credit 0.35/0.35 between that word and its left neighbour at every budget and
    every `fixed_context`, while LIME (whose `IndexedString.inverse_removing`
    keeps the separators as their own list elements) isolated it correctly.

    The repair keeps the parent's partition tree -- the clustering over whitespace
    words is what makes this Partition/Owen rather than KernelSHAP -- and replaces
    only the rendering, with exactly `WordSpace.render_mask`. That also buys a
    property worth having on its own: SHAP's perturbation operator and the
    faithfulness perturbation operator become the same function, so a
    sufficiency/comprehensiveness curve is not comparing two different maskings.
    """
    import shap

    class _WordMasker(shap.maskers.Text):
        def __call__(self, mask, s):
            mask = self._standardize_mask(mask, s)
            self._update_s_cache(s)
            words = str(s).split()
            if len(words) != len(mask):
                return super().__call__(mask, s)
            out = " ".join(w if m else self.mask_token
                           for w, m in zip(words, mask))
            return (np.array([out]),)

    if collapse:
        raise ValueError(
            "collapse_mask_token=True is NOT implemented by explain._word_masker: "
            "the override renders exactly WordSpace.render_mask (one mask token "
            "per masked word, spaces preserved) and ignores collapsing. Set it "
            "false, or implement collapsing in the override -- do not let a "
            "record claim a perturbation operator that never ran.")
    m = _WordMasker(WORD_SPLIT_PATTERN, mask_token=mask_token,
                    collapse_mask_token=collapse)
    if m.keep_prefix or m.keep_suffix:
        raise RuntimeError(
            f"the whitespace masker reports keep_prefix={m.keep_prefix} "
            f"keep_suffix={m.keep_suffix}; the word feature space assumes 0/0")
    return m


def _shap(clf: AspectClassifier, space: WordSpace, aspect: str | None, pred: int,
          seed: int, cfg: dict[str, Any]) -> tuple[np.ndarray, bool, str, dict]:
    import shap

    def fn(strings):
        return clf.probs(list(np.asarray(strings).reshape(-1)), aspect)

    mask_token = cfg.get("mask_token") or clf.mask_token
    collapse = bool(cfg.get("collapse_mask_token", False))

    if len(space) <= 1:
        if len(space) == 0:
            return np.zeros(0), True, "empty text", {"shap_single_feature_exact": True}
        p_full = clf.probs([space.text], aspect)[0][pred]
        p_masked = clf.probs([space.render_mask([0], mask_token)], aspect)[0][pred]
        return (np.array([float(p_full - p_masked)]), True, "single-feature exact",
                {"shap_single_feature_exact": True, "base_value": float(p_masked),
                 "mask_token": mask_token, "max_evals": 2,
                 "max_evals_requested": cfg.get("max_evals", "auto"),
                 "max_evals_floor_bound": 0,
                 "note": "Partition raises on a 1-feature input; the Shapley value "
                         "is f(x) - f(x masked) exactly, so it is computed directly"})

    masker = _word_masker(mask_token, collapse)
    explainer = shap.explainers.Partition(fn, masker, silent=True)
    max_evals = cfg.get("max_evals", "auto")
    requested = max_evals
    if isinstance(max_evals, (int, float)):
        max_evals = int(max(int(max_evals), 2 * max(len(space), 1) + 1))
    sv = explainer([space.text], max_evals=max_evals,
                   fixed_context=cfg.get("fixed_context", None),
                   batch_size=cfg.get("batch_size", "auto"), silent=True)
    vals = np.asarray(sv.values[0])
    aligned, note = _check_word_alignment(list(sv.data[0]), space)
    col = vals if vals.ndim == 1 else vals[:, pred]
    meta = {"max_evals": max_evals,
            "max_evals_requested": requested,
            "max_evals_floor_bound": int(isinstance(requested, (int, float))
                                         and int(max_evals) > int(requested)),
            "fixed_context": cfg.get("fixed_context", None),
            "base_value": float(np.asarray(sv.base_values[0]).reshape(-1)[pred]),
            "mask_token": mask_token, "collapse_mask_token": collapse}
    if not aligned:
        return np.zeros(len(space)), False, note, meta
    return np.asarray(col, dtype=np.float64), True, note, meta


def _lime(clf: AspectClassifier, space: WordSpace, aspect: str | None, pred: int,
          seed: int, cfg: dict[str, Any]) -> tuple[np.ndarray, bool, str, dict]:
    from lime.lime_text import LimeTextExplainer

    def fn(strings):
        return clf.probs(list(strings), aspect)

    mask_token = cfg.get("mask_token") or clf.mask_token
    expl = LimeTextExplainer(
        class_names=[str(i) for i in range(int(clf.model.config.num_labels))],
        split_expression=WORD_SPLIT_PATTERN,
        bow=False,
        mask_string=mask_token,
        kernel_width=float(cfg.get("kernel_width", 25)),
        random_state=int(seed % (2 ** 32)),
    )
    exp = expl.explain_instance(
        space.text, fn, labels=(pred,),
        num_features=max(len(space), 1),
        num_samples=int(cfg.get("num_samples", 1000)),
        distance_metric=cfg.get("distance_metric", "cosine"),
    )
    idx_str = exp.domain_mapper.indexed_string
    aligned, note = _check_word_alignment(list(idx_str.inverse_vocab), space)
    scores = np.zeros(len(space), dtype=np.float64)
    if exp.score is None:
        r2 = None
    elif np.isscalar(exp.score):
        r2 = exp.score
    else:
        r2 = exp.score[pred]
    meta = {"num_samples": int(cfg.get("num_samples", 1000)),
            "kernel_width": float(cfg.get("kernel_width", 25)), "bow": False,
            "mask_token": mask_token,
            "intercept": float(exp.intercept[pred]),
            "surrogate_r2": None if r2 is None else float(r2)}
    if not aligned:
        return scores, False, note, meta
    for fid, w in exp.as_map()[pred]:
        scores[int(fid)] = float(w)
    return scores, True, note, meta


IG_DEFAULT_METHOD = "gausslegendre"


def ig_token_attributions(clf: AspectClassifier, view: ENC.TokenView, pred: int,
                          cfg: dict[str, Any]) -> dict[str, Any]:
    import torch
    from captum.attr import LayerIntegratedGradients

    ids = torch.tensor([view.input_ids], device=clf.device)
    att = torch.tensor([view.attention_mask], device=clf.device)
    tti = (torch.tensor([view.token_type_ids], device=clf.device)
           if (view.token_type_ids is not None and clf.pass_token_type) else None)

    base_token = cfg.get("baseline_token_id")
    if base_token is None:
        base_token = clf.tokenizer.mask_token_id
    baseline_ids = [list(view.input_ids)]
    special = set(clf.tokenizer.all_special_ids or [])
    for k in view.text_positions:
        if view.input_ids[k] not in special:
            baseline_ids[0][k] = int(base_token)
    base = torch.tensor(baseline_ids, device=clf.device)

    def forward(input_ids, attention_mask, token_type_ids=None):
        kw = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kw["token_type_ids"] = token_type_ids
        return torch.softmax(clf.model(**kw).logits.float(), dim=-1)

    lig = LayerIntegratedGradients(forward, clf.model.get_input_embeddings())
    add_args = (att, tti) if tti is not None else (att,)
    method = str(cfg.get("method", IG_DEFAULT_METHOD))
    attr, delta = lig.attribute(
        inputs=ids, baselines=base, additional_forward_args=add_args,
        target=int(pred), n_steps=int(cfg.get("n_steps", 50)), method=method,
        internal_batch_size=int(cfg.get("internal_batch_size", 16)),
        return_convergence_delta=True,
    )
    tok = attr.sum(dim=-1).squeeze(0).detach().cpu().numpy().astype(np.float64)
    conv_delta = float(np.asarray(delta.detach().cpu().numpy()).reshape(-1)[0])
    return {"tok": tok, "delta": conv_delta, "baseline_ids": baseline_ids[0],
            "base_token": int(base_token), "method": method,
            "n_steps": int(cfg.get("n_steps", 50)),
            "attr_dtype": str(attr.dtype), "forward": forward,
            "ids": ids, "base": base, "add_args": add_args}


def _ig(clf: AspectClassifier, space: WordSpace, aspect: str | None, pred: int,
        seed: int, cfg: dict[str, Any]) -> tuple[np.ndarray, bool, str, dict]:
    import torch

    view = clf.require_alignment(clf.view(space.text, aspect), "_ig")
    r = ig_token_attributions(clf, view, pred, cfg)
    tok, conv_delta, base_token = r["tok"], r["delta"], r["base_token"]
    with torch.no_grad():
        f_x = float(r["forward"](r["ids"], *r["add_args"])[0, pred])
        f_b = float(r["forward"](r["base"], *r["add_args"])[0, pred])

    scores = np.zeros(len(space), dtype=np.float64)
    for pos, wi in zip(view.text_positions, view.word_of_token):
        if 0 <= wi < len(space):
            scores[wi] += float(tok[pos])
    meta = {"n_steps": int(cfg.get("n_steps", 50)),
            "ig_method": r["method"],
            "ig_convergence_delta": conv_delta,
            "ig_convergence_delta_abs": abs(conv_delta),
            "baseline_token_id": int(base_token),
            "ig_attr_dtype": r["attr_dtype"],
            "ig_F_x": f_x, "ig_F_baseline": f_b,
            "ig_sum_all_positions": float(np.sum(tok)),
            "ig_sum_words": float(np.sum(scores)),
            "baseline": "mask token over review-text positions; specials and the "
                        "aspect segment held fixed",
            "n_text_positions": len(view.text_positions),
            "truncated": bool(view.meta.get("truncated"))}
    return scores, True, "ok", meta


def _random(clf: AspectClassifier, space: WordSpace, aspect: str | None, pred: int,
            seed: int, cfg: dict[str, Any]) -> tuple[np.ndarray, bool, str, dict]:
    """
    The mandatory control. Uniform on [-1, 1) over the SAME word feature space, so
    every top-k rule, every mask rendering and every gate that runs on shap/lime/ig
    runs on this unchanged. A control that took a shortcut here would be a control
    of a different pipeline.
    """
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=len(space)), True, "ok", {"dist": "uniform(-1,1)"}


def random_draw_seed(base_seed: int, draw: int, instance_id: str) -> int:
    return derive_seed(derive_seed(int(base_seed), "control_draw", str(int(draw))),
                       str(instance_id), "random")


def random_draw_scores(base_seed: int, draw: int, instance_id: str,
                       n_words: int) -> np.ndarray:
    """Draw `draw` of the random control WITHOUT a model call: bit-identical to
    `explain_instance(clf, inst, 'random', seed=derive_seed(base, 'control_draw',
    str(draw))).scores` (asserted in tests/test_revision_round.py). The control is
    model-independent, so the 50 predict forwards `explain_instance` would spend
    per instance buy nothing."""
    rng = np.random.default_rng(random_draw_seed(base_seed, draw, instance_id))
    return rng.uniform(-1.0, 1.0, size=int(n_words))


_DISPATCH: dict[str, Callable[..., tuple[np.ndarray, bool, str, dict]]] = {
    "shap": _shap, "lime": _lime, "ig": _ig, "random": _random,
}


def explain_instance(clf: AspectClassifier, inst: Instance, explainer: str, *,
                     seed: int, cfg: dict[str, Any] | None = None) -> Attribution:
    """One (instance, explainer) attribution over whitespace words."""
    if explainer not in _DISPATCH:
        raise ValueError(f"unknown explainer {explainer!r}; expected {EXPLAINERS}")
    target_input = getattr(clf, "target_input", "aspect")
    if target_input == "category_only":
        raise ValueError(
            "explain_instance: a category_only checkpoint has no review in its input "
            "(category.encode_target: text_positions is empty), so no word-level "
            "attribution is defined for it. Refusing rather than returning zeros.")
    if target_input != "aspect":
        with clf.bound_category(inst.category):
            return _explain_instance(clf, inst, explainer, seed=seed, cfg=cfg)
    return _explain_instance(clf, inst, explainer, seed=seed, cfg=cfg)


def _explain_instance(clf: AspectClassifier, inst: Instance, explainer: str, *,
                      seed: int, cfg: dict[str, Any] | None = None) -> Attribution:
    cfg = dict(cfg or {})
    space = WordSpace.build(inst.text)
    if not space.roundtrip_ok:
        raise ValueError(
            f"{inst.instance_id}: ' '.join(text.split()) != text, so a rendered "
            f"perturbation is not the original text with words replaced. Refusing "
            f"to attribute; normalise the text upstream and record that you did.")
    pred, probs = clf.predict_one(inst.text, inst.aspect)
    before = clf.n_forward_rows
    inst_seed = derive_seed(seed, inst.instance_id, explainer)
    t0 = time.perf_counter()
    scores, aligned, note, meta = _DISPATCH[explainer](
        clf, space, inst.aspect, pred, inst_seed, cfg)
    elapsed = time.perf_counter() - t0
    if len(scores) != len(space):
        raise RuntimeError(
            f"{explainer} returned {len(scores)} scores for {len(space)} words")
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size and not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise RuntimeError(
            f"{explainer} returned {n_bad}/{arr.size} non-finite attribution "
            f"scores on {inst.instance_id}. Refusing to record an attribution "
            f"that cannot be ranked.")
    return Attribution(
        instance_id=inst.instance_id, explainer=explainer, seed=inst_seed,
        n_words=len(space), scores=[float(x) for x in scores], pred=pred,
        pred_prob=float(probs[pred]), elapsed_s=elapsed,
        n_forward_rows=clf.n_forward_rows - before,
        aligned=aligned, align_note=note,
        meta={**meta, "base_seed": seed, "is_implicit": inst.is_implicit_aspect},
    )


def maskable_words(clf: AspectClassifier, inst: Instance, space: WordSpace,
                   exclude_aspect: bool) -> list[int]:
    """
    Which word positions a faithfulness metric is allowed to perturb.

    Known limitation, recorded rather than hidden: `encoding.encode` locates the
    aspect by the FIRST case-insensitive occurrence of the aspect string in the
    text, so a repeated aspect term is only excluded at its first occurrence.
    """
    if not exclude_aspect:
        return list(range(len(space)))
    view = clf.view(inst.text, inst.aspect, align_words=False)
    drop = set(view.aspect_word_ids)
    return [i for i in range(len(space)) if i not in drop]


def top_k(scores: np.ndarray, k: int, candidates: Sequence[int],
          by_absolute: bool = False) -> list[int]:
    """
    The k highest-scoring positions among `candidates`.
    """
    cand = list(candidates)
    if not cand:
        return []
    sc = np.asarray(scores, dtype=np.float64)
    bad = [int(i) for i in cand if not np.isfinite(sc[i])]
    if bad:
        raise ValueError(
            f"top_k: {len(bad)} of {len(cand)} candidate scores are non-finite "
            f"(first at position {bad[0]}). A NaN cannot be ranked -- it would be "
            f"silently selected and the true maximum dropped. Fix the attribution, "
            f"do not rank it.")
    key = (lambda i: (-abs(sc[i]), i)) if by_absolute else (lambda i: (-sc[i], i))
    return sorted(cand, key=key)[:max(int(k), 0)]


def g7a_masking_operability(clf: AspectClassifier, inst: Instance,
                            attr: Attribution, ks: Sequence[int], *,
                            exclude_aspect: bool = True,
                            operator: str = "mask",
                            by_absolute: bool = False) -> list[dict[str, Any]]:
    """
    Does top-k masking actually change what the model is given?

    A faithfulness curve is only about the explanation if the perturbation reaches
    the model. Three ways it does not, all measured here rather than assumed:

      * `no_candidates`   -- the maskable set is empty (every word is aspect span);
      * `k_ge_n_maskable` -- k is at least the number of maskable words, so top-k is
                             "the whole review" and the metric degenerates to the
                             empty-input prior for every explainer at once, which
                             makes explainers indistinguishable BY CONSTRUCTION;
      * `invisible`       -- the chosen words lie beyond `max_length` truncation, so
                             masking them leaves `input_ids` byte-identical.

    `changed` is decided by comparing input_ids, not by trusting the renderer.
    """
    space = WordSpace.build(inst.text)
    cand = maskable_words(clf, inst, space, exclude_aspect)
    base_view = clf.require_alignment(clf.view(inst.text, inst.aspect),
                                      "g7a_masking_operability")
    base_ids = list(base_view.input_ids)
    visible = {wi for wi in base_view.word_of_token if wi >= 0}
    scores = attr.array()
    rows = []
    for k in ks:
        sel = top_k(scores, k, cand, by_absolute=by_absolute)
        if operator == "mask":
            new_text = space.render_mask(sel, clf.mask_token)
        elif operator == "delete":
            new_text = space.render_delete(sel)
        else:
            raise ValueError(f"unknown perturbation operator {operator!r}")
        new_ids = list(clf.view(new_text, inst.aspect, align_words=False).input_ids)
        rows.append({
            "instance_id": inst.instance_id, "explainer": attr.explainer,
            "operator": operator, "exclude_aspect": int(exclude_aspect), "k": int(k),
            "n_words": len(space), "n_maskable": len(cand), "n_selected": len(sel),
            "changed": int(new_ids != base_ids),
            "no_candidates": int(len(cand) == 0),
            "k_ge_n_maskable": int(k >= len(cand)),
            "n_selected_invisible": sum(1 for i in sel if i not in visible),
            "all_selected_invisible": int(bool(sel) and all(i not in visible for i in sel)),
        })
    return rows


def g7b_non_degeneracy(attr: Attribution, visible_words: set[int] | None = None,
                       invariant_visible_words: set[int] | None = None,
                       invariant_meta: dict[str, Any] | None = None,
                       ) -> dict[str, Any]:
    """
    Is |attribution| non-degenerate on this instance?

    Degenerate in three separable senses, each reported on its own because they
    have different causes and different repairs:

      all_zero         every score is numerically zero -- the explainer produced
                       nothing (a dead gradient, or a Partition budget that never
                       split a single feature);
      constant         every score is the same -- the explainer ranks nothing, so
                       top-k is decided entirely by the tie-break;
      effective_onehot exactly one word holds >= 1% of the maximum magnitude --
                       the ranking exists but carries one bit, and top-5 vs top-20
                       then differ only in which zeros they add.

    Also reported, and the statistic that actually discriminates:
      `participation_ratio_frac` -- (sum|a|)^2 / (n * sum a^2), i.e. the effective
      number of contributing words as a fraction of the review length. Scale-free,
      so it is comparable across explainers, and it SEPARATES them from the random
      control where `non_degenerate` does not. See the G7b note below.

      `mass_on_invisible_invariant` share of |attribution| on words invisible under
                                    EVERY coalition the mask operator can draw
                                    (`coalition_invariant_visible_words`). Those
                                    words genuinely have exactly zero causal effect
                                    under this operator, so this one IS a null with
                                    a known ground truth -- at the price of a much
                                    smaller population.
    """
    if invariant_visible_words is not None:
        if invariant_meta is None:
            raise ValueError(
                "g7b_non_degeneracy: `invariant_visible_words` was given without "
                "`invariant_meta`. The invariant-invisible set is defined only "
                "for a specific perturbation operator; pass the `meta` dict that "
                "coalition_invariant_visible_words returned beside it, so the "
                "operator can be checked rather than assumed.")
        op = str(invariant_meta.get("operator"))
        if op != "mask":
            raise ValueError(
                f"g7b_non_degeneracy: the invariant-invisible set was computed "
                f"under operator {op!r}, but the bound that makes it a "
                f"zero-causal-effect null holds for 'mask' ONLY. Under 'delete' a "
                f"removed word costs zero tokens, so earlier words pull almost "
                f"anything back inside max_length and essentially nothing is "
                f"invariantly invisible. Refusing to compute "
                f"`mass_on_invisible_invariant` against a null that does not hold.")
    a = attr.array()
    n = a.size
    if n == 0:
        return {**{k: None for k in G7B_COLUMNS},
                "instance_id": attr.instance_id, "explainer": attr.explainer,
                "n_words": 0, "non_degenerate": 0, "aligned": int(attr.aligned),
                "empty": 1}
    mx = float(np.max(np.abs(a)))
    spread = float(np.max(a) - np.min(a))
    all_zero = mx <= DEGEN_ABS_EPS
    constant = spread <= DEGEN_REL_EPS * max(mx, DEGEN_REL_SCALE_FLOOR)
    n_carrying = int(np.sum(np.abs(a) >= ONEHOT_REL_FLOOR * mx)) if not all_zero else 0
    onehot = (not all_zero) and n_carrying <= 1
    tot = float(np.sum(np.abs(a)))

    def _mass_on(vis: set[int] | None) -> tuple[float | None, int]:
        """(share of |attribution| outside `vis`, size of the outside set).
        """
        if vis is None:
            return None, 0
        outside = [i for i in range(n) if i not in vis]
        if not outside or tot <= 0:
            return None, len(outside)
        return float(np.sum(np.abs(a[outside]))) / tot, len(outside)

    mass_invisible, n_invisible = _mass_on(visible_words)
    mass_invariant, n_invariant = _mass_on(invariant_visible_words)
    sq = float(np.sum(a ** 2))
    part_ratio = (tot ** 2 / sq) if sq > 0 else 0.0
    return {
        "instance_id": attr.instance_id, "explainer": attr.explainer,
        "n_words": n, "max_abs": mx, "spread": spread,
        "n_exact_zero": int(np.sum(a == 0.0)),
        "frac_exact_zero": float(np.mean(a == 0.0)),
        "n_carrying_1pct": n_carrying,
        "participation_ratio": part_ratio,
        "participation_ratio_frac": part_ratio / n if n else 0.0,
        "all_zero": int(all_zero), "constant": int(constant),
        "effective_onehot": int(onehot),
        "non_degenerate": int(not (all_zero or constant or onehot)),
        "n_non_finite": int(np.sum(~np.isfinite(a))),
        "mass_on_invisible": mass_invisible,
        "n_invisible_words": n_invisible,
        "mass_on_invisible_invariant": mass_invariant,
        "n_invisible_words_invariant": n_invariant,
        "aligned": int(attr.aligned),
    }


def visible_word_set(clf: AspectClassifier, inst: Instance) -> set[int]:
    """
    Whitespace words with at least one surviving token in the UNPERTURBED input.
    """
    v = clf.require_alignment(clf.view(inst.text, inst.aspect), "visible_word_set")
    return {wi for wi in v.word_of_token if wi >= 0}


def coalition_invariant_visible_words(clf: AspectClassifier, inst: Instance,
                                      mask_token: str | None = None
                                      ) -> tuple[set[int], dict[str, Any]]:
    """
    Words that COULD be visible under at least one coalition of the mask operator,
    and the evidence for the claim. Its complement is the only defensible
    zero-causal-effect null for a masking explainer.

    THE ARGUMENT, stated so it can be attacked.
      Under the mask operator every word occupies at least one token: a masked
      word renders as exactly one `mask_token` (asserted below to be a single
      token id), an unmasked word costs one or more. So for every coalition c,
      (tokens before word i under c) >= (tokens before word i under all-masked).
      The all-masked rendering therefore MAXIMISES how far into the review the
      encoder can see, and a word with no surviving token there has no surviving
      token under ANY coalition. One extra encoding per instance, and the bound is
      exact rather than sampled.

      The converse is not claimed: a word inside the all-masked prefix is not
      guaranteed visible under a particular coalition. That asymmetry is the right
      one for a null -- we need "provably never seen", not "usually not seen".

    OPERATOR SCOPE, and it is narrow. This bound is for the MASK operator only.
    Under DELETE a masked word costs ZERO tokens, so almost every word can be made
    visible by deleting enough of its predecessors and essentially nothing is
    invariantly invisible. `meta["operator"]` records the scope; a caller that
    applies this set to a deletion metric is making a claim this function does not
    support.
    """
    mask_token = mask_token or clf.mask_token
    ids = clf.tokenizer(mask_token, add_special_tokens=False)["input_ids"]
    if len(ids) != 1:
        raise ValueError(
            f"coalition_invariant_visible_words: mask_token {mask_token!r} "
            f"tokenises to {len(ids)} tokens, so a masked word does not cost "
            f"exactly one token and the all-masked rendering is no longer the "
            f"maximum-visibility coalition. The invariant-invisible set is "
            f"undefined for this tokenizer/mask combination.")
    space = WordSpace.build(inst.text)
    all_masked = space.render_mask(range(len(space)), mask_token)
    v = clf.require_alignment(clf.view(all_masked, inst.aspect),
                              "coalition_invariant_visible_words")
    vis = {wi for wi in v.word_of_token if wi >= 0}
    meta = {"operator": "mask",
            "mask_token": mask_token,
            "n_words": len(space),
            "n_visible_unperturbed": len(visible_word_set(clf, inst)),
            "n_visible_all_masked": len(vis),
            "truncated_all_masked": bool(v.meta.get("truncated"))}
    return vis, meta
