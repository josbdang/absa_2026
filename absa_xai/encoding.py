"""
the (review text, aspect term) input encodings, and the ONE thing
every attribution method in this project needs from them: a stable, declared
index set for the REVIEW-TEXT tokens.

  TEXT_PAIR   [CLS] review [SEP] aspect [SEP]
              The review-text token positions are identical for every aspect of
              one review, because the aspect lives in a separate segment.

  MARKER      review text with the aspect span wrapped in situ, e.g.
              "... the [A] lecturer [/A] was rude ..."
              The token sequence CHANGES with the aspect, so two aspects of one
              review do not share a token index set.

That difference is not cosmetic. It is exactly why the aspect-contrastive
construction (candidate C) is well defined under TEXT_PAIR and only approximate
under MARKER: a difference of two attribution vectors is meaningless unless both
vectors index the same features. `TokenView.text_token_ids` is what a gate can
compare, and `G8d` compares it.

Nothing here is hard-coded that a config could carry: encoding name, marker
strings and max length all come in as arguments.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

TEXT_PAIR = "text_pair"
MARKER = "marker"
ENCODINGS = (TEXT_PAIR, MARKER)

DEFAULT_MARKERS = ("[A]", "[/A]")

DEFAULT_MAX_LENGTH = 256

IMPLICIT_PLACEHOLDER = "[implicit]"


@dataclass
class TokenView:
    """
    One encoded (text, aspect) instance plus the bookkeeping every attribution
    step needs.
    """
    encoding: str
    input_ids: list[int]
    attention_mask: list[int]
    token_type_ids: list[int] | None
    text_positions: list[int]
    text_token_ids: list[int]
    word_of_token: list[int]
    n_words: int
    aspect_word_ids: list[int] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


def whitespace_words(text: str) -> list[tuple[int, int, str]]:
    """[(char_start, char_end, word)] over whitespace-delimited words."""
    out, i = [], 0
    for w in text.split():
        j = text.index(w, i)
        out.append((j, j + len(w), w))
        i = j + len(w)
    return out


def _char_to_word(words: Sequence[tuple[int, int, str]], start: int, end: int) -> list[int]:
    """Whitespace-word indices overlapped by the character span [start, end)."""
    if start < 0:
        return []
    return [k for k, (ws, we, _) in enumerate(words) if ws < end and start < we]


def _is_word_char(ch: str) -> bool:
    """Alphanumeric or underscore. Deliberately NOT a regex \\w with Unicode
    surprises: this decides whether a match is embedded in a longer word."""
    return ch.isalnum() or ch == "_"


def span_occurrences(text: str, needle: str | None) -> list[tuple[int, int]]:
    """Every case-insensitive occurrence of `needle` in `text`, as [start, end).

    Overlapping occurrences are counted (the scan advances by one character, not
    by len(needle)), because the question this answers is "how many places could
    the annotation have meant", not "how many disjoint copies are there".
    """
    if not needle:
        return []
    hay, ned = text.lower(), needle.lower()
    out: list[tuple[int, int]] = []
    i = 0
    while True:
        j = hay.find(ned, i)
        if j < 0:
            return out
        out.append((j, j + len(ned)))
        i = j + 1


def is_word_boundary_match(text: str, start: int, end: int) -> bool:
    """True when [start, end) is not embedded inside a longer word."""
    if start < 0 or end > len(text) or start >= end:
        return False
    left = start == 0 or not _is_word_char(text[start - 1])
    right = end >= len(text) or not _is_word_char(text[end])
    return bool(left and right)


@dataclass(frozen=True)
class SpanMatch:

    start: int
    end: int
    mode: str
    n_occurrences: int
    n_boundary_occurrences: int

    @property
    def found(self) -> bool:
        return self.start >= 0

    def as_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "mode": self.mode,
                "n_occurrences": self.n_occurrences,
                "n_boundary_occurrences": self.n_boundary_occurrences}


SPAN_ABSENT = "absent"
SPAN_BOUNDARY = "word_boundary"
SPAN_PREFIX = "word_prefix"
SPAN_FALLBACK = "substring_fallback"


def is_word_start_match(text: str, start: int, end: int) -> bool:
    """True when [start, end) BEGINS a word, whatever follows it.
    """
    if start < 0 or end > len(text) or start >= end:
        return False
    return start == 0 or not _is_word_char(text[start - 1])


def locate_span(text: str, needle: str | None) -> SpanMatch:
    """
    Where `needle` sits in `text`: the first WHOLE-WORD occurrence; failing that
    the first occurrence that STARTS a word; failing that the first occurrence at
    all, with the fallback recorded.

        rule                     protected span is not a whole word
        first substring (old)      274   (223 train + 51 val)
        word-start-first           142   (106 train + 36 val)
        WHOLE-WORD-FIRST (this)      1   (1 train + 0 val)

        rule                     protected span overlaps the gold opinion span
        first substring (old)      35   (29 train + 6 val)
        word-start-first           26   (24 train + 2 val)
        WHOLE-WORD-FIRST (this)    21   (20 train + 1 val)

    and, restricted to the 141 instances where the two candidate rules disagree,
    7 (word-start) against 2 (whole-word-first). Whole-word-first is better on
    BOTH criteria, so this is not a trade.

    `mode` distinguishes the three cases -- `word_boundary` (a whole word),
    `word_prefix` (an inflection, chosen only when NO whole-word occurrence
    exists anywhere) and `substring_fallback` (no word-start occurrence anywhere)
    -- and the SELECTION now depends on the difference.
    """
    occ = span_occurrences(text, needle)
    if not occ:
        return SpanMatch(-1, -1, SPAN_ABSENT, 0, 0)
    n_bnd = sum(1 for a, b in occ if is_word_boundary_match(text, a, b))
    whole = [(a, b) for a, b in occ if is_word_boundary_match(text, a, b)]
    if whole:
        a, b = whole[0]
        return SpanMatch(a, b, SPAN_BOUNDARY, len(occ), n_bnd)
    starts = [(a, b) for a, b in occ if is_word_start_match(text, a, b)]
    if starts:
        a, b = starts[0]
        return SpanMatch(a, b, SPAN_PREFIX, len(occ), n_bnd)
    a, b = occ[0]
    return SpanMatch(a, b, SPAN_FALLBACK, len(occ), n_bnd)


def encode(
    tokenizer,
    text: str,
    aspect: str | None,
    *,
    encoding: str = TEXT_PAIR,
    max_length: int = DEFAULT_MAX_LENGTH,
    markers: tuple[str, str] = DEFAULT_MARKERS,
    aspect_char_span: tuple[int, int] | None = None,
    implicit_placeholder: str = IMPLICIT_PLACEHOLDER,
    align_words: bool = True,
) -> TokenView:
    """
    Encode one instance.

    When it is withheld, `word_of_token` is all -1 and `meta["word_alignment"]` is
    "skipped". Read that field before trusting `word_of_token`: a caller that takes
    the -1s for "these tokens belong to no word" would get a silently empty
    attribution rather than an error.
    """
    if encoding not in ENCODINGS:
        raise ValueError(f"unknown encoding {encoding!r}; expected one of {ENCODINGS}")
    words = whitespace_words(text)
    surface = aspect if aspect else implicit_placeholder

    if encoding == TEXT_PAIR:
        enc = tokenizer(
            text, surface, truncation="only_first", max_length=max_length,
            return_offsets_mapping=True, return_token_type_ids=True,
        )
        seq_ids = enc.sequence_ids(0) if hasattr(enc, "sequence_ids") else None
        if seq_ids is None:
            raise RuntimeError(
                "tokenizer did not return sequence ids; a fast tokenizer is required "
                "so that review-text positions can be identified exactly"
            )
        text_positions = [k for k, s in enumerate(seq_ids) if s == 0]
        marked_text = text
    else:
        if aspect_char_span is None and aspect:
            _m = locate_span(text, aspect)
            aspect_char_span = (_m.start, _m.end) if _m.found else None
        if aspect_char_span is None:
            marked_text = f"{markers[0]} {surface} {markers[1]} {text}"
        else:
            a, b = aspect_char_span
            marked_text = f"{text[:a]}{markers[0]} {text[a:b]} {markers[1]}{text[b:]}"
        enc = tokenizer(
            marked_text, truncation=True, max_length=max_length,
            return_offsets_mapping=True, return_token_type_ids=True,
        )
        seq_ids = enc.sequence_ids(0) if hasattr(enc, "sequence_ids") else None
        text_positions = [k for k, s in enumerate(seq_ids or []) if s == 0]

    offsets = enc["offset_mapping"]
    word_of_token: list[int] = []
    if not align_words:
        word_of_token = [-1] * len(text_positions)
    for k in (text_positions if align_words else ()):
        cs, ce = offsets[k]
        if ce <= cs:
            word_of_token.append(-1)
            continue
        if encoding == MARKER:
            hits = _char_to_word(whitespace_words(marked_text), cs, ce)
        else:
            hits = _char_to_word(words, cs, ce)
        word_of_token.append(hits[0] if hits else -1)

    aspect_word_ids: list[int] = []
    aspect_match = (locate_span(text, aspect) if aspect
                    else SpanMatch(-1, -1, SPAN_ABSENT, 0, 0))
    if aspect_match.found:
        aspect_word_ids = _char_to_word(
            words, aspect_match.start, aspect_match.end)

    return TokenView(
        encoding=encoding,
        input_ids=list(enc["input_ids"]),
        attention_mask=list(enc["attention_mask"]),
        token_type_ids=list(enc["token_type_ids"]) if "token_type_ids" in enc else None,
        text_positions=text_positions,
        text_token_ids=[enc["input_ids"][k] for k in text_positions],
        word_of_token=word_of_token,
        n_words=len(words) if encoding == TEXT_PAIR else len(whitespace_words(marked_text)),
        aspect_word_ids=aspect_word_ids,
        meta={"marked_text": marked_text,
              "truncated": len(enc["input_ids"]) >= max_length,
              "max_length": max_length,
              "aspect_is_implicit": not bool(aspect),
              "implicit_placeholder": implicit_placeholder if not aspect else None,
              "aspect_span_match_mode": aspect_match.mode,
              "aspect_span_word_boundary": int(
                  aspect_match.mode == SPAN_BOUNDARY),
              "aspect_span_occurrences": aspect_match.n_occurrences,
              "word_alignment": "computed" if align_words else "skipped"},
    )


def marker_positions(tokenizer, view: TokenView,
                     markers: tuple[str, str] = DEFAULT_MARKERS) -> list[int]:
    """
    Indices of the MARKER tokens inside a MARKER-encoded view.

    Note for whoever builds the marker arm: `[A]` / `[/A]` must be ADDED AS
    SPECIAL TOKENS (and the embedding matrix resized), otherwise they tokenise
    into several ordinary subwords and the leakage is spread over pieces of
    punctuation, which is both worse and harder to see.
    """
    ids = set()
    for m in markers:
        enc = tokenizer(m, add_special_tokens=False)["input_ids"]
        ids.update(enc)
    return [k for k in view.text_positions if view.input_ids[k] in ids]


def gold_word_mask(text: str, span: str | None) -> list[int]:
    return gold_word_mask_detail(text, span)[0]


def gold_word_mask_detail(text: str, span: str | None
                          ) -> tuple[list[int], SpanMatch]:
    """`gold_word_mask` plus the SpanMatch that produced it."""
    m = locate_span(text, span)
    if not m.found:
        return [], m
    return _char_to_word(whitespace_words(text), m.start, m.end), m
