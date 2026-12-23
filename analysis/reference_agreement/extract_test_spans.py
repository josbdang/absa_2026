"""WHAT IS NOT KEPT: sentiment, label_id, category, is_collision (label-derived), the raw
opinion / aspect strings. Test LABELS are not read for any purpose here; the label columns
exist in the file and are dropped at parse time without being used.

Run once:  .venv\\Scripts\\python.exe analysis\\reference_agreement\\extract_test_spans.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C

from absa_xai import seal as SEAL
from absa_xai.encoding import (IMPLICIT_PLACEHOLDER, _char_to_word,
                              gold_word_mask_detail, locate_span, whitespace_words)
from absa_xai.explain import WordSpace

TEST_CSV = (C.ROOT / "data" / "processed" / "test.csv").resolve()
REASON = ("read-only extraction of the annotated test opinion spans for the "
          "union-of-spans plausibility re-score; no model, threshold or selection is "
          "tuned on it.")
KEEP = ("instance_id", "review_id", "text", "aspect", "opinion", "is_implicit_aspect",
        "collision_group_id")
EXPECTED_N = 10537


def lower_key(s: str) -> str:
    """Approximation of an uncased WordPiece normaliser: NFD, drop combining marks, lower()."""
    return "".join(ch for ch in unicodedata.normalize("NFD", s)
                   if unicodedata.category(ch) != "Mn").lower()




def main() -> int:
    if C.SPANS_JSONL.exists() or C.SPANS_RECORD.exists():
        print(f"REFUSED: {C.SPANS_JSONL} already exists; delete it to extract again.",
              file=sys.stderr)
        return 2
    C.SPAN_DIR.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    others = tuple(p for p in SEAL.ALL_SEALED_PATHS if Path(p).resolve() != TEST_CSV)
    out_rows = []
    with SEAL.SealGuard(sealed=others):
        with SEAL.SealGuard(sealed=(TEST_CSV,), allow=True, reason=REASON) as guard:
            sha_before = C.sha256_file(TEST_CSV)
            with open(TEST_CSV, newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                missing = [k for k in KEEP if k not in (reader.fieldnames or [])]
                if missing:
                    raise RuntimeError(f"test.csv lacks columns {missing}")
                for r in reader:
                    rr = {k: r[k] for k in KEEP}
                    out_rows.append(rr)
            sha_after = C.sha256_file(TEST_CSV)
            openings = list(guard.openings)

    if sha_before != sha_after:
        raise RuntimeError("test.csv changed during the extraction")
    if len(out_rows) != EXPECTED_N:
        raise RuntimeError(f"expected {EXPECTED_N} test rows, read {len(out_rows)}")

    records = []
    seen = set()
    for r in out_rows:
        iid = r["instance_id"]
        if iid in seen:
            raise RuntimeError(f"duplicate instance_id {iid}")
        seen.add(iid)
        text = r["text"]
        aspect = r["aspect"] or None
        opinion = r["opinion"] or None
        is_impl = r["is_implicit_aspect"] == "1"
        if is_impl != (aspect is None):
            raise RuntimeError(f"{iid}: is_implicit_aspect disagrees with the empty aspect")
        if aspect == IMPLICIT_PLACEHOLDER:
            raise RuntimeError(f"{iid}: an explicit aspect equals the implicit placeholder")
        space = WordSpace.build(text)
        gold, gm = gold_word_mask_detail(text, opinion)
        am = locate_span(text, aspect) if aspect else None
        aspect_ids = (_char_to_word(whitespace_words(text), am.start, am.end)
                      if am is not None and am.found else [])
        surface = aspect if aspect else IMPLICIT_PLACEHOLDER
        records.append({
            "instance_id": iid,
            "review_id": r["review_id"],
            "is_implicit": int(is_impl),
            "input_key_sha256": C.input_key(text, aspect),
            "input_key_lower_sha256": hashlib.sha256(json.dumps(
                [lower_key(text), lower_key(surface)], ensure_ascii=False).encode("utf-8")
            ).hexdigest(),
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "pipeline_collision_group_id": int(r["collision_group_id"]),
            "n_words": len(space),
            "roundtrip_ok": int(space.roundtrip_ok),
            "words": space.words,
            "has_gold_annotation": int(bool((opinion or "").strip())),
            "gold_word_ids": [int(i) for i in gold],
            "gold_match_mode": gm.mode,
            "gold_n_occurrences": int(gm.n_occurrences),
            "aspect_word_ids": [int(i) for i in aspect_ids],
            "aspect_match_mode": (am.mode if am is not None else "implicit"),
        })
    del out_rows

    with open(C.SPANS_JSONL, "w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out_sha = C.sha256_file(C.SPANS_JSONL)
    finished = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record = {
        "script": Path(__file__).resolve().relative_to(C.ROOT).as_posix(),
        "script_sha256": C.sha256_file(__file__),
        "common_sha256": C.sha256_file(C.__file__),
        "code_hash": C.PROV.code_hash(),
        "input": TEST_CSV.relative_to(C.ROOT).as_posix(),
        "input_sha256": sha_before,
        "output": C.SPANS_JSONL.relative_to(C.ROOT).as_posix(),
        "output_sha256": out_sha,
        "n_rows": len(records),
        "started_utc": started, "finished_utc": finished,
        "columns_read_and_kept": list(KEEP),
        "columns_dropped_unused": "sentiment, label_id, category, is_collision, quad_index, "
                                  "split, review_type, aspect_in_text, opinion_in_text, "
                                  "collision_size",
        "seal_guard_openings": openings,
    }
    C.SPANS_RECORD.write_text(json.dumps(record, indent=1), encoding="utf-8")
    log = [
        "# Span extraction log",
        "",
        "One read-only extraction of the annotated test opinion spans.",
        "",
        f"- script: `{record['script']}` (sha256 `{record['script_sha256']}`)",
        f"- input: `{record['input']}` (sha256 `{record['input_sha256']}`)",
        f"- output: `{record['output']}` (sha256 `{record['output_sha256']}`, "
        f"{record['n_rows']} rows)",
        f"- started / finished (UTC): {started} / {finished}",
        f"- columns kept: {', '.join(KEEP)}; label columns dropped at parse time, unused",
        f"- audit-hook openings recorded by the permissive guard: {len(openings)} "
        f"(the pre/post SHA-256 and the CSV read)",
        "",
        "Machine-readable record: `span_extraction/EXTRACTION_RECORD.json`.",
        "",
    ]
    C.SPAN_LOG.write_text("\n".join(log), encoding="utf-8")
    print(f"extracted {len(records)} rows -> {C.SPANS_JSONL} ({out_sha[:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
