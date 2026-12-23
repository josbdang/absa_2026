"""THE DECISION RULE
    A scanned file is an OFFENDER when it contains windows from at least
    `FILE_THRESHOLD` (20) DISTINCT test reviews. Below that it is listed in the detail
    as "quoted" and does not turn the gate RED: the paper quotes worked examples, and
    one quoted review is publication, not a copy of the split. 20 reviews = 0.8% of
    the 2,460 test reviews. A copy split across many small files would evade a
    per-file rule; the detail therefore also reports the UNION of distinct reviews
    over all quoting files, so that pattern is visible even though it is not gated.
    A file that must legitimately hold test text above the threshold is declared in
    `TEST_TEXT_HOLDERS` with a reason (empty today); a declared holder that no longer
    exists is RED, so the table cannot drift.

WHAT IS NOT SCANNED, AND WHY (each is a known hole, not an oversight)
    * `data/raw/`, `data/external/` -- the immutable downloads; the raw dev/test file
      IS test text and is guarded by `seal.RAW_SEALED_PATHS` and gate G12.
    * the sealed artefacts themselves and `data/sealed_derived/` -- guarded.
    * `.venv/`, `.git/`, `__pycache__/`, tool caches.
    * files whose extension is not in `TEXT_SUFFIXES`: model checkpoints, archives
      (`.zip`), PDFs, images, pickles. A copy inside a ZIP archive or a pickle is NOT
      detected.
    * text outside ASCII letters (see step 3).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

ROOT = Path(__file__).resolve().parent.parent

K = 8
HASH_BYTES = 8
FILE_THRESHOLD = 20
MIN_COVERAGE = 0.80
BLOCK_CHARS = 16 * 1024 * 1024

FINGERPRINT_PATH = ROOT / "data" / "processed" / "test_text_fingerprints.json"
FINGERPRINT_SCHEMA = "absa_xai.sealed_text/1"

LEGACY_TEST_SPANS = (ROOT / "runs_smoke" / "reference_agreement" / "span_extraction"
                     / "test_spans.jsonl")

TEXT_SUFFIXES = frozenset({
    ".csv", ".tsv", ".json", ".jsonl", ".txt", ".md", ".tex", ".bib", ".log", ".yaml",
    ".yml", ".py", ".ps1", ".html", ".xml", ".rst", ".ipynb", ".out", ".aux", ".bbl"})

EXCLUDED_DIRS: tuple[str, ...] = (
    ".venv", ".git", "data/raw", "data/external", "data/sealed_derived",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules")
EXCLUDED_DIR_NAMES = frozenset({"__pycache__"})

TEST_TEXT_HOLDERS: dict[str, str] = {}

BUILD_REASON = (
    "G13 fingerprint build: ONE read of test.csv's review_id and text "
    "columns to hash 8-word windows. No label, aspect, model or selection is read or "
    "tuned; NOT a test-split read (same class as G1, which reads every test row on every "
    "qc call). Recorded here and in the fingerprint file, not in .test_sealed.")

_ESC_RE = re.compile(r"\\u[0-9a-f]{4}|\\[nrtbf\"\\/]")
_TOKEN_RE = re.compile(r"[a-z]+")


def _run_re(k: int) -> re.Pattern[str]:
    """Maximal runs of >= k letter-tokens with no digit between them.

    Token class `[a-z]+` and separator class `[^a-z0-9]+` are disjoint, so the
    pattern cannot backtrack catastrophically. Runs shorter than k are never
    returned, which is what makes a 400 MB numeric file cheap: the regex engine (C)
    skips it and Python only sees the rare long run.
    """
    return re.compile(r"[a-z]+(?:[^a-z0-9]+[a-z]+){%d,}" % (k - 1))


_RUN_CACHE: dict[int, re.Pattern[str]] = {}


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    return _ESC_RE.sub(" ", t)


def shingle_id(words: Iterable[str]) -> int:
    return int.from_bytes(
        hashlib.blake2b(" ".join(words).encode("ascii"), digest_size=HASH_BYTES).digest(),
        "big")


def shingles(text: str, k: int = K, normalised: bool = False) -> Iterator[int]:
    """Every k-word window of every digit-free letter run in `text`, hashed."""
    rx = _RUN_CACHE.get(k)
    if rx is None:
        rx = _RUN_CACHE[k] = _run_re(k)
    t = text if normalised else normalise(text)
    for m in rx.finditer(t):
        toks = _TOKEN_RE.findall(m.group(0))
        for i in range(len(toks) - k + 1):
            yield shingle_id(toks[i:i + k])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprints_from_texts(test_reviews: dict[str, str], exclude_texts: Iterable[str],
                            k: int = K) -> dict[str, Any]:
    """Pure function: {review_key: text} + train/val texts -> the fingerprint payload.

    Review keys are replaced by ordinals 0..n-1 in sorted-key order; the file never
    carries a review id or a word.
    """
    excluded: set[int] = set()
    for t in exclude_texts:
        excluded.update(shingles(t, k))
    keys = sorted(test_reviews)
    table: dict[int, int] = {}
    n_raw = 0
    n_covered = 0
    per_review: list[int] = []
    for ordinal, key in enumerate(keys):
        ids = set(shingles(test_reviews[key], k))
        n_raw += len(ids)
        kept = ids - excluded
        per_review.append(len(kept))
        if kept:
            n_covered += 1
        for s in kept:
            if s not in table:
                table[s] = ordinal
    n = len(keys)
    srt = sorted(per_review)
    return {
        "schema": FINGERPRINT_SCHEMA,
        "k": k,
        "hash": f"blake2b-{HASH_BYTES * 8}",
        "n_reviews": n,
        "n_reviews_covered": n_covered,
        "coverage": (n_covered / n) if n else 0.0,
        "median_shingles_per_review": (srt[n // 2] if n else 0),
        "n_shingles_before_exclusion": n_raw,
        "n_shingles_excluded_shared_with_train_val": n_raw - len(table)
        if n_raw >= len(table) else None,
        "n_shingles": len(table),
        "shingles": {format(s, "016x"): o for s, o in sorted(table.items())},
    }


def build_fingerprints(out_path: Path = FINGERPRINT_PATH, force: bool = False) -> dict[str, Any]:
    from absa_xai import provenance as PROV
    from absa_xai import seal as SEAL

    out_path = Path(out_path)
    if out_path.exists() and not force:
        raise FileExistsError(
            f"{out_path} exists. The fingerprint build reads test.csv; it is done once. "
            f"Re-building is only for a changed test.csv and needs --force.")
    proc = ROOT / "data" / "processed"
    test_csv = (proc / "test.csv").resolve()
    manifest = json.loads((proc / "manifest.json").read_text(encoding="utf-8"))
    expected_sha = manifest["sha256"]["test"]

    exclude: list[str] = []
    for split in ("train", "val"):
        with open(proc / f"{split}.csv", newline="", encoding="utf-8") as fh:
            exclude.extend({r["text"] for r in csv.DictReader(fh)})

    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    others = tuple(p for p in SEAL.ALL_SEALED_PATHS if Path(p).resolve() != test_csv)
    reviews: dict[str, str] = {}
    with SEAL.SealGuard(sealed=others):
        with SEAL.SealGuard(sealed=(test_csv,), allow=True, reason=BUILD_REASON) as g:
            sha_before = _sha256(test_csv)
            with open(test_csv, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    rid, text = r["review_id"], r["text"]
                    if reviews.setdefault(rid, text) != text:
                        raise RuntimeError(f"review {rid!r} carries two different texts")
            sha_after = _sha256(test_csv)
            openings = list(g.openings)
    if not (sha_before == sha_after == expected_sha):
        raise RuntimeError("test.csv does not match manifest.json sha256 (or changed "
                           "during the read); refusing to fingerprint an unknown split")

    payload = fingerprints_from_texts(reviews, exclude, K)
    payload["record"] = {
        "authority": "",
        "reason": BUILD_REASON,
        "test_csv_sha256": sha_before,
        "train_csv_sha256": _sha256(proc / "train.csv"),
        "val_csv_sha256": _sha256(proc / "val.csv"),
        "code_hash": PROV.code_hash(),
        "module_sha256": _sha256(Path(__file__)),
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seal_guard_openings": openings,
        "columns_read": ["review_id", "text"],
        "is_seal_opening": False,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=0), encoding="utf-8")
    os.replace(tmp, out_path)
    return payload


def load_fingerprints(path: Path = FINGERPRINT_PATH) -> tuple[dict[int, int], dict[str, Any]]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("schema") != FINGERPRINT_SCHEMA:
        raise ValueError(f"{path}: schema {d.get('schema')!r} != {FINGERPRINT_SCHEMA!r}")
    table = {int(h, 16): int(o) for h, o in d["shingles"].items()}
    meta = {k: v for k, v in d.items() if k != "shingles"}
    return table, meta


def _read_blocks(path: Path) -> Iterator[str]:
    """The file as text, in blocks cut at a newline so no line is split."""
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        carry = ""
        while True:
            chunk = fh.read(BLOCK_CHARS)
            if not chunk:
                if carry:
                    yield carry
                return
            chunk = carry + chunk
            cut = chunk.rfind("\n")
            if cut < 0:
                carry = chunk
                continue
            carry = chunk[cut + 1:]
            yield chunk[:cut + 1]


def scan_file(path: Path, table: dict[int, int], k: int) -> set[int]:
    """Distinct test-review ordinals whose windows occur in `path`."""
    hit: set[int] = set()
    for block in _read_blocks(path):
        for s in shingles(block, k):
            o = table.get(s)
            if o is not None:
                hit.add(o)
    return hit


def iter_scan_targets(root: Path, guarded: Iterable[Path]) -> Iterator[tuple[Path, bool]]:
    """(path, scanned?) for every file under `root` that is not in `guarded` and not in
    an excluded directory; scanned? is False when the suffix is not a text suffix."""
    root = Path(root).resolve()
    guarded_set = {Path(p).resolve() for p in guarded}
    excluded = [(root / d).resolve() for d in EXCLUDED_DIRS]
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        keep = []
        for d in dirnames:
            full = (dp / d).resolve()
            if d in EXCLUDED_DIR_NAMES or full in excluded:
                continue
            keep.append(d)
        dirnames[:] = sorted(keep)
        for f in sorted(filenames):
            p = (dp / f).resolve()
            if p in guarded_set:
                continue
            yield p, p.suffix.lower() in TEXT_SUFFIXES


def _rel(p: Path, root: Path) -> str:
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def evaluate(root: Path = ROOT, fingerprint_path: Path = FINGERPRINT_PATH,
             manifest_path: Path | None = None,
             holders: dict[str, str] | None = None,
             threshold: int = FILE_THRESHOLD,
             min_coverage: float = MIN_COVERAGE) -> tuple[bool, str, dict[str, Any]]:
    """The gate. Returns (green?, message, detail). Never opens test.csv."""
    from absa_xai import seal as SEAL

    root = Path(root).resolve()
    holders = dict(TEST_TEXT_HOLDERS if holders is None else holders)
    manifest_path = Path(manifest_path or root / "data" / "processed" / "manifest.json")
    problems: list[str] = []
    detail: dict[str, Any] = {"threshold_distinct_reviews_per_file": threshold,
                              "fingerprint_path": _rel(Path(fingerprint_path), root)}

    if not Path(fingerprint_path).exists():
        return False, (f"no fingerprint file at {_rel(Path(fingerprint_path), root)}: run "
                       f"`python -m absa_xai.sealed_text build` (reads test.csv once)"), detail
    table, meta = load_fingerprints(Path(fingerprint_path))
    k = int(meta["k"])
    detail.update({"k": k, "n_reviews": meta["n_reviews"],
                   "n_reviews_covered": meta["n_reviews_covered"],
                   "coverage": meta["coverage"], "n_shingles": meta["n_shingles"]})

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        want = manifest["sha256"]["test"]
    except (OSError, KeyError, ValueError) as exc:
        return False, f"cannot read the test sha256 from {manifest_path}: {exc!r}", detail
    got = meta.get("record", {}).get("test_csv_sha256")
    if got != want:
        problems.append(f"fingerprints describe test.csv {str(got)[:12]}, manifest says "
                        f"{want[:12]}: rebuild them")
    if float(meta["coverage"]) < min_coverage:
        problems.append(f"coverage {meta['coverage']:.3f} < {min_coverage}: the detector "
                        f"cannot see most of the test split, so GREEN would mean nothing")

    def rebase(p: Path) -> Path:
        """A project path re-rooted onto `root` (identity when root is the project)."""
        return root / Path(p).resolve().relative_to(ROOT)

    derived_dir = rebase(SEAL.DERIVED_DIR)
    declared = {rebase(p).resolve() for p in SEAL.DERIVED_SEALED_PATHS}
    if derived_dir.is_dir():
        stray = sorted(_rel(p, root) for p in derived_dir.rglob("*")
                       if p.is_file() and p.resolve() not in declared)
        if stray:
            problems.append(f"undeclared file(s) in the guarded directory {stray}: add "
                            f"them to seal.DERIVED_SEALED_PATHS or move them out")
    legacy = root / LEGACY_TEST_SPANS.relative_to(ROOT)
    if legacy.exists():
        problems.append(f"{_rel(legacy, root)} still exists outside the guard: "
                        f"delete it; extract_test_spans.py writes the guarded copy under data/sealed_derived/")

    stale = [h for h in holders if not (root / h).exists()]
    if stale:
        problems.append(f"TEST_TEXT_HOLDERS lists missing file(s) {stale}")

    guarded = [rebase(p) for p in SEAL.ALL_SEALED_PATHS] + [Path(fingerprint_path)]
    t0 = time.perf_counter()
    n_scanned = n_skipped = 0
    bytes_scanned = 0
    quoting: list[dict[str, Any]] = []
    offenders: list[dict[str, Any]] = []
    union: set[int] = set()
    for p, scan in iter_scan_targets(root, guarded):
        if not scan:
            n_skipped += 1
            continue
        n_scanned += 1
        try:
            bytes_scanned += p.stat().st_size
            hit = scan_file(p, table, k)
        except OSError as exc:
            problems.append(f"cannot read {_rel(p, root)}: {exc!r}")
            continue
        if not hit:
            continue
        rel = _rel(p, root)
        row = {"path": rel, "distinct_test_reviews": len(hit)}
        union |= hit
        quoting.append(row)
        if len(hit) >= threshold and rel not in holders:
            offenders.append(row)
    detail.update({
        "files_scanned": n_scanned, "files_skipped_by_suffix": n_skipped,
        "bytes_scanned": bytes_scanned,
        "seconds": round(time.perf_counter() - t0, 1),
        "files_with_any_test_window": sorted(quoting, key=lambda r: -r["distinct_test_reviews"]),
        "union_distinct_test_reviews_over_unguarded_files": len(union),
        "offenders": offenders, "declared_holders": holders,
    })
    if offenders:
        problems.append(
            f"{len(offenders)} unguarded file(s) carry windows of >= {threshold} distinct "
            f"test reviews: " + ", ".join(f"{r['path']} ({r['distinct_test_reviews']})"
                                          for r in offenders[:10]))
    if problems:
        return False, " | ".join(problems), detail
    return True, (f"{n_scanned} files scanned; none carries >= {threshold} test reviews "
                  f"(coverage {meta['coverage']:.3f}; {len(quoting)} file(s) quote fewer, "
                  f"union {len(union)})"), detail


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="check that no test-split review text is stored outside the guarded files")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="ONE read of test.csv -> the fingerprint file")
    b.add_argument("--force", action="store_true",
                   help="overwrite an existing fingerprint file (only for a changed test.csv)")
    s = sub.add_parser("scan", help="run the gate and print it")
    s.add_argument("--json", help="also write the full detail here")
    f = sub.add_parser("scan-file", help="distinct test reviews found in ONE file")
    f.add_argument("path")
    f.add_argument("--min-reviews", type=int, default=0,
                   help="exit 1 unless at least this many distinct reviews are found")
    f.add_argument("--min-fraction-covered", type=float, default=0.0,
                   help="exit 1 unless at least this fraction of the fingerprinted "
                        "(covered) test reviews is found -- the positive control")
    a = ap.parse_args(argv)

    if a.cmd == "build":
        payload = build_fingerprints(force=a.force)
        print(json.dumps({k: v for k, v in payload.items() if k != "shingles"}, indent=1))
        return 0
    if a.cmd == "scan":
        ok, msg, detail = evaluate(fingerprint_path=FINGERPRINT_PATH)
        print(f"[{'GREEN' if ok else 'RED'}] G13 {msg}")
        if a.json:
            Path(a.json).parent.mkdir(parents=True, exist_ok=True)
            Path(a.json).write_text(json.dumps({"green": ok, "message": msg, **detail},
                                               indent=1), encoding="utf-8")
        return 0 if ok else 1
    from absa_xai import seal as SEAL
    table, meta = load_fingerprints(FINGERPRINT_PATH)
    with SEAL.open_derived("G13 positive control: count fingerprinted test reviews "
                           "in one file (hashes only)") as g:
        hit = scan_file(Path(a.path), table, int(meta["k"]))
    need = max(a.min_reviews, math.ceil(a.min_fraction_covered * int(meta["n_reviews_covered"])))
    print(json.dumps({"path": a.path, "distinct_test_reviews": len(hit),
                      "n_reviews_covered": meta["n_reviews_covered"], "required": need,
                      "derived_openings": g.openings}))
    return 0 if len(hit) >= need else 1


if __name__ == "__main__":
    sys.exit(main())
