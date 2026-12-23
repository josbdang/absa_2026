"""
the process-level read guard for the test split (G2).

WHY THIS EXISTS AS A MODULE
    G2 was a marker plus a convention, and a convention is what this project has
    already lost four instruments to. `scripts/a0_toolcheck.py` therefore grew a
    private `_SealGuard` that monkey-patched `builtins.open`.

        BLOCKED   builtins.open             BYPASSED  io.open
        BLOCKED   pandas.read_csv           BYPASSED  Path.read_text
        BLOCKED   pandas.read_csv(pyarrow)  BYPASSED  Path.open
        BLOCKED   numpy.loadtxt             BYPASSED  Path.read_bytes
        BLOCKED   csv + open

    THE FIRST REPAIR WAS ALSO INSUFFICIENT, AND THE TEST CAUGHT IT.
    Patching `builtins.open` + `io.open` + `os.open` closed all nine idioms above
    -- and `numpy.loadtxt` still walked through, because `numpy.lib._datasource`
    binds `io.open` into `_FileOpeners` **at import time**: rebinding the NAME
    `io.open` does not touch a reference some module captured before we ran. Any
    module in any dependency can do that, so name-patching can never be argued to
    be complete; it can only be argued to be complete against the modules we
    happened to test.

    So the guard is a **CPython audit hook** (`sys.addaudithook`) on the `open`
    and `open_code` events, which CPython raises from `io.open`, `os.open`,
    `open()`, `io.open_code` and from C-level file opens including numpy's
    parser. It is not a patch on a name and **cannot be walked around by an early
    import** -- which is the specific, real improvement over name patching, and
    is all that is claimed.

        BYPASSED  pyarrow.csv.read_csv   -- pyarrow has its own C++ filesystem
                                            layer and never raises CPython's
                                            `open` event. Same CLASS as the
                                            numpy.loadtxt hole that defeated the
                                            first repair; pandas' arrow ENGINE is
                                            blocked because pandas opens the file.
        BYPASSED  a hard link to the file -- the guard compares resolved PATHS,
                                            not file identity (st_dev, st_ino).
        BYPASSED  a subprocess             -- an audit hook is per-process.
        BYPASSED  os.stat                  -- metadata only; harmless.

    The right reading is: this guard makes an ACCIDENTAL read impossible from
    ordinary Python, records a deliberate one, and does not pretend to stop a
    determined author with pyarrow and a hard link.

    MUTATION-TESTED, which is the part that makes it a gate rather than a
    decoration: `tests/test_seal.py` reads a sealed file by every idiom in the
    repository -- including `numpy.loadtxt`, the case that defeated the first
    repair -- and asserts each one raises.

WHAT IT IS NOT
    A sandbox. An audit hook cannot be removed once installed (by design), so the
    guard toggles STATE rather than un-installing itself. A subprocess does not
    inherit it -- each stage installs its own -- and a file descriptor opened
    before the guard was entered is not covered. Stated here rather than implied
    away.
"""
from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Generator
from typing import Any, Literal

ROOT = Path(__file__).resolve().parent.parent

PROCESSED_SEALED_PATHS: tuple[Path, ...] = (
    (ROOT / "data" / "processed" / "test.csv").resolve(),
    (ROOT / "data" / "processed" / "doclevel_test.csv").resolve(),
)

RAW_DEV_TEST_JSON: Path = (
    ROOT / "data" / "raw" / "EduRABSA_Dataset" / "2_annotated_dataset_files"
    / "Annotation_raw_output" / "DEV_TEST_Merged_ASQE_N2500.json").resolve()

RAW_SEALED_PATHS: tuple[Path, ...] = (RAW_DEV_TEST_JSON,)

SEALED_PATHS: tuple[Path, ...] = PROCESSED_SEALED_PATHS + RAW_SEALED_PATHS

OATS_SEALED_PATHS: tuple[Path, ...] = (
    (ROOT / "data" / "processed" / "oats_test.csv").resolve(),
)

FAMILY_PRIMARY_NAME: dict[str, str] = {
    "edurabsa": "test.csv",
    "oats": "oats_test.csv",
}
SEAL_FAMILIES: tuple[str, ...] = ("edurabsa", "oats")


def family_paths(family: str) -> tuple[Path, ...]:
    """The sealed artefacts of one family, read from the module attribute NOW."""
    if family == "edurabsa":
        return SEALED_PATHS
    if family == "oats":
        return OATS_SEALED_PATHS
    raise KeyError(f"unknown seal family {family!r}; known: {SEAL_FAMILIES}")


def recorded_paths(family: str) -> tuple[Path, ...]:
    """The artefacts of one family whose DIGESTS go into its seal record.

    A caller that wants "everything the guard protects" asks `family_paths`; a
    caller that wants "everything whose digest is on the record" asks this.
    Both read the module attributes at call time, so the test split tests that patch
    `seal.SEALED_PATHS` onto a temporary directory keep working.
    """
    raw = set(RAW_SEALED_PATHS)
    return tuple(p for p in family_paths(family) if p not in raw)




DERIVED_DIR: Path = (ROOT / "data" / "sealed_derived").resolve()
TEST_SPANS_JSONL: Path = (DERIVED_DIR / "test_spans.jsonl").resolve()
DERIVED_SEALED_PATHS: tuple[Path, ...] = (TEST_SPANS_JSONL,)

ALL_SEALED_PATHS: tuple[Path, ...] = (SEALED_PATHS + OATS_SEALED_PATHS
                                      + DERIVED_SEALED_PATHS)


_ACTIVE: list["SealGuard"] = []
_LOCK = threading.Lock()
_HOOK_INSTALLED = False


_WATCHED_EVENTS = ("open", "open_code")


def _audit(event: str, args: tuple) -> None:
    if event not in _WATCHED_EVENTS or not _ACTIVE or not args:
        return
    for guard in list(_ACTIVE):
        guard._check(args[0])


def _install_audit_hook() -> None:
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return
    sys.addaudithook(_audit)
    _HOOK_INSTALLED = True


class SealViolation(PermissionError):
    """Raised when a non-evaluation stage tries to read a split."""


def _resolve(target: Any) -> Path | None:
    """Best-effort resolution of an open() first argument to a resolved Path.

    Returns None for file descriptors and anything unresolvable -- those are
    passed through, because refusing to open an integer fd would break unrelated
    code and give a false sense of coverage. Recorded honestly rather than hidden:
    an already-open fd handed across a boundary is NOT covered by this guard.
    """
    if isinstance(target, int):
        return None
    try:
        return Path(os.fsdecode(target)).resolve()
    except (TypeError, ValueError, OSError):
        return None


class SealGuard:
    """Refuse (or record) reads of the split, from anywhere in the process."""

    def __init__(self, sealed: tuple[Path, ...] = ALL_SEALED_PATHS,
                 allow: bool = False, reason: str = "") -> None:
        if allow and not reason:
            raise ValueError(
                "SealGuard(allow=True) requires a `reason`, which is recorded.")
        self.sealed = tuple(Path(p).resolve() for p in sealed)
        self.allow = bool(allow)
        self.reason = reason
        self.openings: list[dict[str, Any]] = []

    def _check(self, target: Any) -> None:
        p = _resolve(target)
        if p is None or p not in self.sealed:
            return
        if self.allow:
            self.openings.append({
                "path": str(p), "reason": self.reason,
                "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            return
        raise SealViolation(
            f"G2 VIOLATION: {p} is the test split and this stage is not an "
            f"evaluation stage, so it may not read it. An evaluation stage enters "
            f"SealGuard(allow=True, reason=...) so the read is recorded.")

    def __enter__(self) -> "SealGuard":
        _install_audit_hook()
        with _LOCK:
            _ACTIVE.append(self)
        return self

    def __exit__(self, *exc) -> Literal[False]:
        with _LOCK:
            if self in _ACTIVE:
                _ACTIVE.remove(self)
        return False

    def record(self) -> dict[str, Any]:
        """        `test_split_read: false` was UNTRUE in `runs_smoke/a0_toolcheck/`: G1
        reads every row of test.csv and G2 streams it through SHA-256, both before
        the guard was installed. Gates are entitled to do that; the RECORD was
        not entitled to deny it. These fields state what is actually true.
        """
        return {
            "sealed_paths": [str(p) for p in self.sealed],
            "guard": "sys.addaudithook on the 'open' and 'open_code' events "
                     "(mutation-tested in tests/test_seal.py against every read "
                     "idiom in this repository, including numpy.loadtxt's C-level "
                     "reader, which defeats name patching)",
            "guard_scope_note": "NOT covered, and tested as not covered: an fd "
                                "opened before the guard was entered; a child "
                                "process (each stage installs its own guard -- "
                                "train.run() does); pyarrow's own C++ filesystem "
                                "layer; a hard link to the sealed file.",
            "evaluation_stage": self.allow,
            "reason": self.reason,
            "openings": list(self.openings),
            "test_split_used_for_sampling_training_or_explanation": False,
            "test_split_used_..._is_asserted_not_derived": True,
            "test_split_read_by": ["G1 leakage check (reads every row)",
                                   "G2 seal hash (streams the whole file)"],
        }


RAW_SOURCE_READERS: dict[str, str] = {
    "absa_xai/edurabsa.py":
        "the loader itself -- `load_file` is the single place this repository "
        "parses the raw ASQE JSON, and `load_corpus(splits=...)` lets every "
        "caller ask for `train_val` alone and never open the sealed source",
    "absa_xai/data_pipeline.py":
        "SPLIT CONSTRUCTION. The test split is carved out of this file; "
        "the pipeline cannot be written without reading it. Enters "
        "`raw_source_guard()`, so the read is recorded in its own manifest.",
    "absa_xai/doclevel.py":
        "SPLIT CONSTRUCTION. Same file, same partition, same reason.",
    "absa_xai/profile_data.py":
        "COMPOSITION PROFILING ONLY, and only under `--include-dev-test`. "
        "Publishes `analysis/tables/00d_subdomain_profile.csv`, which "
        "The project record allows in the manuscript and whose "
        "`dev_test` rows ARE the test split. Every measure-first GATE in that "
        "module reads `train_val` only; see its own module docstring.",
    "absa_xai/pairs.py":
        "COMPOSITION PROFILING ONLY, and only under `--include-dev-test`; the "
        "flag is off by default and the module says the rows are never a "
        "decision input.",
    "absa_xai/qc.py":
        "G0 integrity checksums every raw file. A gate that refused to read the "
        "file it verifies would verify nothing.",
    "absa_xai/seal.py":
        "DECLARATION SITE, not a reader. This module names the path in order to "
        "PROTECT it (`RAW_DEV_TEST_JSON`) and never opens it. G12 finds it by "
        "the file name and would otherwise report the guard as the hole.",
}


def raw_source_guard(reason: str) -> "SealGuard":
    """    Narrow by construction: it permits `RAW_SEALED_PATHS` and NOTHING else, so a
    stage that legitimately parses the raw corpus still cannot touch
    `data/processed/test.csv`. Pair it with `SealGuard(sealed=...)` over the
    processed families -- or use `read_raw_source()`, which does exactly that --
    if the stage should be closed against everything else at the same time.

    NOTE, and it is not a formality: a permissive guard does NOT defeat a closed
    one. `_audit` calls EVERY active guard, and a closed guard that lists the
    path raises regardless of what else is open. Entering this inside a default
    `SealGuard()` therefore still raises, which is the safe direction and is
    pinned by a test.
    """
    if not reason:
        raise ValueError(
            "raw_source_guard() requires a `reason`: the raw dev/test JSON is "
            "the byte-source of the test split and a read of it "
            "is recorded, not assumed.")
    return SealGuard(sealed=RAW_SEALED_PATHS, allow=True, reason=reason)


@contextmanager
def read_raw_source(reason: str) -> Generator["SealGuard", None, None]:
    """Read the raw dev/test source, with every PROCESSED split closed.

    The composition a split-construction or profiling stage actually wants:

        with read_raw_source("split construction") as g:
            quads, reports = load_corpus(raw_dir)
        record = g.record()          # goes into the stage's own manifest

    Inside the block the raw JSON is readable and recorded; `test.csv`,
    `doclevel_test.csv` and `oats_test.csv` all RAISE.
    """
    closed = tuple(p for p in ALL_SEALED_PATHS if p not in set(RAW_SEALED_PATHS))
    with SealGuard(sealed=closed):
        with raw_source_guard(reason) as guard:
            yield guard


@contextmanager
def open_one_family(family: str, reason: str) -> Generator["SealGuard", None, None]:
    """Permit reads of ONE sealed family; keep every other family CLOSED.
    """
    target = family_paths(family)
    others = tuple(p for p in ALL_SEALED_PATHS if p not in set(target))
    with SealGuard(sealed=others):
        with SealGuard(sealed=target, allow=True, reason=reason) as guard:
            yield guard


@contextmanager
def open_derived(reason: str) -> Generator["SealGuard", None, None]:
    """Permit, and RECORD, reads of the derived family; keep every split CLOSED.

        with open_derived("t02 union-of-spans re-score") as g:
            spans = load_spans()                  # permitted, recorded
            test = read(test.csv)                 # RAISES
    """
    if not reason:
        raise ValueError("open_derived() requires a `reason`: the derived family is a "
                         "copy of test text and every read of it is recorded")
    others = tuple(p for p in ALL_SEALED_PATHS if p not in set(DERIVED_SEALED_PATHS))
    with SealGuard(sealed=others):
        with SealGuard(sealed=DERIVED_SEALED_PATHS, allow=True, reason=reason) as guard:
            yield guard
