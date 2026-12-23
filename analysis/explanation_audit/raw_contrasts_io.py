"""THE FIX. `_raw_contrasts.csv` is written INTO `out_dir` -- the same directory
every other table from that run goes to -- never to a location outside it.
A sibling marker file, `_raw_contrasts.meta.json`, records which `out_dir`
produced it (by resolved absolute path) plus a random run id.
`read_raw_contrasts(out_dir)` refuses to load `_raw_contrasts.csv` unless the
meta file sits beside it, in the SAME `out_dir`, and its recorded `out_dir`
resolves to the exact directory being read from -- so a file copied in from
elsewhere, or a leftover from a run that targeted a different `--out`, is
refused with a clear error instead of silently trusted.

READ-ONLY over runs/. This module touches only files under whatever
`out_dir` its caller passes it (or, for a --promote run, under
`intermediate_dir(out_dir)` -- see below).
"""
from __future__ import annotations

import datetime
import json
import os
import uuid

import pandas as pd

RAW_NAME = "_raw_contrasts.csv"
META_NAME = "_raw_contrasts.meta.json"

_HERE = os.path.dirname(os.path.abspath(__file__))
_BANKED = os.path.abspath(os.path.join(_HERE, os.pardir, "tables"))
_WORK = os.path.join(_HERE, "_work")


class RawContrastsProvenanceError(RuntimeError):
    """Raised when `_raw_contrasts.csv` cannot be verified as this run's own output."""


def intermediate_dir(out_dir: str) -> str:
    """Physical directory for `_raw_contrasts.csv`/`_raw_contrasts.meta.json`/the
    three `_checkpoint_*.csv` files, given the REQUESTED `--out` directory.

    A --promote run's out_dir IS analysis/tables/. For that one case the
    intermediates are diverted to analysis/explanation_audit/_work/ (created on demand),
    which is never globbed as a numbered table and is not part of the
    released analysis/tables/ tree.
    """
    out_dir_abs = os.path.abspath(out_dir)
    return _WORK if out_dir_abs == _BANKED else out_dir_abs


def write_raw_contrasts(df: pd.DataFrame, out_dir: str) -> str:
    """Write `df` as `intermediate_dir(out_dir)`/_raw_contrasts.csv plus its
    provenance marker (which names the REQUESTED `out_dir`, not the physical
    directory).

    Called ONCE, at the end of compute_contrasts.py, after every contrast row
    has been appended to `df`. Returns the path written.
    """
    out_dir_abs = os.path.abspath(out_dir)
    work_dir = intermediate_dir(out_dir_abs)
    os.makedirs(work_dir, exist_ok=True)
    raw_path = os.path.join(work_dir, RAW_NAME)
    df.to_csv(raw_path, index=False)
    meta = {
        "out_dir": out_dir_abs,
        "physical_dir": work_dir,
        "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_rows": int(len(df)),
        "run_uuid": uuid.uuid4().hex,
    }
    with open(os.path.join(work_dir, META_NAME), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return raw_path


def read_raw_contrasts(out_dir: str) -> pd.DataFrame:
    """Load `intermediate_dir(out_dir)`/_raw_contrasts.csv, refusing it unless
    its own provenance marker (written by `write_raw_contrasts` for the SAME
    REQUESTED `out_dir`) confirms it was produced for this `out_dir` -- not
    copied in, not left over from a run that targeted a different `--out`.
    """
    out_dir_abs = os.path.abspath(out_dir)
    work_dir = intermediate_dir(out_dir_abs)
    raw_path = os.path.join(work_dir, RAW_NAME)
    meta_path = os.path.join(work_dir, META_NAME)
    if not os.path.exists(raw_path):
        raise RawContrastsProvenanceError(
            f"{raw_path} does not exist. Run compute_contrasts.py with the SAME --out "
            f"({out_dir_abs}) before assemble_tables.py.")
    if not os.path.exists(meta_path):
        raise RawContrastsProvenanceError(
            f"{raw_path} has no provenance marker ({meta_path}) beside it -- refusing to "
            f"trust it as this run's own output. It may have been copied in from elsewhere. "
            f"Re-run compute_contrasts.py with --out {out_dir_abs}.")
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    recorded_dir = meta.get("out_dir")
    if recorded_dir != out_dir_abs:
        raise RawContrastsProvenanceError(
            f"{raw_path}'s provenance marker says it was written for {recorded_dir!r}, not "
            f"{out_dir_abs!r} -- this is a leftover from a DIFFERENT run's --out and must not "
            f"be assembled as if it were this run's own output. Re-run compute_contrasts.py "
            f"with --out {out_dir_abs}.")
    return pd.read_csv(raw_path)
