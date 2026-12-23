"""Each of compute_contrasts.py, assemble_tables.py, absolute_levels.py and
verdicts.py calls `record(name)` immediately after every `to_csv` it performs
into its --out directory. run_all.py calls `reset()` once, before the first
step, so a stale manifest from a previous or partial run can never be read as
this run's output list, and it also stamps the run's start time so
write_provenance.py can assert every certified table's mtime in
analysis/tables/ is no older than this run (the review's suggested second
guard, independent of the manifest itself).

READ-ONLY over runs/. Writes only analysis/explanation_audit/_run_manifest.json,
a scratch file local to this package (not a result, not cited anywhere).
"""
import os
import json
import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST_PATH = os.path.join(HERE, "_run_manifest.json")


def reset():
    payload = {"started_utc": datetime.datetime.utcnow().isoformat() + "Z", "files": []}
    with open(MANIFEST_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _load():
    if not os.path.exists(MANIFEST_PATH):
        return {"started_utc": None, "files": []}
    try:
        with open(MANIFEST_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (json.JSONDecodeError, OSError):
        return {"started_utc": None, "files": []}
    if isinstance(data, list):
        return {"started_utc": None, "files": data}
    return data


def record(filename):
    data = _load()
    if filename not in data["files"]:
        data["files"].append(filename)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def read():
    """The list of table filenames recorded so far this run."""
    return list(_load()["files"])


def started_utc():
    """The ISO-8601 UTC timestamp `reset()` was last called, or None if no manifest exists."""
    return _load()["started_utc"]
