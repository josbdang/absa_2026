"""Download and verify the two corpora used by this code base.

EduRABSA (main corpus) is fetched from its Zenodo record; the Coursera portion of
OATS (replication corpus) is fetched from the authors' GitHub repository at a fixed
commit (the snapshot used for the paper). Neither
corpus is redistributed with this repository. Every file the experiments read is
checked against the SHA-256 values in data/checksums/.

Usage (from the repository root):
    python scripts/fetch_data.py            # both corpora
    python scripts/fetch_data.py --only edurabsa
    python scripts/fetch_data.py --only oats
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKSUMS = ROOT / "data" / "checksums"

EDURABSA_URL = "https://zenodo.org/api/records/18500517/files/EduRABSA_Dataset.zip/content"
EDURABSA_ZIP_MD5 = "f2f8b534e0ea83b6f3f7915237542b56"
EDURABSA_ZIP = ROOT / "data" / "raw" / "EduRABSA_Dataset.zip"

OATS_COMMIT = "2089631462f06fc0d0ac07186fa65236e19784ce"
OATS_URL = f"https://github.com/RiTUAL-MBZUAI/OATS-ABSA/archive/{OATS_COMMIT}.zip"
OATS_DIR = ROOT / "data" / "external" / "oats"
OATS_ZIP = OATS_DIR / f"OATS-ABSA-{OATS_COMMIT}.zip"
OATS_PREFIX = f"OATS-ABSA-{OATS_COMMIT}/"
TIMEOUT_S = 120
OATS_MEMBERS = {
    "README.md": "README.md",
    "data/coursera/quads/Coursera.xml": "coursera/quads/Coursera.xml",
    "data/coursera/quads/dev.txt": "coursera/quads/dev.txt",
    "data/coursera/quads/test.txt": "coursera/quads/test.txt",
    "data/coursera/quads/train.txt": "coursera/quads/train.txt",
    "data/coursera/tuples/Coursera_review_level.xml": "coursera/tuples/Coursera_review_level.xml",
    "data/coursera/tuples/dev.txt": "coursera/tuples/dev.txt",
    "data/coursera/tuples/test.txt": "coursera/tuples/test.txt",
    "data/coursera/tuples/train.txt": "coursera/tuples/train.txt",
}


def digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"already present: {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as r, open(tmp, "wb") as fh:
            shutil.copyfileobj(r, fh)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dest)


def fetch_edurabsa() -> list[str]:
    problems = []
    download(EDURABSA_URL, EDURABSA_ZIP)
    md5 = digest(EDURABSA_ZIP, "md5")
    if md5 != EDURABSA_ZIP_MD5:
        return [f"EduRABSA archive MD5 {md5} != expected {EDURABSA_ZIP_MD5}; delete "
                f"{EDURABSA_ZIP.relative_to(ROOT)} and run this script again"]
    raw = EDURABSA_ZIP.parent
    if not (raw / "EduRABSA_Dataset").exists():
        with zipfile.ZipFile(EDURABSA_ZIP) as z:
            z.extractall(raw)
    want = json.loads((CHECKSUMS / "raw_sha256.json").read_text(encoding="utf-8"))
    for name, rec in want.items():
        hits = list(raw.rglob(name))
        if not hits:
            problems.append(f"missing after extraction: {name}")
            continue
        got = digest(hits[0], "sha256")
        if got != rec["sha256"]:
            problems.append(f"{name}: SHA-256 {got} != {rec['sha256']}")
        else:
            print(f"verified {name}")
    return problems


def fetch_oats() -> list[str]:
    problems = []
    download(OATS_URL, OATS_ZIP)
    with zipfile.ZipFile(OATS_ZIP) as z:
        for member, rel in OATS_MEMBERS.items():
            out = OATS_DIR / rel
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(OATS_PREFIX + member) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    for line in (CHECKSUMS / "oats_external.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        want, rel = line.split(None, 1)
        p = ROOT / rel.strip()
        got = digest(p, "sha256") if p.exists() else "missing"
        if got == want:
            print(f"verified {rel.strip()}")
        else:
            problems.append(f"{rel.strip()}: SHA-256 {got} != {want}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=("edurabsa", "oats"))
    args = ap.parse_args()
    problems = []
    if args.only in (None, "edurabsa"):
        problems += fetch_edurabsa()
    if args.only in (None, "oats"):
        problems += fetch_oats()
    for p in problems:
        print("PROBLEM:", p, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
