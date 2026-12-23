from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(str(__import__("pathlib").Path(__file__).resolve().parents[2]))
SRC = ROOT / "runs_smoke" / "reference_agreement" / "tables"
DST = ROOT / "analysis" / "tables"

MAPPING = [
    ("t01_prediction_unit", "69_prediction_unit"),
    ("t02_plausibility_rescore", "70_plausibility_rescore"),
    ("t03_implicit_and_spearman", "71_implicit_and_spearman"),
    ("t04_baselines", "72_baselines"),
    ("t05_chance_corrected", "73_chance_corrected"),
    ("t06_seed_intervals", "74_seed_intervals"),
    ("t07_within_encoder", "75_within_encoder"),
    ("t08_worked_examples", "76_worked_examples"),
    ("t09_two_level_bootstrap", "77_two_level_bootstrap"),
    ("t10_topk_overlap", "78_topk_overlap"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    report = []
    for stem, bank in MAPPING:
        src = SRC / f"{stem}.csv"
        if not src.exists():
            raise FileNotFoundError(f"missing smoke run table {src}; run analysis/reference_agreement/"
                                     f"{stem.replace('t0', 't0')}.py first")
        dst = DST / f"{bank}.csv"
        shutil.copyfile(src, dst)
        s1, s2 = sha256(src), sha256(dst)
        if s1 != s2:
            raise RuntimeError(f"copy corrupted {stem} -> {bank}: sha256 {s1} != {s2}")
        n_rows = sum(1 for _ in open(dst, encoding="utf-8")) - 1
        report.append({"pilot_table": f"{stem}.csv", "banked_table": f"{bank}.csv",
                       "sha256": s2, "n_data_rows": n_rows})
        print(f"banked {stem}.csv -> {bank}.csv ({n_rows} rows, sha256 {s2[:16]})")
    (ROOT / "runs_smoke" / "reference_agreement" / "BANKING_COPY_MANIFEST.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote banking manifest ({len(report)} tables)")


if __name__ == "__main__":
    main()
