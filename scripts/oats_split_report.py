from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa_xai import qc as QC
from absa_xai.edurabsa import normalise_text
from absa_xai.oats import OATS_K_FRACTIONS

SPLITS = ("train", "val", "test")


def read_split(proc: Path, name: str) -> list[dict[str, str]]:
    p = proc / f"oats_{name}.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    with open(p, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    ap = argparse.ArgumentParser(description="summary of the OATS splits")
    ap.add_argument("--processed", default="data/processed")
    args = ap.parse_args()
    proc = ROOT / args.processed

    try:
        S = {n: read_split(proc, n) for n in SPLITS}
    except FileNotFoundError as exc:
        print(f"  MISSING: {exc}. The OATS splits have not been built.")
        return 2

    for n in SPLITS:
        rows = S[n]
        print(f"  {n:6s} {len(rows):6d} instances  "
              f"{len({r['review_id'] for r in rows}):5d} reviews  "
              f"{len({r['text'] for r in rows}):5d} distinct sentences")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ro = {r["review_id"] for r in S[a]} & {r["review_id"] for r in S[b]}
        to = ({normalise_text(r["text"]) for r in S[a]}
              & {normalise_text(r["text"]) for r in S[b]})
        flag = "OK" if (not ro and not to) else "LEAK"
        print(f"  {a}-{b}: shared reviews {len(ro)}, "
              f"shared normalised texts {len(to)}  [{flag}]")
    for n in SPLITS:
        rows = S[n]
        c = Counter(r["sentiment"] for r in rows)
        imp = sum(1 for r in rows if r.get("is_implicit_aspect") == "1")
        nog = sum(1 for r in rows if not r.get("opinion"))
        print(f"  {n:6s} labels {dict(sorted(c.items()))}  "
              f"NEUTRAL SUPPORT {c.get('Neu', 0)}  "
              f"implicit_aspect {imp} ({100 * imp / max(len(rows), 1):.1f}%)  "
              f"no_gold_span {nog} ({100 * nog / max(len(rows), 1):.1f}%)")

    from absa_xai.encoding import gold_word_mask, whitespace_words

    all_rows = [r for n in SPLITS for r in S[n]]

    ws_offenders = [(n, r["instance_id"]) for n in SPLITS for r in S[n]
                    if " ".join(r["text"].split()) != r["text"]]
    print()
    print(f"  [{'GREEN' if not ws_offenders else 'RED'}] WordSpace contract  "
          f"\" \".join(text.split()) == text on {len(all_rows)} rows: "
          f"{len(ws_offenders)} violation(s)"
          + (f", e.g. {ws_offenders[:3]}" if ws_offenders else ""))

    n_maskable = []
    for r in all_rows:
        words = whitespace_words(r["text"])
        asp = (r.get("aspect") or "").strip()
        drop = set(gold_word_mask(r["text"], asp)) if asp else set()
        n_maskable.append(len(words) - len(drop))
    print()
    for label, sched in (("EduRABSA", [0.05, 0.10, 0.20, 0.50]),
                         ("OATS", OATS_K_FRACTIONS)):
        g7c = QC.g7c_k_schedule_operability(n_maskable, sched)
        print(f"  [{g7c.status}] G7c {label} {sched}\n        {g7c.message}")

    g1 = QC.g1_no_leakage()
    print(f"  [{g1.status}] G1  {g1.message}")
    if g1.status != QC.GREEN:
        return 3
    if ws_offenders:
        return 5
    g7c = QC.g7c_k_schedule_operability(n_maskable, OATS_K_FRACTIONS)
    return 0 if g7c.status == QC.GREEN else 4


if __name__ == "__main__":
    sys.exit(main())
