"""WHAT IT DECIDES, AND ON WHAT
    For each MODEL, the (lr, batch_size) cell with the highest VALIDATION
    macro-F1, at one seed. Validation only; the test split is sealed and this
    script never opens it (`absa_xai.seal.SealGuard` is active for the whole run,
    so that is enforced rather than promised).

WHAT IT REPORTS THAT A WINNER ALONE WOULD HIDE
    The full cell table AND the spread. If the best and worst cells for a model
    are 0.002 apart, the "selected" hyper-parameters are noise and the paper
    should say so rather than implying a tuned configuration. That number is
    printed and stored as `selection_margin`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa_xai import round as R
from absa_xai.seal import SealGuard


def main() -> int:
    ap = argparse.ArgumentParser(description="select the classifier benchmark hyper-parameters per model")
    ap.add_argument("--config", required=True)
    ap.add_argument("--phase", default="hp")
    ap.add_argument("--out", help="default: <phase out_dir>/hp_winners.json")
    args = ap.parse_args()

    cfg = R.load_config(args.config)
    phase = cfg["phases"][args.phase]
    out_dir = ROOT / str(phase["out_dir"])
    out_path = Path(args.out) if args.out else (out_dir / "hp_winners.json")
    keys = list(phase.get("hyperparams_keys") or ("lr", "batch_size"))

    with SealGuard():
        runs_dir = out_dir / "runs"
        if not runs_dir.is_dir():
            print(f"REFUSING: {runs_dir} does not exist -- the hp phase has not run.",
                  file=sys.stderr)
            return 2
        rows: list[dict[str, Any]] = []
        hashes: set[str] = set()
        for p in sorted(runs_dir.glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            hashes.add((rec.get("provenance") or {}).get("code_hash"))
            rows.append({"tag": p.stem, "model": rec["config"]["model"],
                         "val_macro_f1": float(rec["val"]["macro_f1"]),
                         "val_ece": float(rec["val"]["ece"]),
                         "g6": (None if rec["g6"]["g6_binding_fraction"] is None
                                else float(rec["g6"]["g6_binding_fraction"])),
                         "train_seconds": rec.get("train_seconds"),
                         **{k: rec["config"][k] for k in keys}})
        if len(hashes) > 1:
            print(f"REFUSING: the hp runs span {len(hashes)} code hashes "
                  f"{sorted(str(h)[:8] for h in hashes)}. They are not comparable "
                  f"(this is the stage_a defect).", file=sys.stderr)
            return 2

        expected = R.expand_arms(phase)
        want_models = sorted({str(a["model"]) for a in expected})
        cells_per_model = len(expected) // max(len(want_models), 1)

        winners: dict[str, dict[str, Any]] = {}
        table: dict[str, list[dict[str, Any]]] = {}
        for model in want_models:
            cells = sorted([r for r in rows if r["model"] == model],
                           key=lambda r: (-r["val_macro_f1"], *[str(r[k]) for k in keys]))
            table[model] = cells
            if not cells:
                print(f"REFUSING: no completed hp run for {model!r}.", file=sys.stderr)
                return 2
            if len(cells) != cells_per_model:
                print(f"REFUSING: {model!r} has {len(cells)} completed cell(s) but "
                      f"the config declares {cells_per_model}. 'The best of the "
                      f"ones that finished' is not the best of the grid.",
                      file=sys.stderr)
                return 2
            best, worst = cells[0], cells[-1]
            winners[model] = {
                **{k: best[k] for k in keys},
                "val_macro_f1": best["val_macro_f1"],
                "from_tag": best["tag"],
                "selection_margin": round(best["val_macro_f1"] - worst["val_macro_f1"], 6),
                "runner_up_gap": round(best["val_macro_f1"] - cells[1]["val_macro_f1"], 6)
                if len(cells) > 1 else None,
            }
            print(f"  {model:36s} " + " ".join(f"{k}={best[k]}" for k in keys)
                  + f"  val macro-F1 {best['val_macro_f1']:.4f}"
                    f"  (grid spread {winners[model]['selection_margin']:.4f},"
                    f" runner-up gap {winners[model]['runner_up_gap']})")

        payload = {
            "selected_on": "validation macro-F1, 1 seed, per MODEL (not per "
                           "model x loss). The test split is sealed and was not "
                           "read by this script.",
            "phase": args.phase, "keys": keys,
            "code_hash": next(iter(hashes)),
            "winners": winners, "all_cells": table,
            "caveat": "a small `selection_margin` means the grid found nothing and "
                      "the choice is inside the noise; report it as such rather "
                      "than as a tuned configuration.",
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nhp winners -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
