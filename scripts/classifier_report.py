from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa_xai import metrics as M
from absa_xai import provenance
from absa_xai import round as R
from absa_xai.seal import SealGuard

G6_FLOOR = 0.17648
G6_FLOOR_RULE = ("median of the five corrections-round `encoding`-phase "
                 "text_pair form-identical G6 values (0.3529695799130855), "
                 "halved, to 5 dp")
G6_FLOOR_SOURCE = "runs_smoke/corrections/encoding/runs/roberta-base_ce_text_pair_seed4*.json"

TIE_FLOOR = M.TIE_FLOOR


def load_runs(run_dir: Path) -> list[dict[str, Any]]:
    out = []
    for p in sorted(Path(run_dir).resolve().rglob("runs/*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        try:
            rel = str(p.relative_to(ROOT))
        except ValueError:
            rel = str(p)
        rec["_path"] = rel
        rec["_phase"] = p.parent.parent.name
        out.append(rec)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="The classifier benchmark's own end-of-round checks")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--winners", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    problems: list[str] = []
    notes: list[str] = []
    with SealGuard():
        cfg = R.load_config(args.config)
        run_dir = Path(args.run_dir)
        recs = load_runs(run_dir)
        if not recs:
            print(f"REFUSING: no run records under {run_dir}", file=sys.stderr)
            return 2
        winners = json.loads(Path(args.winners).read_text(encoding="utf-8"))["winners"]

        hashes = {r["provenance"]["code_hash"] for r in recs}
        if len(hashes) > 1:
            problems.append(
                f"{len(hashes)} DIFFERENT code hashes across the round's phases "
                f"{sorted(h[:8] for h in hashes)} -- these arms are not comparable "
                f"and must not be pooled (the stage_a defect)")

        hp_bad = []
        for r in recs:
            if r["_phase"] == "hp":
                continue
            model = r["config"]["model"]
            want = winners.get(model)
            if want is None:
                hp_bad.append(f"{r['_path']}: no hp winner recorded for {model!r}")
                continue
            for k in ("lr", "batch_size"):
                got = r["config"].get(k)
                if got is None or float(got) != float(want[k]):
                    hp_bad.append(f"{r['_path']}: {k}={got} but the selected value "
                                  f"for {model} is {want[k]}")
        problems += hp_bad

        g6_rows = []
        for r in recs:
            if r["_phase"] == "hp":
                continue
            g6 = r["g6"]
            val = g6.get("g6_binding_fraction_form_identical")
            val = g6["g6_binding_fraction"] if val is None else val
            is_asc = bool(r.get("is_asc", True))
            variant = str(r.get("data_variant", "asc"))
            n_pairs = int(g6.get("g6_n_pairs") or 0)
            defined = n_pairs > 0 and val == val
            row = {"tag": Path(r["_path"]).stem, "phase": r["_phase"],
                   "is_asc": is_asc, "data_variant": variant,
                   "g6": (val if defined else None), "g6_defined": defined,
                   "g6_n_pairs": n_pairs,
                   "floor": G6_FLOOR if is_asc else None}
            g6_rows.append(row)

            if not defined:
                if is_asc:
                    problems.append(
                        f"{row['tag']}: G6 is UNDEFINED (n_pairs={n_pairs}) on an "
                        f"arm recorded as ASC. An ASC arm must be testable for "
                        f"aspect conditioning; an untestable one is not a "
                        f"controlled arm.")
                elif variant != "asc":
                    notes.append(
                        f"{row['tag']}: G6 UNDEFINED, n_pairs=0, and that is "
                        f"CORRECT -- the literal-thesis-task splits have "
                        f"one row per review and no aspect column, so there is no "
                        f"aspect to permute. Undefined, NOT 0.000: the arm's "
                        f"0.000 means the model ignored an aspect it was offered; "
                        f"this means none was offered.")
                else:
                    problems.append(
                        f"{row['tag']}: G6 is UNDEFINED (n_pairs={n_pairs}) on the "
                        f" aspect-blind arm, which is built on the ASC splits "
                        f"and therefore HAS foil pairs. Expected exactly 0.000; "
                        f"getting no pairs at all means the foil machinery did "
                        f"not run.")
                continue

            if is_asc and val < G6_FLOOR:
                problems.append(
                    f"{row['tag']}: G6 {val:.4f} is BELOW the floor {G6_FLOOR} -- "
                    f"the model is not measurably using the aspect, so the arm is "
                    f"not ASC")
            if (not is_asc) and val > 0.0:
                problems.append(
                    f"{row['tag']}: the DOCUMENT-LEVEL arm scored G6 {val:.4f}, "
                    f"which must be exactly 0 by construction (the aspect never "
                    f"reaches the model). Something is feeding it the aspect.")
            if not is_asc:
                notes.append(f"{row['tag']}: G6 = {val:.4f} on the aspect-blind arm "
                             f"-- this is the measurement and the empirical "
                             f"demonstration that G6 CAN fail.")

        by_arm: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            if r["_phase"] == "hp":
                continue
            by_arm.setdefault(r["arm"], []).append(r)
        arms: dict[str, Any] = {}
        for arm, rows in sorted(by_arm.items()):
            f1 = [float(x["val"]["macro_f1"]) for x in rows]
            ece = [float(x["val"]["ece"]) for x in rows]
            summ = M.seed_summary(f1)
            arms[arm] = {
                "n_seeds": len(rows), "phase": rows[0]["_phase"],
                "is_asc": bool(rows[0].get("is_asc", True)),
                "data_variant": str(rows[0].get("data_variant", "asc")),
                "unit": str(rows[0].get("unit", "quadruplet")),
                "paired_with_asc_arms": bool(rows[0].get("paired_with_asc_arms", True)),
                "val_macro_f1": summ,
                "val_ece": M.seed_summary(ece),
                "tie_threshold_for_this_arm": M.tie_threshold(summ["std"]),
                "seeds": sorted(int(x["config"]["seed"]) for x in rows),
                "train_seconds_total": sum(float(x.get("train_seconds") or 0) for x in rows),
            }
            if len(rows) < 5 and rows[0]["_phase"] != "hp":
                problems.append(
                    f"{arm}: only {len(rows)} seed(s). Experimental rule 8 requires "
                    f"5 for a headline configuration, and a single-seed number is "
                    f"never presented as the result.")

        asc_arms = {k: a for k, a in arms.items()
                    if a["is_asc"] and a["data_variant"] == "asc"}
        variant_asc_arms = {k: a for k, a in arms.items()
                            if a["data_variant"] == "asc"}
        widest = max((a["val_macro_f1"]["std"] for a in asc_arms.values()), default=0.0)
        widest_any = max((a["val_macro_f1"]["std"] for a in arms.values()), default=0.0)
        widest_variant_asc = max(
            (a["val_macro_f1"]["std"] for a in variant_asc_arms.values()), default=0.0)
        report = {
            "provenance": provenance.stamp(cfg, seed=None),
            "run_dir": str(run_dir),
            "is_evidence_of": cfg.get("is_evidence_of"),
            "is_not_evidence_of": cfg.get("is_not_evidence_of"),
            "code_hashes": sorted(hashes),
            "hp_winners": winners,
            "arms": arms,
            "g6": g6_rows,
            "g6_floor": G6_FLOOR,
            "g6_floor_rule": G6_FLOOR_RULE,
            "g6_floor_source": G6_FLOOR_SOURCE,
            "tie_threshold_round": M.tie_threshold(widest),
            "tie_threshold_rule": "max(0.0077, widest across-seed std in this "
                                  "round) --: CARRIED, never narrowed",
            "widest_across_seed_std": widest,
            "widest_across_seed_std_source":
                "ASC arms only (is_asc == true AND data_variant == 'asc') -- "
                "An aspect-BLIND arm is not an ASC arm however its split "
                "family is named.",
            "widest_across_seed_std_including_other_tasks": widest_any,
            "widest_across_seed_std_over_asc_split_family": widest_variant_asc,
            "tie_threshold_under_superseded_filter":
                M.tie_threshold(widest_variant_asc),
            "arms_in_tie_threshold": sorted(asc_arms),
            "n_arms_excluded_from_tie_threshold": len(arms) - len(asc_arms),
            "problems": problems,
            "notes": notes,
            "total_train_hours": round(
                sum(float(r.get("train_seconds") or 0) for r in recs) / 3600.0, 2),
        }
        out_path = R.refuse_write_into_closed_round(args.out, "the round report")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 78)
    print(f"the classifier benchmark ROUND REPORT  ({len(recs)} run records, "
          f"{report['total_train_hours']} GPU-h of training)")
    print("=" * 78)
    for arm, a in sorted(report["arms"].items()):
        flag = "" if a["is_asc"] else "   [DOCUMENT-LEVEL, NOT ASC]"
        print(f"  {arm:52s} {a['val_macro_f1']['mean']:.4f} "
              f"+/- {a['val_macro_f1']['std']:.4f}  (n={a['n_seeds']}){flag}")
    print(f"\n  round tie threshold : {report['tie_threshold_round']:.6f} "
          f"(carried floor {TIE_FLOOR})")
    print(f"  widest seed std     : {widest:.6f}")
    for n in notes:
        print(f"  note: {n}")
    if problems:
        print(f"\n  {len(problems)} PROBLEM(S):")
        for p in problems:
            print(f"    - {p}")
        print("\n  These are reported, not silently tolerated. A round with "
              "problems is not a round with results.")
        return 1
    print("\n  no problems found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
