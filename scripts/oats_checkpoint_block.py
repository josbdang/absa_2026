"""If a script wrote the block into the config, the declaration and the derivation
would come from the same code and the check would be vacuous -- it would compare
a number to itself. So this stage computes the block from VALIDATION RECORDS
ONLY, prints it, and stops. A person pastes it. `resolve_champion` then does its
job for real.

It reads:  <records-dir>/runs/*.json   (validation macro-F1 per seed)
It reads nothing sealed, of any family, and runs under a CLOSED SealGuard.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa_xai import round as R
from absa_xai.seal import SealGuard


def main() -> int:
    ap = argparse.ArgumentParser(description="print the OATS champion block")
    ap.add_argument("--records-dir", default="runs/oats_replication/train",
                    help="the round directory holding runs/*.json")
    ap.add_argument("--checkpoint-root", default="",
                    help="where the checkpoints live; default "
                         "<records-dir>/checkpoints")
    args = ap.parse_args()

    rdir = ROOT / args.records_dir
    ckroot = (ROOT / args.checkpoint_root) if args.checkpoint_root \
        else (rdir / "checkpoints")

    with SealGuard():
        recs = R.validation_records(rdir)
        if not recs:
            print(f"REFUSING: no validation records under {rdir}. Train first.",
                  file=sys.stderr)
            return 2
        usable = [r for r in recs if r.get("val_macro_f1") is not None
                  and r.get("phase") not in {"hp"}]
        if not usable:
            print(f"REFUSING: {len(recs)} record(s) under {rdir} and none carries "
                  f"val_macro_f1.", file=sys.stderr)
            return 2
        arms = sorted({str(r.get("arm")) for r in usable})
        if len(arms) != 1:
            print(f"REFUSING: {len(arms)} arms under {rdir}: {arms}. The OATS "
                  f"phase trains ONE arm over 5 seeds, so an arm RULE would "
                  f"be making a choice this round did not intend to offer.",
                  file=sys.stderr)
            return 2
        arm = arms[0]
        arm_rule = f"fixed:{arm}"
        produced = R.resolve_arms_rule(arm_rule, usable)
        if produced != [arm]:
            print(f"REFUSING: {arm_rule!r} resolves to {produced}, not "
                  f"[{arm!r}]. Printing a block the driver would reject is "
                  f"worse than printing nothing.", file=sys.stderr)
            return 2
        best = max(usable, key=lambda r: (float(r["val_macro_f1"]),
                                          -int(r["seed"] or 0)))
        seed = int(best["seed"])
        ckpt = ckroot / f"{arm}_seed{seed}"
        meta_path = ckpt / "checkpoint.json"
        meta = (json.loads(meta_path.read_text(encoding="utf-8"))
                if meta_path.is_file() else {})

    print()
    print("  Paste this into absa_xai/config/oats_explanation_audit.yaml, replacing")
    print("  the PLACEHOLDER block. Stage D refuses to run on the placeholders.")
    print()
    print("champion:")
    print(f"  records_dir: {rdir.relative_to(ROOT).as_posix()}")
    print(f'  arm_rule: "{arm_rule}"')
    print(f"  resolved_arm: {arm}")
    print("  seed_rule: val_best_seed_within_arm")
    print(f"  resolved_seed: {seed}")
    print(f"  checkpoint: {ckpt.relative_to(ROOT).as_posix()}")
    if meta:
        print(f"  model: {meta.get('model')}")
        print(f"  encoding: {meta.get('encoding')}")
        print(f"  max_length: {meta.get('max_length')}")
        print(f"  # model / encoding / max_length are read out of "
              f"{meta_path.name}: the model is EXPLAINED the way it was "
              f"TRAINED, and `load_champion` reads all three.")
    print()
    print(f"  # val macro-F1 {float(best['val_macro_f1']):.6f} over "
          f"{len(usable)} seed(s); spread "
          + ", ".join(f"{int(r['seed'])}={float(r['val_macro_f1']):.4f}"
                      for r in sorted(usable, key=lambda r: int(r["seed"]))))
    if not (ckpt / "checkpoint.json").is_file():
        print()
        print(f"  WARNING: {ckpt.relative_to(ROOT).as_posix()}/checkpoint.json "
              f"is not on disk. resolve_champion will refuse this block; Stage D "
              f"explains a TRAINED model or it explains nothing.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
