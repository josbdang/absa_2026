"""Expect roughly 10-15 minutes: the dominant cost is ~45 review-clustered bootstraps at
B=20,000 plus a nested B=3,000 Monte-Carlo-SD estimate per interval, each via
absa_xai.metrics.cluster_bootstrap_statistic.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
BANKED = os.path.join(ROOT, "analysis", "tables")
DEFAULT_SCRATCH = os.path.join(ROOT, "runs_smoke", "_analysis_scratch", "r3")

sys.path.insert(0, HERE)
import manifest

STEPS = ["compute_contrasts.py", "assemble_tables.py", "absolute_levels.py", "verdicts.py",
        "table_index.py"]


def main():
    parser = argparse.ArgumentParser(description="explanation-audit analysis tables",
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=None,
                        help=f"Output directory. Defaults to a SCRATCH directory "
                             f"({DEFAULT_SCRATCH}), never analysis/tables/, unless --promote "
                             f"is given.")
    parser.add_argument("--promote", action="store_true",
                        help="Write directly into analysis/tables/ (the banked location) and "
                             "refresh PROVENANCE.json at the end. Overrides --out. Use only "
                             "after comparing a prior scratch run with "
                             "analysis/explanation_audit/compare_regenerated.py.")
    args = parser.parse_args()

    if args.promote:
        out_dir = BANKED
    else:
        out_dir = os.path.abspath(args.out) if args.out else DEFAULT_SCRATCH
    os.makedirs(out_dir, exist_ok=True)

    manifest.reset()

    for step in STEPS:
        print("=" * 20, step, "=" * 20, flush=True)
        r = subprocess.run([sys.executable, os.path.join(HERE, step), out_dir])
        if r.returncode != 0:
            print("FAILED at", step, "-- stopping.", flush=True)
            sys.exit(r.returncode)

    if out_dir == BANKED:
        print("=" * 20, "write_provenance.py", "=" * 20, flush=True)
        r = subprocess.run([sys.executable, os.path.join(HERE, "write_provenance.py")])
        if r.returncode != 0:
            print("FAILED at write_provenance.py -- stopping.", flush=True)
            sys.exit(r.returncode)
        print("run_all.py: all steps completed. Tables written and certified in", out_dir)
    else:
        print("run_all.py: all steps completed. This was a SCRATCH run -- tables written to", out_dir)
        print("Compare against the banked tables before promoting:")
        print(f"    python analysis/explanation_audit/compare_regenerated.py {out_dir}")
        print("PROVENANCE.json was NOT refreshed (it certifies analysis/tables/ only; re-run "
              "with --promote after comparing, to write there and refresh the certificate).")


if __name__ == "__main__":
    main()
