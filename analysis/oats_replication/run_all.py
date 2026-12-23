"""    python analysis/oats_replication/run_all.py [output_dir]
"""
import os, sys, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "analysis", "tables")
    r = subprocess.run([sys.executable, os.path.join(HERE, "compute_tables.py"), out_dir])
    if r.returncode != 0:
        sys.exit(r.returncode)
    r = subprocess.run([sys.executable, os.path.join(HERE, "write_provenance.py")])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
