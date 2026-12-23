"""READ-ONLY over runs/. Reads only the --out directory's own CSVs
(row counts) and the manifest. Writes only 41_table_index.csv into --out.
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import manifest

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "analysis", "tables")
os.makedirs(OUT, exist_ok=True)

files = sorted(f for f in manifest.read() if f != "41_table_index.csv")
idx_rows = []
for f in files:
    try:
        n = len(pd.read_csv(os.path.join(OUT, f)))
    except Exception:
        n = None
    idx_rows.append(dict(file=f, n_rows=n))
pd.DataFrame(idx_rows).to_csv(os.path.join(OUT, "41_table_index.csv"), index=False)
manifest.record("41_table_index.csv")
print("table_index.py done:", len(idx_rows), "The explanation audit tables indexed")
