"""
proves the environment can actually do the project's work.
"""
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("HF_HOME", os.path.join(ROOT, ".hf_cache"))

MODELS = [
    "bert-base-uncased",
    "roberta-base",
    "microsoft/deberta-v3-base",
    "distilbert-base-uncased",
]

failures = []


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


section("Versions")
import torch
import transformers

print(f"python       {sys.version.split()[0]}")
print(f"torch        {torch.__version__}")
print(f"transformers {transformers.__version__}")
print(f"cuda avail   {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu          {torch.cuda.get_device_name(0)}")
    print(f"vram GB      {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}")

major, minor = (int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
if (major, minor) < (2, 6):
    failures.append(f"torch {torch.__version__} < 2.6 -- deberta-v3-base will not load")

for import_name, pip_name in (
    ("sentencepiece", "sentencepiece"),
    ("google.protobuf", "protobuf"),
    ("shap", "shap"),
    ("lime", "lime"),
    ("captum", "captum"),
    ("sklearn", "scikit-learn"),
    ("datasets", "datasets"),
):
    try:
        mod = __import__(import_name, fromlist=["__version__"])
        print(f"{pip_name:<14} {getattr(mod, '__version__', 'ok')}")
    except Exception as exc:
        failures.append(f"import {pip_name} (as {import_name}): {exc}")
        print(f"{pip_name:<14} MISSING ({exc})")

section("Tokenizer + model load (3-class head)")
from transformers import AutoModelForSequenceClassification, AutoTokenizer

for name in MODELS:
    try:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=3)
        n_params = sum(p.numel() for p in model.parameters())
        enc = tok("The lecturer explained clearly.", "lecturer", return_tensors="pt")
        out = model(**enc)
        assert out.logits.shape == (1, 3), out.logits.shape
        print(f"OK   {name:<32} {type(tok).__name__:<24} {n_params:>12,} params")
        del model
    except Exception as exc:
        failures.append(f"{name}: {type(exc).__name__}: {exc}")
        print(f"FAIL {name}\n     {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=1)

section("Explainer stack smoke test")
try:
    import numpy as np
    import shap
    from lime.lime_text import LimeTextExplainer
    from captum.attr import LayerIntegratedGradients

    _ = LimeTextExplainer(class_names=["Pos", "Neg", "Neu"])
    _ = shap.maskers.Text
    _ = LayerIntegratedGradients
    _ = np.zeros(3)
    print("OK   shap / lime / captum import and instantiate")
except Exception as exc:
    failures.append(f"explainer stack: {type(exc).__name__}: {exc}")
    print(f"FAIL explainer stack: {type(exc).__name__}: {exc}")

section("RESULT")
if failures:
    print(f"{len(failures)} FAILURE(S):")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)
print("All checks passed.")
sys.exit(0)
