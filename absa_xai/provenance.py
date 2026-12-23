"""
G4. A result file without provenance is not a result.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = ROOT / "absa_xai"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, streamed (the EduRABSA archive is 31 MB)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def config_hash(config: dict[str, Any]) -> str:
    """Stable hash of a config dict. Key order must not change the hash."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return _sha256_bytes(canonical.encode())[:16]


def code_hash() -> str:
    """
    Hash of every .py in absa_xai/, sorted by relative path.

    Deliberately NOT a git commit hash: this project is not guaranteed to be a
    git repository, and an uncommitted edit must still change the hash. If it did
    not, a result could be attributed to code that never ran.
    """
    h = hashlib.sha256()
    for p in sorted(CODE_DIR.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        h.update(p.relative_to(CODE_DIR).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def _pkg_version(name: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return None


def env_snapshot() -> dict[str, Any]:
    """Everything needed to explain why a number might not reproduce elsewhere."""
    snap: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": {
            name: _pkg_version(name)
            for name in (
                "torch", "transformers", "tokenizers", "datasets", "accelerate",
                "numpy", "scipy", "scikit-learn", "pandas",
                "shap", "lime", "captum", "sentencepiece", "protobuf", "pymupdf",
            )
        },
    }
    try:
        import torch

        snap["torch_cuda_available"] = torch.cuda.is_available()
        snap["torch_cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            snap["gpu"] = props.name
            snap["gpu_total_memory_gb"] = round(props.total_memory / 1024**3, 2)
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10, check=False,
            )
            if out.returncode == 0:
                snap["nvidia_driver"] = out.stdout.strip()
        except Exception:
            pass
    except ImportError:
        snap["torch_cuda_available"] = None
    return snap


def stamp(config: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    """The provenance block that goes into every result file. G4."""
    return {
        "config_hash": config_hash(config),
        "code_hash": code_hash(),
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_env(out_dir: str | Path, config: dict[str, Any] | None = None,
              extra: dict[str, Any] | None = None) -> Path:
    """
    Write env.json into a results directory, before the first arm runs.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = env_snapshot()
    if config is not None:
        payload["config_hash"] = config_hash(config)
    payload["code_hash"] = code_hash()
    if extra:
        payload.update(extra)
    path = out_dir / "env.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


CUBLAS_DETERMINISTIC_VALUES = (":4096:8", ":16:8")


def set_global_seed(seed: int, deterministic: bool = True,
                    strict: bool = False) -> dict[str, Any]:
    """
    Seed python / numpy / torch / cuda. Returns what was actually achieved, so
    the run record states where determinism held and where it did not, rather
    than asserting reproducibility we cannot deliver (G3).

    2. `warn_only=True`. With warn_only, an op that has no deterministic CUDA
       kernel prints a warning and runs the NON-deterministic one. So a run record
       reading "deterministic_algorithms: warn_only" states only that determinism
       was REQUESTED; it cannot state that it held, because the degradation is
       silent and nothing in the record distinguishes "no op degraded" from "an op
       degraded and we did not look". `strict=True` selects
       `use_deterministic_algorithms(True)`, which RAISES instead of degrading, so
       a completed run is itself the evidence.
    """
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    achieved: dict[str, Any] = {"seed": seed, "python": True, "numpy": True,
                                "strict_requested": strict}

    cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    achieved["cublas_workspace_config"] = cublas
    achieved["cublas_workspace_config_ok"] = cublas in CUBLAS_DETERMINISTIC_VALUES

    try:
        import torch
    except ImportError:
        achieved["torch"] = False
        return achieved

    if deterministic and strict and not achieved["cublas_workspace_config_ok"]:
        if torch.cuda.is_available():
            raise RuntimeError(
                f"strict determinism requested but CUBLAS_WORKSPACE_CONFIG="
                f"{cublas!r} at process start (need one of "
                f"{CUBLAS_DETERMINISTIC_VALUES}). It must be set BEFORE the "
                f"process starts -- setting it here is too late to be relied on. "
                f"In PowerShell:  $env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'"
            )

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    achieved["torch"] = True
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=not strict)
            achieved["deterministic_algorithms"] = "strict" if strict else "warn_only"
        except Exception as exc:
            achieved["deterministic_algorithms"] = f"unavailable: {exc}"
            if strict:
                raise RuntimeError(
                    f"strict determinism requested but "
                    f"torch.use_deterministic_algorithms(True) failed: {exc!r}. "
                    f"Refusing to continue -- a run that records 'strict' without "
                    f"having achieved it is worse than no determinism claim."
                ) from exc
        achieved["cudnn_deterministic"] = bool(torch.backends.cudnn.deterministic)
        achieved["cudnn_benchmark"] = bool(torch.backends.cudnn.benchmark)
    else:
        achieved["deterministic_algorithms"] = "disabled"
    return achieved


if __name__ == "__main__":
    print(json.dumps({"code_hash": code_hash(), "env": env_snapshot()}, indent=2))
