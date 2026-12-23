from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def is_under_results_main(path: Path | str) -> bool:
    resolved = Path(path).resolve()
    main = (ROOT / "runs").resolve()
    return resolved == main or main in resolved.parents


def refuse_results_main_revision(out_dir: Path | str, round_dir: str = "") -> Path:
    from absa_xai.round import refuse_write_into_closed_round
    resolved = Path(out_dir).resolve()
    refuse_write_into_closed_round(resolved / "probe.json", str(resolved))
    return resolved
