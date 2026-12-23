"""Run:  .venv\\Scripts\\python.exe -m absa_xai.qc --gates G4,G8
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

GREEN, RED, PENDING, SKIP = "GREEN", "RED", "PENDING", "SKIP"


@dataclass
class GateResult:
    gate: str
    status: str
    message: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"gate": self.gate, "status": self.status,
                "message": self.message, "detail": self.detail}


G8_TAU_LINEARITY = 1e-4
G8_TAU_COMPLETENESS = 5e-2
G8_ABS_COMPLETENESS = 1e-2
G8_MIN_NONDEGENERATE = 0.50


def g8_check_construction(view_i, view_j, baseline_ids_i, baseline_ids_j) -> GateResult:
    """
    G8a + G8d, pure bookkeeping, no forward pass.
    """
    problems: list[str] = []
    for tag, view, base in (("i", view_i, baseline_ids_i), ("j", view_j, baseline_ids_j)):
        held = set(range(len(view.input_ids))) - set(view.text_positions)
        bad = [k for k in held if base[k] != view.input_ids[k]]
        if bad:
            problems.append(
                f"arm {tag}: baseline differs from input at {len(bad)} HELD positions "
                f"(first: {bad[:5]}) -- the aspect segment is being interpolated")
    if view_i.text_token_ids != view_j.text_token_ids:
        problems.append(
            f"review-text token sequences differ ({len(view_i.text_token_ids)} vs "
            f"{len(view_j.text_token_ids)}) -- attributions do not index the same "
            f"features and their difference is undefined (encoding="
            f"{view_i.encoding!r})")
    if problems:
        return GateResult("G8a/G8d", RED, "; ".join(problems))
    return GateResult("G8a/G8d", GREEN,
                      f"{len(view_i.text_positions)} review-text positions held-fixed "
                      f"construction verified; token sequences identical")


def g8_check_numeric(
    phi_i: np.ndarray, phi_j: np.ndarray, phi_contrastive: np.ndarray,
    g_x: float, g_x0: float,
    tau_lin: float = G8_TAU_LINEARITY, tau_comp: float = G8_TAU_COMPLETENESS,
) -> GateResult:
    """
    G8b linearity:      max_t |(phi_i - phi_j)_t - phi_AC,t| / max_t |phi_AC,t|
    G8c completeness:   |sum_t phi_AC,t - (g(x) - g(x0))| / |g(x) - g(x0)|
    """
    diff = phi_i - phi_j
    peak = max(float(np.max(np.abs(phi_contrastive))), 1e-12)
    lin = float(np.max(np.abs(diff - phi_contrastive))) / peak
    target = g_x - g_x0
    comp_abs = abs(float(np.sum(phi_contrastive)) - target)
    comp = comp_abs / max(abs(target), 1e-12)
    comp_ok = (comp <= tau_comp) or (comp_abs <= G8_ABS_COMPLETENESS)
    status = GREEN if (lin <= tau_lin and comp_ok) else RED
    return GateResult(
        "G8b/G8c", status,
        f"linearity residual {lin:.3e} (tau {tau_lin:g}); "
        f"completeness residual {comp:.3e} rel / {comp_abs:.3e} abs "
        f"(tau {tau_comp:g} rel or {G8_ABS_COMPLETENESS:g} abs)",
        {"linearity_residual": lin, "completeness_residual": comp,
         "completeness_residual_abs": comp_abs,
         "sum_phi": float(np.sum(phi_contrastive)), "g_x_minus_g_x0": target},
    )


def g8_binding_fraction(phi_contrastives: list[np.ndarray],
                        rel_floor: float = 1e-3) -> GateResult:
    if not phi_contrastives:
        return GateResult("G8e", RED, "no instances checked")
    frac = float(np.mean([
        (np.max(np.abs(p)) / max(np.max(np.abs(p)) + 1e-12, 1e-12)) > 0
        and np.max(np.abs(p)) > rel_floor
        for p in phi_contrastives
    ]))
    status = GREEN if frac >= G8_MIN_NONDEGENERATE else RED
    return GateResult("G8e", status,
                      f"non-degenerate contrast on {frac:.1%} of instances "
                      f"(floor {G8_MIN_NONDEGENERATE:.0%})",
                      {"binding_fraction": frac, "n": len(phi_contrastives)})


G6T_FOIL_POLICY = "category-sorted-cyclic-next-within-review/v1"


def g6t_category_foils(instances: Sequence[Any]) -> list[tuple[Any, str, int]]:
    """[(instance, foil_category, licensed)] in canonical order (review id, then
    instance id). `licensed` is 1 when the gold label must change (see above)."""
    by_review: dict[str, list[Any]] = {}
    for inst in instances:
        by_review.setdefault(str(inst.review_id), []).append(inst)
    out: list[tuple[Any, str, int]] = []
    for rid in sorted(by_review):
        group = sorted(by_review[rid], key=lambda i: i.instance_id)
        cats = sorted({str(i.category).strip() for i in group if (i.category or "").strip()})
        if len(cats) < 2:
            continue
        labels_of = {c: {i.sentiment for i in group if str(i.category).strip() == c}
                     for c in cats}
        for inst in group:
            c = str(inst.category or "").strip()
            if c not in cats:
                continue
            foil = cats[(cats.index(c) + 1) % len(cats)]
            out.append((inst, foil, int(inst.sentiment not in labels_of[foil])))
    return out


def g6t_target_conditioning(predict: Callable[[list[tuple[str, Any, Any]]], Sequence[int]],
                            encode_ids: Callable[[str, Any, Any], Sequence[int]],
                            instances: Sequence[Any], *, arm: str,
                            min_moved: int = 1) -> GateResult:
    """
    G6t on one trained category arm.

    `predict([(text, aspect, category), ...]) -> [label id, ...]` runs the arm;
    `encode_ids(text, aspect, category) -> input_ids` is the arm's own encoder, used
    ONLY to prove each perturbation reaches the input. Strata: `implicit` (the
    primary test for a category arm), `explicit`, `all`. RED when the implicit
    stratum has eligible pairs and fewer than `min_moved` of them move, or when any
    pair's perturbed input is byte-identical to its original (an invalid test).
    """
    foils = g6t_category_foils(instances)
    if not foils:
        return GateResult(f"G6t:{arm}", RED, "no eligible category-swap pair",
                          {"policy": G6T_FOIL_POLICY, "n_pairs": 0})
    orig = [(i.text, i.aspect, i.category) for i, _, _ in foils]
    pert = [(i.text, i.aspect, f) for i, f, _ in foils]
    identical = [k for k, (a, b) in enumerate(zip(orig, pert))
                 if list(encode_ids(*a)) == list(encode_ids(*b))]
    p0 = np.asarray(predict(orig))
    p1 = np.asarray(predict(pert))
    moved = p0 != p1
    lic = np.array([x for _, _, x in foils], dtype=bool)
    imp = np.array([bool(i.is_implicit_aspect) for i, _, _ in foils], dtype=bool)
    n_inst = {"implicit": sum(1 for i in instances if i.is_implicit_aspect),
              "explicit": sum(1 for i in instances if not i.is_implicit_aspect),
              "all": len(instances)}
    detail: dict[str, Any] = {"policy": G6T_FOIL_POLICY, "arm": arm,
                              "n_identical_perturbations": len(identical),
                              "min_moved": min_moved, "strata": {}}
    for name, sel in (("implicit", imp), ("explicit", ~imp), ("all", np.ones_like(imp))):
        n = int(sel.sum())
        detail["strata"][name] = {
            "n_instances": n_inst[name], "n_pairs": n,
            "eligible_fraction": (n / n_inst[name]) if n_inst[name] else None,
            "n_moved": int(moved[sel].sum()),
            "change_rate": float(moved[sel].mean()) if n else None,
            "n_licensed": int(lic[sel].sum()),
            "licensed_ceiling": float(lic[sel].mean()) if n else None,
            "n_moved_on_licensed": int((moved & lic)[sel].sum()),
            "n_moved_on_unlicensed": int((moved & ~lic)[sel].sum())}
    s_imp = detail["strata"]["implicit"]
    if identical:
        return GateResult(f"G6t:{arm}", RED,
                          f"{len(identical)} perturbation(s) leave input_ids unchanged -- "
                          f"not a test of the target", detail)
    s_all = detail["strata"]["all"]
    tested = "implicit" if s_imp["n_pairs"] else "all"
    detail["tested_stratum"] = tested
    s_t = detail["strata"][tested]
    if s_t["n_moved"] < min_moved:
        return GateResult(f"G6t:{arm}", RED,
                          f"{tested} category swap moved {s_t['n_moved']}/{s_t['n_pairs']} "
                          f"predictions: the arm is not shown to condition on the category",
                          detail)
    return GateResult(
        f"G6t:{arm}", GREEN,
        f"category swap moved {s_all['n_moved']}/{s_all['n_pairs']} (ceiling "
        f"{s_all['n_licensed']}/{s_all['n_pairs']}); implicit "
        f"{s_imp['n_moved']}/{s_imp['n_pairs']} (ceiling {s_imp['n_licensed']})", detail)


def g7_binding_fraction(name: str, bound_flags: list[bool],
                        lo: float = 0.05, hi: float = 0.95) -> GateResult:
    if not bound_flags:
        return GateResult(f"G7:{name}", RED, "no observations")
    frac = float(np.mean(bound_flags))
    status = GREEN if lo <= frac <= hi else RED
    return GateResult(f"G7:{name}", status,
                      f"binding fraction {frac:.1%} (operable band {lo:.0%}-{hi:.0%})",
                      {"binding_fraction": frac, "n": len(bound_flags)})


def g7c_k_schedule_operability(n_maskable: Sequence[int],
                               k_fractions: Sequence[float],
                               *, min_distinct: int = 3,
                               min_share_distinct: float = 0.80,
                               max_full_erasure: float = 0.02,
                               max_floor_share_any_point: float = 0.50) -> GateResult:
    """
    G7c. Does the top-k schedule produce DIFFERENT operators at its different
    points, on this corpus?

    THE OBVIOUS REMEDY IS A TRAP, WHICH IS WHY THIS GATE WATCHES BOTH ENDS.
    Switching to an ABSOLUTE k schedule removes the floor and creates a ceiling:
    measured on the same corpus, k in {1, 2, 4, 8} erases the ENTIRE maskable set
    on 23.81% of as-built instances, and under complete erasure every explainer
    scores identically -- a far more damaging degeneracy than two adjacent k
    values colliding. So the gate reports `full_erasure_share` alongside the
    distinct-k profile and is RED on either.
    """
    n_maskable = [int(x) for x in n_maskable]
    if not n_maskable:
        return GateResult("G7c", RED, "no instances")
    fr = [float(f) for f in k_fractions]
    if not fr or any(not (0.0 < f <= 1.0) for f in fr):
        return GateResult("G7c", RED, f"k fractions {fr} are not all in (0, 1]")
    per_point_floor = [0] * len(fr)
    n_dist: list[int] = []
    n_full = 0
    for n in n_maskable:
        if n <= 0:
            n_dist.append(0)
            continue
        ks = []
        for i, f in enumerate(fr):
            k = min(max(1, int(round(f * n))), n)
            ks.append(k)
            if k == 1:
                per_point_floor[i] += 1
        n_dist.append(len(set(ks)))
        if max(ks) >= n:
            n_full += 1
    N = len(n_maskable)
    share_distinct = sum(1 for d in n_dist if d >= min_distinct) / N
    full_share = n_full / N
    detail = {
        "n_instances": N,
        "k_fractions": fr,
        "share_with_at_least_min_distinct_k": share_distinct,
        "min_distinct": min_distinct,
        "mean_distinct_k": sum(n_dist) / N,
        "share_k_eq_1_per_point": [c / N for c in per_point_floor],
        "full_erasure_share": full_share,
        "n_maskable_mean": sum(n_maskable) / N,
        "n_maskable_median": sorted(n_maskable)[N // 2],
    }
    problems = []
    if share_distinct < min_share_distinct:
        problems.append(
            f"only {share_distinct:.1%} of instances get >= {min_distinct} "
            f"DISTINCT k values (need {min_share_distinct:.0%}): the schedule's "
            f"points collapse onto the k=1 floor, so the AOPC aggregate averages "
            f"one operator several times")
    worst_floor = max(detail["share_k_eq_1_per_point"])
    if worst_floor > max_floor_share_any_point:
        problems.append(
            f"the schedule's lowest point is k = 1 on {worst_floor:.1%} of "
            f"instances (max {max_floor_share_any_point:.0%}): that point "
            f"measures the floor, not the declared fraction. Reference: 23.4% on "
            f"EduRABSA's test under the explanation audit's schedule")
    if full_share > max_full_erasure:
        problems.append(
            f"{full_share:.1%} of instances have their ENTIRE maskable set erased "
            f"at the largest k (max {max_full_erasure:.0%}): every explainer "
            f"scores identically there, so the arm measures the cap")
    if problems:
        return GateResult("G7c", RED, "; ".join(problems), detail)
    return GateResult(
        "G7c", GREEN,
        f">= {min_distinct} distinct k on {share_distinct:.1%} of instances "
        f"(mean {detail['mean_distinct_k']:.2f} of {len(fr)}); full erasure "
        f"{full_share:.1%}; k=1 share per point "
        f"{[f'{s:.1%}' for s in detail['share_k_eq_1_per_point']]}",
        detail)


def g7d_declared_schedule_matches_corpus(
        split_prefix: str, k_fractions: Sequence[float], *,
        tol: float = 1e-9) -> GateResult:
    """
    G7d. Does the config's top-k schedule belong to the corpus the config names?

    G7c asks whether a schedule is OPERABLE on a set of instances, and it is the
    stronger test -- but it is only ever run where somebody remembered to run it,
    and it needs the instances. G7d asks a cheaper question at config-load time,
    from two scalars: `corpus.split_prefix` and `faithfulness.k_fractions`.

    SKIP, NOT RED, FOR AN UNDECLARED PREFIX. A corpus with no row in
    `oats.CORPUS_K_FRACTIONS` has declared no schedule, so there is nothing to
    contradict and a RED there would be a gate firing on absence of evidence.
    The SKIP names the prefix so it is visible rather than silent.

    Comparison is on the SET of fractions, not the order: `faithfulness.k_rows`
    evaluates every point independently and the aggregate is order-free, so a
    permutation is the same operator. Length changes ARE a mismatch: four points
    and three points are different AOPC aggregates.
    """
    from absa_xai.oats import CORPUS_K_FRACTIONS

    prefix = split_prefix
    try:
        declared = [float(f) for f in k_fractions]
    except (TypeError, ValueError):
        return GateResult("G7d", RED,
                          f"the config's k_fractions {k_fractions!r} are not all "
                          f"numbers, so the corpus schedule cannot be checked")
    if prefix not in CORPUS_K_FRACTIONS:
        return GateResult(
            "G7d", SKIP,
            f"corpus split_prefix {prefix!r} has no declared schedule in "
            f"oats.CORPUS_K_FRACTIONS (known: "
            f"{sorted(CORPUS_K_FRACTIONS)}); nothing to check against",
            {"split_prefix": prefix, "declared": declared})
    expected = [float(f) for f in CORPUS_K_FRACTIONS[prefix]]
    detail = {"split_prefix": prefix, "declared": declared, "expected": expected,
              "corpus_table": {k: list(v) for k, v in CORPUS_K_FRACTIONS.items()}}
    ok = (len(declared) == len(expected)
          and all(abs(a - b) <= tol
                  for a, b in zip(sorted(declared), sorted(expected))))
    if not ok:
        other = sorted(p for p, v in CORPUS_K_FRACTIONS.items()
                       if p != prefix
                       and len(v) == len(declared)
                       and all(abs(a - b) <= tol
                               for a, b in zip(sorted(float(x) for x in v),
                                               sorted(declared))))
        borrowed = (f" That IS the declared schedule for split_prefix "
                    f"{other[0]!r} -- this config has one corpus's data and "
                    f"another corpus's operator." if other else "")
        return GateResult(
            "G7d", RED,
            f"corpus split_prefix {prefix!r} has declared k_fractions "
            f"{expected}, but the config declares {declared}.{borrowed} "
            f"Different k schedules are DIFFERENT OPERATORS: they do not produce "
            f"comparable sufficiency / comprehensiveness / AOPC numbers, and the "
            f"declared one was chosen because G7c is RED on the other for this "
            f"corpus. Change the config, not this table.",
            detail)
    return GateResult(
        "G7d", GREEN,
        f"k_fractions {declared} match the declared schedule for corpus "
        f"split_prefix {prefix!r}", detail)


def g0_data_integrity(raw_dir: Path | None = None) -> GateResult:
    raw_dir = raw_dir or (ROOT / "data" / "raw")
    prof = ROOT / "analysis" / "tables" / "00_dataset_profile.csv"
    if not raw_dir.exists():
        return GateResult("G0", RED, f"{raw_dir} missing -- run scripts/fetch_data.py")
    if not prof.exists():
        return GateResult("G0", RED, "analysis/tables/00_dataset_profile.csv missing "
                                     "-- run python -m absa_xai.profile_data")
    import csv

    from absa_xai import provenance
    from absa_xai.edurabsa import RAW_FILES

    manifest = ROOT / "data" / "checksums" / "raw_sha256.json"
    bad: list[str] = []

    found: dict[str, Path] = {}
    for key, fname in RAW_FILES.items():
        matches = list(raw_dir.rglob(fname))
        if not matches:
            return GateResult("G0", RED, f"raw file missing: {fname}")
        found[fname] = matches[0]

    if not manifest.exists():
        manifest.parent.mkdir(parents=True, exist_ok=True)
        rec = {n: {"sha256": provenance.sha256_file(p), "bytes": p.stat().st_size}
               for n, p in sorted(found.items())}
        manifest.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        checksum_note = f"recorded {len(rec)} raw checksums (first run)"
    else:
        rec = json.loads(manifest.read_text(encoding="utf-8"))
        for n, p in sorted(found.items()):
            if n not in rec:
                bad.append(f"{n}: absent from checksum manifest")
                continue
            got = provenance.sha256_file(p)
            if got != rec[n]["sha256"]:
                bad.append(f"{n}: SHA-256 {got[:12]} != recorded {rec[n]['sha256'][:12]}")
        checksum_note = f"{len(rec)} raw checksums verified"

    rows = list(csv.DictReader(prof.open(encoding="utf-8")))
    want = {"train_val": (4000, 16500), "dev_test": (2500, 10537)}
    for r in rows:
        exp = want.get(r["split"])
        if exp and (int(r["reviews_total"]), int(r["quadruplets_kept"])) != exp:
            bad.append(f"{r['split']}: {r['reviews_total']}/{r['quadruplets_kept']} != {exp}")
    if bad:
        return GateResult("G0", RED, "; ".join(bad))
    return GateResult("G0", GREEN, f"{checksum_note}; corpus counts match the expected counts")












def g0b_external_integrity(sums_file: Path | None = None) -> GateResult:
    from absa_xai import provenance

    sums = sums_file or (ROOT / "data" / "checksums" / "oats_external.sha256")
    if not sums.exists():
        return GateResult("G0b", RED,
                          f"{sums.relative_to(ROOT) if sums.is_relative_to(ROOT) else sums} "
                          f"missing -- an external corpus with no recorded "
                          f"checksums is not verifiable")
    bad: list[str] = []
    n = 0
    for line in sums.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            bad.append(f"unparseable manifest line: {line[:60]!r}")
            continue
        want, rel = parts[0].lower(), parts[1].strip()
        p = ROOT / rel
        n += 1
        if not p.exists():
            bad.append(f"MISSING {rel}")
            continue
        got = provenance.sha256_file(p)
        if got != want:
            bad.append(f"CHANGED {rel} ({got[:12]} != {want[:12]})")
    if not n:
        return GateResult("G0b", RED, f"{sums.name} lists no files")
    if bad:
        return GateResult("G0b", RED, "; ".join(bad[:8]), {"problems": bad})
    return GateResult("G0b", GREEN,
                      f"{n} external file(s) match {sums.name}")


def g2_test_seal(stage: str, record_unseal: bool = False,
                 round_id: str | None = None,
                 allow_retry_after_abort: bool = False,
                 config_hash: str | None = None,
                 opening_extra: dict[str, Any] | None = None,
                 family: str = "edurabsa",
                 seal_init: bool = False) -> GateResult:
    from absa_xai import seal as _SEAL

    if family not in _SEAL.SEAL_FAMILIES:
        return GateResult("G2", RED, f"unknown corpus family {family!r}; "
                                     f"known: {list(_SEAL.SEAL_FAMILIES)}")
    test_csv = ROOT / "data" / "processed" / _SEAL.FAMILY_PRIMARY_NAME[family]
    gate_name = "G2" if family == "edurabsa" else f"G2[{family}]"
    if not test_csv.exists():
        return GateResult(gate_name, RED, f"{test_csv.name} missing -- the {family} "
                                          f"test split has not been built")
    return GateResult(gate_name, GREEN, f"{family} test split present ({test_csv.name})")


def record_seal_completion(stage: str, round_id: str | None = None,
                           family: str = "edurabsa") -> dict[str, Any]:
    from datetime import datetime, timezone

    return {"stage": stage, "family": family,
            "completed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}




def g2_join_open_opening(stage: str, round_id: str, substage: str,
                         family: str = "edurabsa") -> GateResult:
    return g2_test_seal(stage, family=family)


def g12_raw_source_readers(code_dirs: tuple[str, ...] = ("absa_xai", "scripts")
                           ) -> GateResult:
    """    WHAT IT MEASURES, statically, with `ast` rather than a regex over comments:

      (a) every call to `load_corpus(...)` that does NOT pass `splits=`. That
          function loads BOTH raw files, so an unrestricted call opens the sealed
          source. A call that passes `splits=` with a literal sequence is read:
          if `dev_test` is not in it, the call cannot touch the sealed source and
          is not a finding.
      (b) every module whose SOURCE contains the raw dev/test file name, which
          catches a reader that bypasses `load_corpus` entirely.
      (c) every module that references `edurabsa.RAW_FILES`, the table that maps
          `dev_test` to that file name. `qc.g0_data_integrity` reaches the sealed
          source exactly this way -- it iterates the table and SHA-256s each file
          -- and (a) and (b) alone did not see it. A detection rule that misses a
          reader the allowlist already names is a rule that would have reported
          the allowlist as stale rather than the code as unguarded, which is how
          an allowlist gets pruned in the wrong direction.

    Anything found must be listed in `absa_xai.seal.RAW_SOURCE_READERS` with a
    reason. The gate is also RED on a STALE allowlist entry -- a declared reader
    whose file no longer exists, or which no longer reads the raw source -- so
    the table cannot drift into a list of historical intentions.
    """
    import ast

    from absa_xai import seal as _SEAL

    declared = dict(_SEAL.RAW_SOURCE_READERS)
    raw_name = _SEAL.RAW_DEV_TEST_JSON.name
    raw_stem = raw_name.split(".")[0]

    found: dict[str, list[str]] = {}
    scanned = 0
    bases: list[Path] = []
    for d in code_dirs:
        base = ROOT / d
        if not base.is_dir():
            continue
        bases.append(base.resolve())
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            scanned += 1
            try:
                rel = p.relative_to(ROOT).as_posix()
            except ValueError:
                rel = p.as_posix()
            src = p.read_text(encoding="utf-8-sig")
            hits: list[str] = []
            if raw_stem in src:
                hits.append(f"names {raw_name} directly")
            try:
                tree = ast.parse(src, filename=str(p))
            except SyntaxError as exc:
                return GateResult("G12", RED,
                                  f"{rel} does not parse ({exc}); G12 cannot "
                                  f"establish who reads the sealed source while "
                                  f"a module in the scan is unparseable")
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and node.id == "RAW_FILES":
                    hits.append(f"line {node.lineno}: references "
                                f"edurabsa.RAW_FILES, which maps `dev_test` to "
                                f"the sealed raw file")
                    continue
                if isinstance(node, ast.Attribute) and node.attr == "RAW_FILES":
                    hits.append(f"line {node.lineno}: references "
                                f"<module>.RAW_FILES, which maps `dev_test` to "
                                f"the sealed raw file")
                    continue
                if not isinstance(node, ast.Call):
                    continue
                fn = node.func
                name = (fn.attr if isinstance(fn, ast.Attribute)
                        else fn.id if isinstance(fn, ast.Name) else "")
                if name not in ("load_corpus", "load_file"):
                    continue
                if name == "load_file":
                    hits.append(f"line {node.lineno}: load_file(...) -- the raw "
                                f"parser, callable on either raw file")
                    continue
                kw = {k.arg: k.value for k in node.keywords if k.arg}
                if "splits" not in kw:
                    hits.append(f"line {node.lineno}: load_corpus(...) with no "
                                f"`splits=` -- loads BOTH raw files")
                    continue
                v = kw["splits"]
                if isinstance(v, (ast.Tuple, ast.List, ast.Set)):
                    names = [e.value for e in v.elts
                             if isinstance(e, ast.Constant)
                             and isinstance(e.value, str)]
                    if len(names) != len(v.elts):
                        hits.append(f"line {node.lineno}: load_corpus(splits=...) "
                                    f"with a non-literal element -- G12 cannot "
                                    f"read it, so it is treated as a reader")
                    elif "dev_test" in names:
                        hits.append(f"line {node.lineno}: "
                                    f"load_corpus(splits={names})")
                else:
                    hits.append(f"line {node.lineno}: load_corpus(splits=<expr>) "
                                f"-- not a literal, so G12 cannot rule the "
                                f"sealed source out")
            if hits:
                found[rel] = hits

    undeclared = {k: v for k, v in found.items() if k not in declared}
    def _in_scope(mod: str) -> bool:
        target = (ROOT / mod).resolve()
        return any(target == b or b in target.parents for b in bases)

    stale = sorted(m for m in set(declared) - set(found) if _in_scope(m))
    if undeclared:
        lines = "; ".join(f"{k} [{', '.join(v)}]" for k, v in sorted(undeclared.items()))
        return GateResult(
            "G12", RED,
            f"{len(undeclared)} module(s) can reach the SEALED raw dev/test "
            f"source and are NOT declared in absa_xai.seal.RAW_SOURCE_READERS: "
            f"{lines}. Either restrict the read "
            f"(`load_corpus(splits=(\"train_val\",))`) or declare the module "
            f"with the reason a reviewer should check it against.",
            {"undeclared": undeclared, "declared": sorted(declared)})
    if stale:
        return GateResult(
            "G12", RED,
            f"absa_xai.seal.RAW_SOURCE_READERS declares {stale} as reader(s) of "
            f"the sealed raw source, and none of them reads it any more (or the "
            f"file is gone). An allowlist that outlives its entries stops being "
            f"a statement about the code; remove them.",
            {"stale": stale, "found": sorted(found)})
    return GateResult(
        "G12", GREEN,
        f"{len(found)} declared reader(s) of the raw dev/test source across "
        f"{scanned} module(s), and no undeclared one: {sorted(found)}",
        {"readers": found})


def g13_no_unguarded_test_text(root: Path | None = None,
                               fingerprint_path: Path | None = None) -> GateResult:
    """    The detector, its decision rule and its known holes live in
    `absa_xai/sealed_text.py`'s docstring; this wrapper only adapts the result.
    It never opens `test.csv`: it compares hashed 8-word windows against the
    fingerprint file that `python -m absa_xai.sealed_text build` wrote once.
    `root` / `fingerprint_path` exist for the tests, which run it on a temp tree.
    """
    from absa_xai import sealed_text as _TTG

    ok, msg, detail = _TTG.evaluate(
        root=root or ROOT,
        fingerprint_path=fingerprint_path or _TTG.FINGERPRINT_PATH)
    return GateResult("G13", GREEN if ok else RED, msg, detail)


def g4_provenance() -> GateResult:
    from absa_xai import provenance

    snap = provenance.env_snapshot()
    missing = [k for k, v in snap["packages"].items()
               if v is None and k in ("torch", "transformers", "numpy", "scikit-learn")]
    if missing:
        return GateResult("G4", RED, f"missing required packages: {missing}")
    return GateResult("G4", GREEN,
                      f"code_hash={provenance.code_hash()} torch={snap['packages']['torch']} "
                      f"cuda={snap.get('torch_cuda_available')}",
                      {"env": snap})


def g1_no_leakage() -> GateResult:
    """
    G1. Splits must be disjoint at the REVIEW level, and no normalised review text
    may cross a split boundary.

      (a) review-level disjointness -- catches an instance-level split, which
          would put two quadruplets of one review on opposite sides of the
          boundary and leak the text;
      (b) duplicate normalised TEXT across splits -- catches the subtler case
          where two DIFFERENT review ids carry the same text. EduRABSA's two
          published files were annotated in separate batches but do share a few
          review texts; left alone those are memorisable test items sitting in
          the training set. data_pipeline.py drops them from train_val (never
          from the test set) and records the count.
    """
    import csv as _csv

    from absa_xai.edurabsa import normalise_text as _normalise_text

    proc = ROOT / "data" / "processed"
    manifest_p = proc / "manifest.json"
    if not manifest_p.exists():
        return GateResult("G1", RED, "data/processed/manifest.json missing -- "
                                     "run: python -m absa_xai.data_pipeline")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    reviews: dict[str, set[str]] = {}
    texts: dict[str, set[str]] = {}
    collisions: dict[str, int] = {}

    for split in ("train", "val", "test"):
        p = proc / f"{split}.csv"
        if not p.exists():
            return GateResult("G1", RED, f"missing split file {p.name}")
        r_ids, t_norm, n_coll, n_rows = set(), set(), 0, 0
        with open(p, newline="", encoding="utf-8") as fh:
            for row in _csv.DictReader(fh):
                n_rows += 1
                r_ids.add(row["review_id"])
                t_norm.add(_normalise_text(row["text"]))
                if row["is_collision"] == "1":
                    n_coll += 1
        reviews[split], texts[split], collisions[split] = r_ids, t_norm, n_coll
        if n_rows == 0:
            return GateResult("G1", RED, f"{split}.csv is empty")

    problems: list[str] = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared_r = reviews[a] & reviews[b]
        if shared_r:
            problems.append(f"{len(shared_r)} review id(s) shared between {a} and {b}")
        shared_t = texts[a] & texts[b]
        if shared_t:
            problems.append(f"{len(shared_t)} normalised text(s) shared between {a} and {b}")

    rec = manifest.get("splits", {}).get("test", {}).get("ceiling", {})
    if rec:
        got = collisions["test"]
        exp = rec.get("quadruplets_in_conflicting_inputs")
        if exp is not None and got != exp:
            problems.append(
                f"test collision count {got} != manifest {exp} -- the collision policy "
                f"(keep both, never collapse) may have changed")

    doc_note = "document-level splits not built yet"
    doc_paths = {sp: proc / f"doclevel_{sp}.csv" for sp in ("train", "val", "test")}
    if all(p.exists() for p in doc_paths.values()):
        doc_reviews: dict[str, set[str]] = {}
        for sp, p in doc_paths.items():
            with open(p, newline="", encoding="utf-8") as fh:
                doc_reviews[sp] = {row["review_id"] for row in _csv.DictReader(fh)}
            if not doc_reviews[sp]:
                problems.append(f"doclevel_{sp}.csv is empty")
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            shared = doc_reviews[a] & doc_reviews[b]
            if shared:
                problems.append(f"{len(shared)} review id(s) shared between "
                                f"doclevel {a} and {b}")
        for sp in ("train", "val", "test"):
            extra = doc_reviews[sp] - reviews[sp]
            if extra:
                problems.append(
                    f"{len(extra)} review(s) are in doclevel_{sp}.csv but NOT in "
                    f"{sp}.csv -- the two split families disagree about which "
                    f"reviews belong to {sp}, which is leakage across files")
        doc_note = (f"document-level splits agree with the ASC partition "
                    f"(train {len(doc_reviews['train'])} / "
                    f"val {len(doc_reviews['val'])} / "
                    f"test {len(doc_reviews['test'])} reviews)")

    oats_note = "OATS splits not built yet"
    oats_paths = {sp: proc / f"oats_{sp}.csv" for sp in ("train", "val", "test")}
    if any(p.exists() for p in oats_paths.values()):
        missing_oats = sorted(p.name for p in oats_paths.values() if not p.exists())
        if missing_oats:
            problems.append(
                f"the OATS family is PARTIALLY built: {missing_oats} missing. A "
                f"half-built external corpus is not a corpus this gate can clear")
        else:
            o_reviews: dict[str, set[str]] = {}
            o_texts: dict[str, set[str]] = {}
            o_rows: dict[str, int] = {}
            for sp, p in oats_paths.items():
                with open(p, newline="", encoding="utf-8-sig") as fh:
                    rr = list(_csv.DictReader(fh))
                o_rows[sp] = len(rr)
                o_reviews[sp] = {r["review_id"] for r in rr}
                o_texts[sp] = {_normalise_text(r["text"]) for r in rr}
                if not rr:
                    problems.append(f"oats_{sp}.csv is empty")
            for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
                sr = o_reviews[a] & o_reviews[b]
                if sr:
                    problems.append(f"{len(sr)} OATS review id(s) shared between "
                                    f"{a} and {b}")
                st = o_texts[a] & o_texts[b]
                if st:
                    problems.append(f"{len(st)} OATS normalised sentence text(s) "
                                    f"shared between {a} and {b}")
            oats_note = (f"OATS family review-level disjoint, no shared normalised "
                         f"sentence text (train {o_rows['train']} / val "
                         f"{o_rows['val']} / test {o_rows['test']} instances; "
                         f"{len(o_reviews['train'])}/{len(o_reviews['val'])}/"
                         f"{len(o_reviews['test'])} reviews)")

    if problems:
        return GateResult("G1", RED, "; ".join(problems))
    return GateResult(
        "G1", GREEN,
        f"review-level disjoint and no shared normalised text across any pair "
        f"(train {len(reviews['train'])} / val {len(reviews['val'])} / "
        f"test {len(reviews['test'])} reviews); collision counts match the "
        f"manifest; {doc_note}; {oats_note}",
    )


def g4b_code_hash_homogeneity(results_dir: str | Path) -> GateResult:
    """
    G4b -- every run in one results directory must share ONE code_hash.
    """
    d = Path(results_dir) / "runs"
    if not d.exists():
        return GateResult("G4b", RED, f"{d} does not exist")
    hashes: dict[str, list[str]] = {}
    for p in sorted(d.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return GateResult("G4b", RED, f"{p.name}: unreadable ({exc})")
        h = (rec.get("provenance") or {}).get("code_hash")
        if not h:
            return GateResult("G4b", RED, f"{p.name}: no code_hash -- not a result (G4)")
        hashes.setdefault(h, []).append(p.stem)
    if not hashes:
        return GateResult("G4b", RED, f"no run files in {d}")
    if len(hashes) > 1:
        detail = "; ".join(f"{h[:8]}: {len(v)} run(s) e.g. {v[0]}" for h, v in hashes.items())
        return GateResult(
            "G4b", RED,
            f"{len(hashes)} DIFFERENT code hashes in one results directory -- "
            f"these runs are not comparable and must not be pooled. {detail}")
    return GateResult("G4b", GREEN,
                      f"all {sum(len(v) for v in hashes.values())} runs share "
                      f"code_hash {next(iter(hashes))[:8]}")


G4C_ALWAYS_IGNORED = ("out_dir", "save_checkpoint")


def g4c_config_homogeneity(results_dir: str | Path,
                           vary: tuple[str, ...] = ("seed",)) -> GateResult:
    from absa_xai import provenance

    d = Path(results_dir) / "runs"
    if not d.exists():
        return GateResult("G4c", RED, f"{d} does not exist")
    ignored = set(G4C_ALWAYS_IGNORED) | set(vary)
    groups: dict[str, list[str]] = {}
    exemplar: dict[str, dict[str, Any]] = {}
    for p in sorted(d.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return GateResult("G4c", RED, f"{p.name}: unreadable ({exc})")
        cfg = rec.get("config")
        if not cfg:
            return GateResult("G4c", RED,
                              f"{p.name}: no `config` block -- the arm's own "
                              f"hyperparameters are not recorded, so homogeneity "
                              f"cannot be checked at all")
        recorded = (rec.get("provenance") or {}).get("config_hash")
        if recorded and provenance.config_hash(cfg) != recorded:
            return GateResult("G4c", RED,
                              f"{p.name}: the `config` block does not hash to its "
                              f"recorded provenance.config_hash -- the record was "
                              f"altered after it was written")
        stripped = {k: v for k, v in cfg.items() if k not in ignored}
        h = provenance.config_hash(stripped)
        groups.setdefault(h, []).append(p.stem)
        exemplar.setdefault(h, stripped)
    if not groups:
        return GateResult("G4c", RED, f"no run files in {d}")
    if len(groups) > 1:
        keys = sorted({k for e in exemplar.values() for k in e})
        differing = [k for k in keys
                     if len({json.dumps(e.get(k), sort_keys=True, default=str)
                             for e in exemplar.values()}) > 1]
        detail = "; ".join(f"{h[:8]}: {len(v)} run(s) e.g. {v[0]}"
                           for h, v in groups.items())
        return GateResult(
            "G4c", RED,
            f"{len(groups)} DIFFERENT arm configurations in one results directory "
            f"(varying keys allowed: {sorted(ignored)}). Fields that differ: "
            f"{differing or '(none outside the allowed set -- key SETS differ)'}. "
            f"{detail}",
            {"groups": {h: v for h, v in groups.items()}, "differing_keys": differing})
    return GateResult("G4c", GREEN,
                      f"all {sum(len(v) for v in groups.values())} runs share one arm "
                      f"configuration modulo {sorted(ignored)} "
                      f"(config_hash {next(iter(groups))[:8]})")


G3_REPLAY_DIR = ROOT / "runs_smoke" / "g3_replay"
G3_REPLAY_RECORD = G3_REPLAY_DIR / "G3_REPLAY.json"
G6_FOIL_MANIFEST = ROOT / "data" / "processed" / ".g6_foils.json"
G3A_SPLITS = ("train", "val")


def g3a_foil_determinism(allow_record: bool = False) -> GateResult:
    from absa_xai import foils
    from absa_xai.dataset import load_split

    proc = ROOT / "data" / "processed"
    got: dict[str, Any] = {}
    for split in G3A_SPLITS:
        p = proc / f"{split}.csv"
        if not p.exists():
            return GateResult("G3a", RED, f"missing {p.name} -- run absa_xai.data_pipeline")
        pairs = foils.foil_pairs(load_split(p))
        got[split] = foils.foil_summary(pairs)

    if not G6_FOIL_MANIFEST.exists():
        if not allow_record:
            return GateResult(
                "G3a", RED,
                f"no foil manifest at {G6_FOIL_MANIFEST.relative_to(ROOT)}, so there "
                f"is nothing to verify against and this gate would be recording, not "
                f"checking. If the splits are new and this is deliberate, record it "
                f"explicitly:  python -m absa_xai.qc --gates G3A --allow-record",
                {"foils": got})
        G6_FOIL_MANIFEST.write_text(json.dumps(got, indent=2), encoding="utf-8")
        return GateResult("G3a", GREEN,
                          f"RECORDED (not verified) G6 foil digests on explicit "
                          f"--allow-record: "
                          + ", ".join(f"{s}={got[s]['foil_digest']}" for s in got),
                          {"foils": got})

    rec = json.loads(G6_FOIL_MANIFEST.read_text(encoding="utf-8"))
    bad: list[str] = []
    for split, cur in got.items():
        old = rec.get(split)
        if old is None:
            bad.append(f"{split}: absent from the manifest")
        elif old.get("foil_policy") != cur["foil_policy"]:
            bad.append(f"{split}: foil policy changed "
                       f"({old.get('foil_policy')} -> {cur['foil_policy']}) -- every "
                       f"recorded G6 number was measured under the old rule")
        elif old.get("foil_digest") != cur["foil_digest"]:
            bad.append(f"{split}: foil digest {cur['foil_digest']} != recorded "
                       f"{old.get('foil_digest')} -- the G6 sample is NOT reproducible "
                       f"Every G6 number measured "
                       f"under the recorded digest is incomparable with anything "
                       f"measured now. Do NOT delete the manifest to clear this: if "
                       f"the splits changed deliberately, re-record with an explicit "
                       f"`--allow-record`")
    if bad:
        return GateResult("G3a", RED, "; ".join(bad), {"foils": got})
    return GateResult("G3a", GREEN,
                      "G6 foil selection reproduces across processes ("
                      + ", ".join(f"{s}: {got[s]['n_pairs']} pairs, "
                                  f"digest {got[s]['foil_digest']}" for s in got) + ")",
                      {"foils": got})


def g3b_training_replay() -> GateResult:
    from absa_xai import provenance

    if not G3_REPLAY_RECORD.exists():
        return GateResult(
            "G3b", RED,
            f"no training-replay record at {G3_REPLAY_RECORD.relative_to(ROOT)}. "
            f"Produce one with:  python -m absa_xai.round --config "
            f"absa_xai/config/corrections.yaml --phase g3_replay")
    rec = json.loads(G3_REPLAY_RECORD.read_text(encoding="utf-8"))
    now = provenance.code_hash()
    if rec.get("code_hash") != now:
        return GateResult(
            "G3b", RED,
            f"the replay was run on code_hash {str(rec.get('code_hash'))[:8]} but the "
            f"current code_hash is {now[:8]}. absa_xai/ has changed since determinism "
            f"was proven; re-run the replay phase.")
    if rec.get("status") != "PASS":
        return GateResult("G3b", RED,
                          f"recorded replay status {rec.get('status')!r}: "
                          f"{rec.get('message')}", rec)
    achieved = rec.get("determinism_achieved")
    if achieved != "strict":
        return GateResult(
            "G3b", RED,
            f"the replay PASSed but its recorded determinism_achieved is "
            f"{achieved!r}, not 'strict' (requested: "
            f"{rec.get('determinism_requested')!r}). Two runs agreeing under "
            f"warn_only is evidence about those two runs, not a determinism claim. "
            f"Re-run the replay phase with `determinism: strict`.", rec)
    if rec.get("cublas_workspace_config_ok") is not True:
        return GateResult(
            "G3b", RED,
            f"the replay ran with CUBLAS_WORKSPACE_CONFIG="
            f"{rec.get('cublas_workspace_config')!r}, which is not a deterministic "
            f"value. Set it in the calling .ps1 before python starts.", rec)
    return GateResult("G3b", GREEN,
                      f"{rec.get('arm')} replayed bit-identically on code_hash "
                      f"{now[:8]}, determinism_achieved=strict ({rec.get('utc')})", rec)


def g3_determinism(allow_record: bool = False) -> GateResult:
    a, b = g3a_foil_determinism(allow_record), g3b_training_replay()
    status = GREEN if a.status == GREEN and b.status == GREEN else RED
    return GateResult("G3", status, f"[G3a] {a.message} | [G3b] {b.message}",
                      {"G3a": a.as_dict(), "G3b": b.as_dict()})


G10_PROB_TOL = 1e-4
G10_DEFAULT_N = 100


def g10_explained_model_identity(checkpoint_dir, preds_csv, split_csv=None,
                                 n: int = G10_DEFAULT_N,
                                 prob_tol: float = G10_PROB_TOL) -> GateResult:
    """
    Assert the EXPLANATION forward path reproduces the TRAINING forward path.

    `preds_csv` is the per-instance file `train.py` wrote for this checkpoint
    (instance_id, gold, pred, p_pos, p_neg, p_neu). `split_csv` is the split those
    predictions were made on (default: validation -- NEVER the test split from a
    non-evaluation stage; G2 owns that and `absa_xai.seal` enforces it).

    Sampling is the FIRST `n` rows of the preds file, in file order: deterministic,
    no RNG, no seed to record. `n <= 0` checks every row.
    """
    import csv as _csv

    ckpt = Path(checkpoint_dir)
    preds_path = Path(preds_csv)
    split = Path(split_csv) if split_csv else (ROOT / "data" / "processed" / "val.csv")
    for label, path in (("checkpoint dir", ckpt), ("predictions", preds_path),
                        ("split", split)):
        if not path.exists():
            return GateResult("G10", RED, f"{label} not found: {path}")
    meta_path = ckpt / "checkpoint.json"
    if not meta_path.exists():
        return GateResult("G10", RED,
                          f"{meta_path} missing -- a checkpoint without its "
                          f"selection record cannot be identified")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from absa_xai import encoding as ENC
        from absa_xai import explain as EX
        from absa_xai.dataset import LABEL2ID, load_split
    except Exception as exc:
        return GateResult("G10", RED, f"cannot import the explanation stack: {exc!r}")

    with preds_path.open(newline="", encoding="utf-8") as fh:
        rows = list(_csv.DictReader(fh))
    if not rows:
        return GateResult("G10", RED, f"{preds_path} is empty")
    if n and n > 0:
        rows = rows[:n]
    by_id = {i.instance_id: i for i in load_split(split)}
    missing = [r["instance_id"] for r in rows if r["instance_id"] not in by_id]
    if missing:
        return GateResult("G10", RED,
                          f"{len(missing)} predicted instance_id(s) are absent from "
                          f"{split.name} (first: {missing[0]}) -- these predictions "
                          f"were not made on this split")

    tok = AutoTokenizer.from_pretrained(str(ckpt))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(ckpt), dtype=torch.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    target_input = str(meta.get("target_input") or "aspect")
    clf = EX.AspectClassifier(
        model, tok,
        encoding=str(meta.get("encoding", "text_pair")),
        max_length=int(meta.get("max_length", ENC.DEFAULT_MAX_LENGTH)),
        device=device, target_input=target_input)

    prob_cols = ["p_pos", "p_neg", "p_neu"]
    id2label = {v: k for k, v in LABEL2ID.items()}
    n_label_disagree, max_dp, n_implicit = 0, 0.0, 0
    first_bad, worst_dp_id = None, None
    for r in rows:
        inst = by_id[r["instance_id"]]
        n_implicit += int(inst.is_implicit_aspect)
        pred, probs = clf.predict_one(
            inst.text, inst.aspect,
            category=inst.category if target_input != "aspect" else None)
        if id2label[pred] != r["pred"]:
            n_label_disagree += 1
            first_bad = first_bad or r["instance_id"]
        dp = max(abs(float(probs[k]) - float(r[c])) for k, c in enumerate(prob_cols))
        if dp > max_dp:
            max_dp, worst_dp_id = dp, r["instance_id"]

    detail = {"n_checked": len(rows), "n_implicit": n_implicit,
              "n_label_disagreements": n_label_disagree,
              "max_abs_prob_delta": max_dp, "worst_instance": worst_dp_id,
              "prob_tol": prob_tol, "checkpoint": str(ckpt),
              "preds": str(preds_path), "split": str(split),
              "target_input": target_input,
              "selected_epoch": meta.get("selected_epoch")}
    if n_label_disagree:
        return GateResult("G10", RED,
                          f"the explained model is NOT the trained model: "
                          f"{n_label_disagree}/{len(rows)} predicted labels differ "
                          f"(first: {first_bad}). Every attribution from this "
                          f"checkpoint would explain a different classifier.",
                          detail)
    if max_dp > prob_tol:
        return GateResult("G10", RED,
                          f"labels agree on all {len(rows)} instances but the "
                          f"probabilities differ by up to {max_dp:.2e} > "
                          f"{prob_tol:.0e} (worst: {worst_dp_id}). The two forward "
                          f"paths are not the same computation; find the difference "
                          f"before attributing.", detail)
    return GateResult("G10", GREEN,
                      f"explanation path reproduces training predictions on "
                      f"{len(rows)}/{len(rows)} instances ({n_implicit} implicit), "
                      f"max |dp| {max_dp:.1e}", detail)




_FAITH_REQUIRED = (
    "instance_id", "explainer", "operator", "axis", "kind", "k_frac", "value",
    "p_full", "is_implicit", "stratum",
    "soft_sd", "soft_draws", "n_k",
    "n_k_degenerate", "n_k_defined",
    "n_draws", "value_draw_sd",
    "aspect_span_match_mode", "aspect_span_n_occurrences",
)
_FAITH_DECLARED = _FAITH_REQUIRED + (
    "k", "n_words", "n_maskable", "n_selected", "p_perturbed",
    "k_ge_n_maskable", "no_candidates", "aspect_span_word_boundary",
    "n_value_defined_draws", "n_p_perturbed_defined_draws",
    "n_soft_sd_defined_draws", "n_soft_draws_defined_draws",
    "p_perturbed_draw_sd", "draws_disagreed_non_numeric",
)
_FAITH_IDENTITY = ("instance_id", "explainer", "operator", "axis", "kind",
                   "k_frac")

_PLAUS_REQUIRED = (
    "instance_id", "explainer", "evaluated_set", "k_rule", "k_frac",
    "token_f1", "iou_f1", "auprc", "n_gold", "n_gold_in_set",
    "has_gold", "has_gold_annotation", "gold_annotated_not_locatable",
    "opinion_occurrences", "gold_span_match_mode", "n_draws",
)
_PLAUS_DECLARED = _PLAUS_REQUIRED + (
    "n_evaluated", "n_words", "gold_span_word_boundary", "is_implicit", "k",
    "stratum", "token_f1_draw_sd", "auprc_draw_sd",
    "n_token_f1_defined_draws", "n_iou_f1_defined_draws",
    "n_auprc_defined_draws", "n_n_gold_in_set_defined_draws",
    "draws_disagreed_non_numeric",
)
_PLAUS_IDENTITY = ("instance_id", "explainer", "evaluated_set", "k_rule",
                   "k_frac")

_AGREE_REQUIRED = (
    "instance_id", "pair", "explainer_a", "explainer_b", "involves_random",
    "k_frac", "feature_agreement", "rank_agreement", "sign_agreement",
    "signed_rank_agreement", "top_k_jaccard", "kendall_tau_b",
    "spearman_rho", "feature_agreement_chance", "is_control_pair", "n_draws",
)
_AGREE_DECLARED = _AGREE_REQUIRED + (
    "k", "n_candidates", "is_implicit", "stratum",
    "feature_agreement_draw_sd", "top_k_jaccard_draw_sd",
    "kendall_tau_b_draw_sd", "n_feature_agreement_defined_draws",
    "n_rank_agreement_defined_draws", "n_sign_agreement_defined_draws",
    "n_signed_rank_agreement_defined_draws", "n_top_k_jaccard_defined_draws",
    "n_kendall_tau_b_defined_draws", "n_spearman_rho_defined_draws",
    "n_feature_agreement_chance_defined_draws", "draws_disagreed_non_numeric",
)
_AGREE_IDENTITY = ("instance_id", "pair", "k_frac")

_BIND_REQUIRED = (
    "instance_id", "explainer", "operator", "k_frac", "k", "n_maskable",
    "changed", "k_ge_n_maskable", "n_draws",
)
_BIND_DECLARED = _BIND_REQUIRED + (
    "no_candidates", "is_implicit", "stratum", "changed_draw_sd",
    "n_changed_defined_draws", "n_k_defined_draws",
    "draws_disagreed_non_numeric",
)
_BIND_IDENTITY = ("instance_id", "explainer", "operator", "k_frac")

_MAIN_TAGS = ("stratum",)
_A11_TAGS = ("stratum", "arm_role", "model_seed", "explore")
_A12_TAGS = ("stratum", "arm_role", "model", "explore")
_Q2_TAGS = ("stratum", "model", "model_role", "split", "explore")

_FAMILIES = (
    ("",                  _MAIN_TAGS, (),              None),
    ("seed_sensitivity_", _A11_TAGS,  ("model_seed",), "seed_sensitivity"),
    ("preadapted_",       _A12_TAGS,  ("model",),      "preadapted"),
    ("q2_",               _Q2_TAGS,   ("model",),      "ranking_robustness"),
)
_FAITH_NAMES = {"": "faithfulness.csv",
                "seed_sensitivity_": "seed_sensitivity.csv",
                "preadapted_": "preadapted.csv",
                "q2_": "q2_faithfulness.csv"}

G11_REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {}
G11_DECLARED_COLUMNS: dict[str, tuple[str, ...]] = {}
G11_ROW_IDENTITY: dict[str, tuple[str, ...]] = {}
G11_FAMILY_CONFIG_GATE: dict[str, str | None] = {}


def _register_row_family() -> None:
    base = (("faithfulness", _FAITH_REQUIRED, _FAITH_DECLARED, _FAITH_IDENTITY),
            ("plausibility", _PLAUS_REQUIRED, _PLAUS_DECLARED, _PLAUS_IDENTITY),
            ("agreement", _AGREE_REQUIRED, _AGREE_DECLARED, _AGREE_IDENTITY),
            ("binding", _BIND_REQUIRED, _BIND_DECLARED, _BIND_IDENTITY))
    for prefix, tags, extra_id, gate in _FAMILIES:
        for stem, req, dec, ident in base:
            name = (_FAITH_NAMES[prefix] if stem == "faithfulness"
                    else f"{prefix}{stem}.csv")
            add = tuple(t for t in tags if t not in req)
            G11_REQUIRED_COLUMNS[name] = req + add
            G11_DECLARED_COLUMNS[name] = dec + tuple(
                t for t in tags if t not in dec)
            G11_ROW_IDENTITY[name] = ident + extra_id
            G11_FAMILY_CONFIG_GATE[name] = gate


_register_row_family()


def _require_config_mapping(cfg: Any, where: str) -> Mapping:
    if not isinstance(cfg, Mapping):
        raise TypeError(
            f"{where}: the round config must be a mapping, got "
            f"{type(cfg).__name__} ({cfg!r:.60}). A config that did not parse "
            f"CANNOT be read as 'this round declares no explore arm' -- that "
            f"answer silently shrinks the set of row files the round is asked "
            f"for, and a round that is never asked for a file it wrote can be "
            f"marked DONE with nothing having checked it.")
    return cfg


def arm_is_declared(cfg: Any, section: str | None) -> bool:
    """    Otherwise the section must be PRESENT and not explicitly switched off. The
    shape A11 and A12 already use is `seed_sensitivity: {enabled: true}`, so an
    explicit `enabled` decides; a section present WITHOUT an `enabled` key is
    read as declared, and an absent or empty section as not declared.

    A MALFORMED CONFIG IS NOT A DECLARATION OF NOTHING -- it is an error, and it
    raises. See `_require_config_mapping`. The config is validated BEFORE the
    `section is None` shortcut, so a garbage config raises on the first family
    asked about rather than on the first GATED one; the base families sort first,
    and an error that depends on iteration order is not an error anyone trusts.
    """
    _require_config_mapping(cfg, "arm_is_declared")
    if section is None:
        return True
    sec = cfg.get(section)
    if isinstance(sec, dict):
        return bool(sec.get("enabled", True)) and bool(sec)
    return bool(sec)


def row_family_is_expected(name: str, cfg: Any) -> bool:
    """    A family this table does not know about is EXPECTED. That keeps the
    consumer's "a family added to G11 becomes required automatically" property
    intact for anything added without a gate, and it errs toward the safe
    direction above.
    """
    return arm_is_declared(cfg, G11_FAMILY_CONFIG_GATE.get(name))


def _normalise_section_name(name: Any) -> str:
    """A section name reduced to what an accidental typo cannot change.

    Lower-cased, with every character that is not a letter or a digit removed:
    `ranking_robustness`, `q2ranking`, `Q2-Ranking` and `q2 ranking` all normalise to
    `q2ranking`. That is precisely the near-miss class a human produces typing a
    section name from memory, and it is decided by a RULE rather than by an
    edit-distance threshold nobody could defend at a review.
    """
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def misspelled_arm_sections(cfg: Mapping) -> list[tuple[str, str]]:
    """[(the key as written, the gate section it collides with)], sorted."""
    canon = {g for g in G11_FAMILY_CONFIG_GATE.values() if g}
    norm = {_normalise_section_name(g): g for g in canon}
    bad = []
    for key in cfg:
        k = _normalise_section_name(key)
        if k in norm and str(key) != norm[k]:
            bad.append((str(key), norm[k]))
    return sorted(bad)


def refuse_misspelled_arm_sections(cfg: Mapping) -> None:
    """Raise if the config carries a NEAR-MISS of a declaring section name.
    """
    bad = misspelled_arm_sections(cfg)
    if bad:
        raise ValueError(
            "this round config carries a section name that is a near-miss of a "
            "row-family gate: "
            + "; ".join(f"{k!r} -- did you mean {w!r}?" for k, w in bad)
            + ". A gate section is matched EXACTLY, so as written it switches "
              "nothing on: the round would not be asked for that arm's row "
              "files while the driver went on writing them. "
              "Fix the spelling, or if the key is genuinely unrelated, rename "
              "it so it does not collide with a declared gate.")


def expected_g11_families(cfg: Any) -> list[str]:
    _require_config_mapping(cfg, "expected_g11_families")
    refuse_misspelled_arm_sections(cfg)
    return [n for n in sorted(G11_REQUIRED_COLUMNS)
            if row_family_is_expected(n, cfg)]


def _duplicate_row_identities(path: Path, identity: tuple[str, ...]
                              ) -> tuple[int, list[str]]:
    """(number of rows written twice, up to five example keys).
    """
    seen: set[tuple] = set()
    dups: list[str] = []
    n = 0
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        if not rd.fieldnames:
            return 0, []
        cols = [c for c in identity if c in rd.fieldnames]
        if not cols:
            return 0, []
        for row in rd:
            key = tuple(row.get(c) for c in cols)
            if key in seen:
                n += 1
                if len(dups) < 5:
                    dups.append("|".join(str(x) for x in key))
            else:
                seen.add(key)
    return n, dups


def g11_row_column_completeness(rows_dir: Path | str) -> GateResult:
    """Row-file integrity: every required column present, and no row written twice.
    """
    base = Path(rows_dir)
    if base.name != "rows" and (base / "rows").is_dir():
        base = base / "rows"
    if not base.is_dir():
        return GateResult("G11", RED, f"no rows directory at {base}")
    seen, problems, dup_detail = [], [], {}
    for name, required in sorted(G11_REQUIRED_COLUMNS.items()):
        f = base / name
        if not f.exists():
            continue
        seen.append(name)
        with open(f, newline="", encoding="utf-8") as fh:
            header = next(csv.reader(fh), [])
        missing = [c for c in required if c not in header]
        if missing:
            problems.append(f"{name} is missing {missing}")
        n_dup, examples = _duplicate_row_identities(
            f, G11_ROW_IDENTITY[name])
        if n_dup:
            problems.append(
                f"{name} carries {n_dup} DUPLICATE row(s) under its identity "
                f"{G11_ROW_IDENTITY[name]} (e.g. {examples})")
            dup_detail[name] = {"n_duplicate_rows": n_dup, "examples": examples}
    if not seen:
        return GateResult("G11", RED,
                          f"no known row file under {base} -- G11 checks the "
                          f"columns of the files that exist, so an empty "
                          f"directory is not a pass")
    if problems:
        return GateResult("G11", RED,
                          "a written row file has lost a required column "
                          " or carries a row twice: "
                          + "; ".join(problems),
                          {"rows_dir": str(base), "problems": problems,
                           "duplicates": dup_detail})
    return GateResult("G11", GREEN,
                      f"{len(seen)} row file(s) carry every required column and "
                      f"no duplicate rows ({', '.join(seen)})")


_PENDING: dict[str, str] = {}

_RUNNERS: dict[str, Callable[[], GateResult]] = {
    "G0": g0_data_integrity,
    "G0B": g0b_external_integrity,
    "G1": g1_no_leakage,
    "G2": lambda: g2_test_seal("qc"),
    "G3B": g3b_training_replay,
    "G4": g4_provenance,
    "G12": g12_raw_source_readers,
    "G13": lambda: g13_no_unguarded_test_text(),
}

_DIR_GATES = ("G4B", "G4C", "G11")

_CKPT_GATES = ("G10",)


def run(gates: list[str], results_dir: str | Path | None = None,
        vary: tuple[str, ...] = ("seed",),
        allow_record: bool = False,
        checkpoint_dir: str | Path | None = None,
        preds_csv: str | Path | None = None,
        split_csv: str | Path | None = None) -> tuple[list[GateResult], bool]:
    results: list[GateResult] = []
    for g in gates:
        if g in _CKPT_GATES:
            if checkpoint_dir is None or preds_csv is None:
                results.append(GateResult(
                    g, RED, f"{g} needs --checkpoint-dir and --preds-csv: the "
                            f"checkpoint whose explanation path is checked, and "
                            f"the per-instance predictions train.py wrote for it"))
            else:
                try:
                    results.append(g10_explained_model_identity(
                        checkpoint_dir, preds_csv, split_csv))
                except Exception as exc:
                    results.append(GateResult(g, RED, f"gate raised: {exc!r}"))
            continue
        if g in _DIR_GATES:
            name = {"G4B": "G4b", "G4C": "G4c"}.get(g, g)
            if results_dir is None:
                results.append(GateResult(
                    name, RED, f"{name} needs --results-dir <dir> (the directory "
                               f"whose contents it checks)"))
            else:
                try:
                    if g == "G4B":
                        results.append(g4b_code_hash_homogeneity(results_dir))
                    elif g == "G4C":
                        results.append(g4c_config_homogeneity(results_dir, vary))
                    else:
                        results.append(g11_row_column_completeness(results_dir))
                except Exception as exc:
                    results.append(GateResult(name, RED, f"gate raised: {exc!r}"))
        elif g in ("G3", "G3A"):
            try:
                results.append(g3_determinism(allow_record) if g == "G3"
                               else g3a_foil_determinism(allow_record))
            except Exception as exc:
                results.append(GateResult(g, RED, f"gate raised: {exc!r}"))
        elif g in _RUNNERS:
            try:
                results.append(_RUNNERS[g]())
            except Exception as exc:
                results.append(GateResult(g, RED, f"gate raised: {exc!r}"))
        elif g in _PENDING:
            results.append(GateResult(g, PENDING, _PENDING[g]))
        elif g in ("G5", "G6", "G7", "G8"):
            results.append(GateResult(
                g, SKIP, f"{g} is an in-run gate: it is called by the round driver "
                         f"with live tensors, not from the command line"))
        else:
            results.append(GateResult(g, RED, "unknown gate"))
    ok = all(r.status in (GREEN, SKIP) for r in results)
    return results, ok


def main() -> int:
    ap = argparse.ArgumentParser(description="standing QC gates")
    ap.add_argument("--gates", default="G0,G2,G4",
                    help="comma-separated gate list required by the calling script")
    ap.add_argument("--results-dir", help="directory checked by G4b / G4c")
    ap.add_argument("--vary", default="seed",
                    help="comma-separated arm keys G4c is allowed to see vary "
                         "within the results directory (default: seed)")
    ap.add_argument("--allow-record", action="store_true",
                    help="G3a only: record the foil manifest instead of verifying "
                         "against it. Recording is not checking -- use once, "
                         "deliberately")
    ap.add_argument("--checkpoint-dir", help="G10: the checkpoint to check")
    ap.add_argument("--preds-csv",
                    help="G10: the per-instance predictions train.py wrote for it")
    ap.add_argument("--split-csv",
                    help="G10: the split those predictions were made on "
                         "(default data/processed/val.csv)")
    ap.add_argument("--json", help="write the gate report here")
    args = ap.parse_args()

    gates = [g.strip().upper() for g in args.gates.split(",") if g.strip()]
    vary = tuple(v.strip() for v in args.vary.split(",") if v.strip())
    results, ok = run(gates, results_dir=args.results_dir, vary=vary,
                      allow_record=args.allow_record,
                      checkpoint_dir=args.checkpoint_dir,
                      preds_csv=args.preds_csv, split_csv=args.split_csv)

    print("=" * 70)
    print("QC GATES")
    print("=" * 70)
    for r in results:
        print(f"  [{r.status:<7}] {r.gate:<10} {r.message}")
    pend = [r.gate for r in results if r.status == PENDING]
    if pend:
        print(f"\n  REFUSING: {pend} are PENDING -- not implemented, so not green. "
              f"A script that needs them may not run.")
    print("=" * 70)

    if args.json:
        from absa_xai.round import refuse_write_into_closed_round

        target = refuse_write_into_closed_round(args.json, "the QC gate report")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps([r.as_dict() for r in results], indent=2), encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
