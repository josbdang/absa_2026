from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from absa_xai import chance as CH
from absa_xai import explain as EX
from absa_xai import faithfulness as FA
from absa_xai import provenance
from absa_xai import output_lock as RV
from absa_xai.dataset import ID2LABEL, LABEL2ID, load_split
from absa_xai.seal import SealGuard
import explanation_audit as R3D

CONFIG = ROOT / "absa_xai" / "config" / "ig500_category_eval.yaml"
DRIVER_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
R3_DRIVER_SHA = hashlib.sha256(Path(R3D.__file__).read_bytes()).hexdigest()[:16]
PILOT_DIR = ROOT / "runs_smoke" / "ig500_category_eval_pilot"
VAL_CSV = ROOT / "data" / "processed" / "val.csv"
TEST_CSV = ROOT / "data" / "processed" / "test.csv"
IG_STEPS = 500
LIBS = ("torch", "transformers", "captum", "shap", "lime", "numpy", "scikit-learn")

ROW_FILES = (("agreement", "agreement.csv"),
             ("plausibility", "plausibility.csv"),
             ("binding", "binding.csv"),
             ("ig_telemetry", "ig_telemetry.csv"),
             ("timing", "timing.csv"),
             ("faithfulness", "faithfulness.csv"))
assert ROW_FILES[-1][0] == R3D.RESUME_KEY_FAMILY, "resume key must be written last"


def _yaml(path: Path) -> dict:
    import yaml
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def assert_r3_settings(cfg: dict, r3: dict) -> None:
    p: list[str] = []
    ec, r3ec = cfg["explainer_config"], r3["explainer_config"]
    for name in ("shap", "lime", "random"):
        if ec.get(name) != r3ec.get(name):
            p.append(f"explainer_config.{name} {ec.get(name)!r} != the explanation audit {r3ec.get(name)!r}")
    ig, r3ig = dict(ec.get("ig") or {}), dict(r3ec.get("ig") or {})
    if ig.get("n_steps") != IG_STEPS:
        p.append(f"ig.n_steps {ig.get('n_steps')!r} != {IG_STEPS}")
    if ig.get("method") != EX.IG_DEFAULT_METHOD:
        p.append(f"ig.method {ig.get('method')!r} != {EX.IG_DEFAULT_METHOD!r}")
    if r3ig.get("method", EX.IG_DEFAULT_METHOD) != ig.get("method"):
        p.append("ig.method differs from the rule the explanation audit used")
    for k in sorted((set(ig) | set(r3ig)) - {"n_steps", "method"}):
        if ig.get(k) != r3ig.get(k):
            p.append(f"ig.{k} {ig.get(k)!r} != the explanation audit {r3ig.get(k)!r}")
    if cfg["explainer_seed"] != r3["explainer_seed"]:
        p.append("explainer_seed differs from the explanation audit (the per-instance seed scheme would change)")
    if cfg["faithfulness"] != r3["faithfulness"]:
        p.append(f"faithfulness block differs from the explanation audit: {cfg['faithfulness']!r} vs "
                 f"{r3['faithfulness']!r}")
    m, ch = cfg["model"], r3["champion"]
    if m["encoding"] != ch["encoding"] or int(m["max_length"]) != int(ch["max_length"]):
        p.append("model encoding / max_length differ from the explanation audit's champion block")
    if int(m["batch_size"]) != int((r3.get("inference") or {}).get("batch_size", 64)):
        p.append("model batch_size differs from the explanation audit's inference batch_size")
    o = cfg["checkpoints"]["original_s42"]
    if (o["path"] != ch["checkpoint"] or int(o["seed"]) != int(ch["resolved_seed"])
            or o["target_input"] != "aspect"):
        p.append("original_s42 is not the explanation audit's champion checkpoint / seed / aspect input")
    if sorted(cfg["arms"]) != ["aspect_category_s46", "original_s42"]:
        p.append(f"arms {sorted(cfg['arms'])} != the two arms")
    for tag, arm in cfg["arms"].items():
        if FA.REQUIRED_CONTROL not in arm["explainers"]:
            p.append(f"arm {tag} has no random control (rule 6)")
    if cfg["arms"]["original_s42"]["explainers"] != ["ig", "random"]:
        p.append("arm original_s42 must explain IG + random only")
    if sorted(cfg["arms"]["aspect_category_s46"]["explainers"]) != ["ig", "lime", "random", "shap"]:
        p.append("arm aspect_category_s46 must explain shap, lime, ig, random")
    if p:
        raise SystemExit("REFUSING: ig500_category_eval.yaml is not the explanation audit's instrument with IG 500:\n  - "
                         + "\n  - ".join(p))


def assert_selection(cfg: dict) -> None:
    sel = json.loads((ROOT / cfg["selection_record"]).read_text(encoding="utf-8"))
    p = []
    for arm, tag in (("aspect_category", "aspect_category_s46"),
                     ("category_only", "category_only_s45")):
        s = sel[arm]
        ck = cfg["checkpoints"].get(tag)
        if ck is None or int(s["selected_seed"]) != int(ck["seed"]):
            p.append(f"{arm}: selection record selects seed {s['selected_seed']}, "
                     f"config names {tag}")
            continue
        if Path(s["selected"]["checkpoint"].replace("\\", "/")).as_posix() != ck["path"]:
            p.append(f"{arm}: selected checkpoint {s['selected']['checkpoint']} != {ck['path']}")
    if p:
        raise SystemExit("REFUSING: " + "; ".join(p))


def load_config(path: Path = CONFIG) -> dict:
    cfg = _yaml(path)
    need = {"round_dir", "round_id", "seal_stage", "is_evidence_of",
            "is_not_evidence_of", "model", "selection_record", "checkpoints", "arms",
            "explainer_config", "explainer_seed", "faithfulness", "r3_reference", "pilot"}
    if set(cfg) != need:
        raise SystemExit(f"REFUSING: {path.name} keys {sorted(set(cfg) ^ need)} unexpected/missing")
    assert_r3_settings(cfg, _yaml(ROOT / cfg["r3_reference"]["config"]))
    assert_selection(cfg)
    return cfg


def lib_versions() -> dict[str, str | None]:
    from importlib.metadata import version
    out = {}
    for n in LIBS:
        try:
            out[n] = version(n)
        except Exception:
            out[n] = None
    return out


def build_stamp(cfg: dict) -> dict[str, Any]:
    """G4 provenance carried on every row (flat values only; append_csv drops dicts)."""
    s = dict(provenance.stamp(cfg, seed=int(cfg["explainer_seed"])))
    s["driver_sha256"] = DRIVER_SHA
    s["driver_path"] = "scripts/ig500_category_eval.py"
    s["r3_driver_sha256"] = R3_DRIVER_SHA
    s["code_hash_scope"] = "absa_xai/**/*.py only; driver_sha256 / r3_driver_sha256 cover the scripts"
    for k, v in lib_versions().items():
        s[f"lib_{k}"] = v
    return s


def identity(cfg: dict) -> dict[str, str]:
    return {"code_hash": provenance.code_hash(), "config_hash": provenance.config_hash(cfg),
            "driver_sha256": DRIVER_SHA, "r3_driver_sha256": R3_DRIVER_SHA}


def write_env(out: Path, cfg: dict, extra: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    snap = provenance.env_snapshot()
    snap.update({**identity(cfg), **extra})
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"env_{ts}.json").write_text(json.dumps(snap, indent=2, default=str), encoding="utf-8")


def load_clf(tag: str, cfg: dict):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ck = cfg["checkpoints"][tag]
    path = ROOT / ck["path"]
    meta = json.loads((path / "checkpoint.json").read_text(encoding="utf-8"))
    got = str(meta.get("target_input") or "aspect")
    if got != ck["target_input"]:
        raise SystemExit(f"REFUSING: {path.name} trained on target_input {got!r}, config "
                         f"says {ck['target_input']!r}")
    if int(meta.get("seed", -1)) != int(ck["seed"]):
        raise SystemExit(f"REFUSING: {path.name} records seed {meta.get('seed')}, config "
                         f"says {ck['seed']}")
    tok = AutoTokenizer.from_pretrained(str(path))
    model = AutoModelForSequenceClassification.from_pretrained(str(path), dtype=torch.float32)
    if sorted({str(q.dtype) for q in model.parameters()}) != ["torch.float32"]:
        raise SystemExit(f"REFUSING: {path.name} parameters are not all float32")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev).eval()
    return EX.AspectClassifier(model, tok, encoding=str(cfg["model"]["encoding"]),
                               max_length=int(cfg["model"]["max_length"]),
                               batch_size=int(cfg["model"]["batch_size"]), device=dev,
                               target_input=ck["target_input"])


def _free_gpu() -> None:
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def arm_cfg(cfg: dict, tag: str) -> dict:
    return {"explainers": list(cfg["arms"][tag]["explainers"]),
            "explainer_config": cfg["explainer_config"],
            "faithfulness": cfg["faithfulness"]}


def category_context(clf, inst):
    """Bind the instance's gold category for a category checkpoint (the scorer's
    forwards); a no-op for the original model."""
    if getattr(clf, "target_input", "aspect") == "aspect":
        return contextlib.nullcontext()
    return clf.bound_category(inst.category)


def _count(v) -> int:
    """A count column (after `collapse_draws` it may arrive as 3.0)."""
    f = float(v)
    if f != int(f):
        raise ValueError(f"non-integer count {v!r}")
    return int(f)


def chance_columns(row: dict) -> dict:
    g, n, k = _count(row["n_gold_in_set"]), _count(row["n_evaluated"]), _count(row["k"])
    if g == 0 or n == 0:
        return {"chance_token_f1_exact": None, "chance_iou_exact": None, "chance_ap_exact": None}
    return {"chance_token_f1_exact": CH.expected_token_f1_g_denominator(k, g, n),
            "chance_iou_exact": CH.expected_iou(k, g, g, n),
            "chance_ap_exact": CH.expected_ap(n, g) if row["k_rule"] == "gold_length" else None}


def ig_telemetry_row(a: "EX.Attribution", inst) -> dict:
    m = a.meta
    fx, fb, d = float(m["ig_F_x"]), float(m["ig_F_baseline"]), float(m["ig_convergence_delta"])
    gap = abs(fx - fb)
    return {"instance_id": inst.instance_id, "n_words": a.n_words, "pred": int(a.pred),
            "ig_n_steps": int(m["n_steps"]), "ig_method": m["ig_method"],
            "ig_attr_dtype": m["ig_attr_dtype"], "ig_convergence_delta": d,
            "ig_abs_delta": abs(d), "ig_F_x": fx, "ig_F_baseline": fb,
            "ig_abs_output_change": gap,
            "ig_rel_completeness_error": (abs(d) / gap) if gap > 0 else None,
            "ig_sum_all_positions": float(m["ig_sum_all_positions"]),
            "ig_sum_words": float(m["ig_sum_words"]),
            "ig_n_text_positions": int(m["n_text_positions"]),
            "truncated": int(bool(m["truncated"])), "ig_elapsed_s": float(a.elapsed_s)}


def process_instance(clf, inst, cfg: dict, tag: str) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    attrs = R3D.explain_all(clf, inst, arm_cfg(cfg, tag), int(cfg["explainer_seed"]))
    t1 = time.perf_counter()
    with category_context(clf, inst):
        scored = FA.score_instance(clf, inst, attrs, dict(cfg["faithfulness"]))
    t2 = time.perf_counter()
    for r in scored["plausibility"]:
        r.update(chance_columns(r))
    scored["ig_telemetry"] = [ig_telemetry_row(attrs["ig"], inst)]
    per = {}
    for name, val in attrs.items():
        vals = val if isinstance(val, (list, tuple)) else [val]
        per[f"explain_{name}_s"] = float(sum(a.elapsed_s for a in vals))
    scored["timing"] = [{"instance_id": inst.instance_id, "n_words": len(inst.text.split()),
                         "explain_total_s": t1 - t0, "score_s": t2 - t1,
                         "total_s": t2 - t0, **per}]
    return scored, attrs


def write_attributions(apath: Path, attr_done: set, inst, attrs: dict, stratum: str,
                       tag: str, category: str | None) -> None:
    if inst.instance_id in attr_done:
        return
    apath.parent.mkdir(parents=True, exist_ok=True)
    with open(apath, "a", encoding="utf-8") as fh:
        for _nm, a, d in R3D.flat_attrs(attrs):
            rec = R3D.attribution_record(a, stratum, draw=d, model_tag=tag)
            rec["category_input"] = category
            fh.write(json.dumps(rec) + "\n")
    attr_done.add(inst.instance_id)


def run_arm(cfg: dict, tag: str, insts: list, out: Path, stamp: dict) -> int:
    adir = out / "arms" / tag
    rows_dir, apath = adir / "rows", adir / "attributions.jsonl"
    file_done = {key: R3D.done_ids(rows_dir / fname) for key, fname in ROW_FILES}
    already = set.intersection(*file_done.values())
    attr_done = R3D.jsonl_ids(apath)
    todo = [i for i in insts if i.instance_id not in already]
    print(f"  arm {tag}: {len(todo)} to do, {len(already)} already complete")
    if not todo:
        return 0
    clf = load_clf(tag, cfg)
    is_cat = clf.target_input != "aspect"
    t0 = time.time()
    for n, it in enumerate(todo, 1):
        stratum = "implicit" if it.is_implicit_aspect else "explicit"
        scored, attrs = process_instance(clf, it, cfg, tag)
        scored["timing"][0]["warmup"] = int(n == 1)
        write_attributions(apath, attr_done, it, attrs, stratum, tag,
                           it.category if is_cat else None)
        R3D.append_instance_rows(rows_dir, ROW_FILES, file_done, scored,
                                 {"stratum": stratum, "model_tag": tag,
                                  "target_input": clf.target_input}, stamp, it.instance_id)
        if n % 250 == 0 or n == len(todo):
            el = time.time() - t0
            print(f"    {tag}: {n}/{len(todo)}, {el / 60:.1f} min, {el / n:.2f} s/instance "
                  f"(projected {el / n * len(todo) / 3600:.2f} h)")
    del clf
    _free_gpu()
    return len(todo)


PRED_COLS = ["instance_id", "review_id", "stratum", "category", "gold", "pred",
             *[f"p_{ID2LABEL[i]}" for i in sorted(ID2LABEL)],
             "model_tag", "target_input", "checkpoint_seed"]


def predict_all(cfg: dict, insts: list, out: Path, stamp: dict) -> dict[str, float]:
    pdir = out / "predict"
    pdir.mkdir(parents=True, exist_ok=True)
    want = [i.instance_id for i in insts]
    secs: dict[str, float] = {}
    prov = {f"prov_{k}": v for k, v in stamp.items()}
    for tag, ck in cfg["checkpoints"].items():
        path = pdir / f"{tag}.csv"
        if path.exists():
            with open(path, newline="", encoding="utf-8") as fh:
                ids = [r["instance_id"] for r in csv.DictReader(fh)]
            if ids == want:
                print(f"  predict [{tag}] complete")
                continue
            path.rename(pdir / f"{tag}.partial_{int(time.time())}.csv")
        clf = load_clf(tag, cfg)
        t0 = time.perf_counter()
        cat = ck["target_input"] != "aspect"
        P = clf.probs_targets([(i.text, i.aspect, i.category if cat else None) for i in insts])
        secs[tag] = time.perf_counter() - t0
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=PRED_COLS + list(prov))
            w.writeheader()
            for i, p in zip(insts, P):
                w.writerow({"instance_id": i.instance_id, "review_id": i.review_id,
                            "stratum": "implicit" if i.is_implicit_aspect else "explicit",
                            "category": i.category, "gold": i.sentiment,
                            "pred": ID2LABEL[int(np.argmax(p))],
                            **{f"p_{ID2LABEL[j]}": float(p[j]) for j in sorted(ID2LABEL)},
                            "model_tag": tag, "target_input": ck["target_input"],
                            "checkpoint_seed": int(ck["seed"]), **prov})
        print(f"  predict [{tag}] {len(insts)} rows")
        del clf
        _free_gpu()
    return secs


def r3_order(insts: list) -> list:
    return ([i for i in insts if not i.is_implicit_aspect]
            + [i for i in insts if i.is_implicit_aspect])


def pilot_sample(val: list, n: int, seed: int) -> list:
    """Deterministic: blake2b(seed|id) order within each stratum, half / half."""
    def key(i):
        return hashlib.blake2b(f"{seed}|{i.instance_id}".encode(), digest_size=8).hexdigest()
    exp = sorted([i for i in val if not i.is_implicit_aspect], key=key)
    imp = sorted([i for i in val if i.is_implicit_aspect], key=key)
    half = max(1, n // 2)
    return exp[:half] + imp[:max(1, n - half)]


def ids_sha(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]


def write_run_info(out: Path, split: str, insts: list, cfg: dict) -> None:
    """The instance set of this run. A resume against a different set refuses."""
    ids = [i.instance_id for i in insts]
    info = {"split": split, "n": len(ids),
            "n_explicit": sum(not i.is_implicit_aspect for i in insts),
            "n_implicit": sum(i.is_implicit_aspect for i in insts),
            "ids_sha256": ids_sha(ids), "instance_ids": ids, **identity(cfg)}
    p = out / "run_info.json"
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        for k in ("split", "ids_sha256", "code_hash", "config_hash", "driver_sha256"):
            if old.get(k) != info[k]:
                raise SystemExit(f"REFUSING to resume: run_info {k} {old.get(k)} != now {info[k]}")
        return
    out.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info, indent=1), encoding="utf-8")


def main_rel(cfg: dict) -> str:
    return f"runs/{cfg['round_dir']}"


def preflight_unseal(args, cfg: dict) -> list[str]:
    """Checks that must pass before the test split is read."""
    p = []
    if args.limit:
        p.append("--limit is for the validation smoke stage only")
    if (ROOT / main_rel(cfg) / "DONE").exists():
        p.append(f"{main_rel(cfg)}/DONE exists: this run is complete")
    return p




def stage_paths(args, cfg: dict) -> int:
    print(json.dumps([{"tag": t, "checkpoint": str(ROOT / c["path"]),
                       "preds_csv": str(ROOT / c["val_preds"])}
                      for t, c in cfg["checkpoints"].items()]))
    return 0


def stage_pilot(args, cfg: dict) -> int:
    out = Path(args.out) if args.out else PILOT_DIR
    out = out if out.is_absolute() else ROOT / out
    n = int(args.limit or cfg["pilot"]["n_instances"])
    stamp = build_stamp(cfg)
    write_env(out, cfg, {"stage": "pilot", "split": "val"})
    with SealGuard():
        insts = r3_order(pilot_sample(load_split(VAL_CSV), n, int(cfg["pilot"]["sample_seed"])))
        write_run_info(out, "val", insts, cfg)
        print(f"SMOKE RUN (validation): {len(insts)} instances")
        psecs = predict_all(cfg, insts, out, stamp)
        for tag in cfg["arms"]:
            run_arm(cfg, tag, insts, out, stamp)
    timing = timing_summary(cfg, out, psecs, len(insts))
    (out / "summary").mkdir(parents=True, exist_ok=True)
    (out / "summary" / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(json.dumps(timing, indent=2))
    rc = stage_verify(argparse.Namespace(out=str(out)), cfg)
    if rc != 0:
        print("SMOKE RUN VERIFY FAILED: no receipt written.", file=sys.stderr)
        return rc
    (out / "PILOT_PASSED.json").write_text(json.dumps(
        {**identity(cfg), "n_instances": len(insts),
         "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        indent=2), encoding="utf-8")
    print(f"receipt written: {out / 'PILOT_PASSED.json'}")
    return 0


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def timing_summary(cfg: dict, out: Path, pred_secs: dict, n_pilot: int) -> dict:
    """Mean seconds per instance per arm and stratum (warm-up instance excluded when
    possible), extrapolated to the test strata."""
    ne, ni = int(cfg["pilot"]["test_n_explicit"]), int(cfg["pilot"]["test_n_implicit"])
    res: dict[str, Any] = {"test_n_explicit": ne, "test_n_implicit": ni, "arms": {}}
    total_h = 0.0
    for tag in cfg["arms"]:
        rows = _read_csv(out / "arms" / tag / "rows" / "timing.csv")
        warm = [r for r in rows if r.get("warmup") != "1"] or rows
        per: dict[str, Any] = {}
        for st in ("explicit", "implicit"):
            v = [float(r["total_s"]) for r in warm if r["stratum"] == st]
            per[st] = {"n": len(v), "mean_total_s": statistics.fmean(v) if v else None}
            cols = [k for k in (rows[0] if rows else {})
                    if k.startswith("explain_") or k == "score_s"]
            sw = [r for r in warm if r["stratum"] == st]
            per[st]["mean_component_s"] = (
                {c: statistics.fmean(float(r[c]) for r in sw) for c in cols} if sw else {})
        me, mi = per["explicit"]["mean_total_s"], per["implicit"]["mean_total_s"]
        h = ((me or 0) * ne + (mi or 0) * ni) / 3600.0
        per["projected_test_gpu_hours"] = h
        total_h += h
        res["arms"][tag] = per
    pred_h = sum((s / max(n_pilot, 1)) * (ne + ni) for s in pred_secs.values()) / 3600.0
    res["predictions_projected_test_gpu_hours"] = pred_h
    res["projected_test_gpu_hours_total"] = total_h + pred_h
    res["note"] = ("telemetry from a validation smoke run, never a result; explicit test "
                   "reviews may be longer than the smoke run's")
    return res


def _load_ids(path: Path, key: str = "instance_id") -> list[str]:
    return [r[key] for r in _read_csv(path)]


def stage_verify(args, cfg: dict) -> int:
    """Structural checks on frozen outputs. Exit 1 on any structural failure."""
    out = Path(args.out) if args.out else ROOT / main_rel(cfg)
    out = out if out.is_absolute() else ROOT / out
    info = json.loads((out / "run_info.json").read_text(encoding="utf-8"))
    want = set(info["instance_ids"])
    fails: list[str] = []
    rep: dict[str, Any] = {"split": info["split"], "n": info["n"], "run_identity":
                           {k: info.get(k) for k in identity(cfg)},
                           "current_identity": identity(cfg)}
    if len(want) != info["n"]:
        fails.append("run_info has duplicate instance ids")
    hashes: set[tuple] = set()
    preds: dict[str, dict[str, str]] = {}
    for tag in cfg["checkpoints"]:
        rows = _read_csv(out / "predict" / f"{tag}.csv")
        ids = [r["instance_id"] for r in rows]
        if len(ids) != len(set(ids)) or set(ids) != want:
            fails.append(f"predict/{tag}.csv: id set differs from run_info or has duplicates")
        hashes |= {(r.get("prov_code_hash"), r.get("prov_config_hash")) for r in rows}
        preds[tag] = {r["instance_id"]: r["pred"] for r in rows}
    ig_summary: dict[str, Any] = {}
    for tag in cfg["arms"]:
        rdir = out / "arms" / tag / "rows"
        for key, fname in ROW_FILES:
            rows = _read_csv(rdir / fname)
            ids = {r["instance_id"] for r in rows}
            if ids != want:
                fails.append(f"{tag}/{fname}: id set differs from run_info "
                             f"({len(ids ^ want)} ids differ)")
            hashes |= {(r.get("prov_code_hash"), r.get("prov_config_hash")) for r in rows}
            if key in ("ig_telemetry", "timing") and len(rows) != len(ids):
                fails.append(f"{tag}/{fname}: duplicate instance rows")
            if key == "faithfulness":
                k = [(r["instance_id"], r["explainer"], r["operator"], r["axis"], r["kind"],
                      r["k_frac"]) for r in rows]
                if len(k) != len(set(k)):
                    fails.append(f"{tag}/faithfulness.csv: duplicate rows")
            if key == "ig_telemetry":
                if {r["ig_n_steps"] for r in rows} != {str(IG_STEPS)}:
                    fails.append(f"{tag}: IG n_steps {sorted({r['ig_n_steps'] for r in rows})}")
                if {r["ig_method"] for r in rows} != {EX.IG_DEFAULT_METHOD}:
                    fails.append(f"{tag}: IG method not {EX.IG_DEFAULT_METHOD}")
                if {r["ig_attr_dtype"] for r in rows} != {"torch.float32"}:
                    fails.append(f"{tag}: IG attribution dtype not float32")
                ig_summary[tag] = ig_telemetry_summary(rows)
                bad = [r["instance_id"] for r in rows
                       if LABEL2ID.get(preds.get(tag, {}).get(r["instance_id"], ""), -1)
                       != int(r["pred"])]
                if bad:
                    fails.append(f"{tag}: {len(bad)} explained predictions differ from "
                                 f"predict/{tag}.csv (first {bad[0]})")
    geo = {}
    for tag in cfg["arms"]:
        geo[tag] = {(r["instance_id"], r["evaluated_set"], r["k_rule"], r["k_frac"]):
                    (r["n_evaluated"], r["n_gold_in_set"], r["k"], r.get("chance_token_f1_exact"))
                    for r in _read_csv(out / "arms" / tag / "rows" / "plausibility.csv")
                    if r["explainer"] == FA.REQUIRED_CONTROL}
    g_a, g_b = (geo[t] for t in sorted(geo))
    if g_a != g_b:
        diff = sorted(set(g_a) ^ set(g_b)) or [k for k in g_a if g_a[k] != g_b.get(k)]
        fails.append(f"span universe / exact chance differ between arms ({len(diff)} cells, "
                     f"first {diff[0]})")
    if len(hashes) != 1:
        fails.append(f"mixed provenance (code_hash, config_hash) pairs: {sorted(hashes)}")
    elif next(iter(hashes)) != (info["code_hash"], info["config_hash"]):
        fails.append("row provenance differs from run_info")
    rep["ig_completeness"] = ig_summary
    if info["split"] == "test":
        r3 = r3_cross_check(cfg, out, want)
        rep["r3_cross_check"] = r3
        if not r3["id_set_equal"]:
            fails.append("the test instance-id set differs from the explanation audit's plausibility rows")
        if not r3["span_geometry_equal"]:
            fails.append("arm A's span universes (n, g, k per cell) differ from the explanation audit's: "
                         "IG 500 rows could not replace the explanation audit's IG rows beside the explanation audit's SHAP/LIME")
    rep["structural_failures"] = fails
    rep["ok"] = not fails
    (out / "summary").mkdir(parents=True, exist_ok=True)
    (out / "summary" / "VERIFY.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for f in fails:
        print(f"  VERIFY FAIL: {f}", file=sys.stderr)
    print(f"  verify: {'OK' if not fails else 'FAILED'} ({out / 'summary' / 'VERIFY.json'})")
    return 0 if not fails else 1


def _q(v: list[float], q: float) -> float | None:
    return float(np.quantile(v, q)) if v else None


def ig_telemetry_summary(rows: list[dict]) -> dict:
    out = {}
    for st in ("explicit", "implicit"):
        s = [r for r in rows if r["stratum"] == st]
        ad = [float(r["ig_abs_delta"]) for r in s]
        rel = [float(r["ig_rel_completeness_error"]) for r in s if r["ig_rel_completeness_error"]]
        out[st] = {"n": len(s), "abs_delta_p50": _q(ad, .5), "abs_delta_p90": _q(ad, .9),
                   "abs_delta_p99": _q(ad, .99), "abs_delta_max": max(ad) if ad else None,
                   "rel_error_p50": _q(rel, .5), "rel_error_p90": _q(rel, .9),
                   "rel_error_p99": _q(rel, .99), "n_rel_defined": len(rel)}
    return out


def _geo_key(r: dict) -> tuple:
    kf = r["k_frac"]
    return (r["instance_id"], r["evaluated_set"], r["k_rule"], float(kf) if kf != "" else None)


def _geo_val(r: dict) -> tuple:
    return (_count(r["n_evaluated"]), _count(r["n_gold_in_set"]), _count(r["k"]))


def r3_cross_check(cfg: dict, out: Path, want: set) -> dict:
    ref = cfg["r3_reference"]
    r3_ids: set[str] = set()
    r3_geo: dict[tuple, tuple] = {}
    with open(ROOT / ref["plausibility_rows"], newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            r3_ids.add(r["instance_id"])
            if r["explainer"] == FA.REQUIRED_CONTROL:
                r3_geo[_geo_key(r)] = _geo_val(r)
    mine_geo = {_geo_key(r): _geo_val(r)
                for r in _read_csv(out / "arms" / "original_s42" / "rows" / "plausibility.csv")
                if r["explainer"] == FA.REQUIRED_CONTROL}
    key = lambda r: (r["instance_id"], r["operator"], r["axis"])
    mine = {key(r): (float(r["value"]), float(r["p_full"]))
            for r in _read_csv(out / "arms" / "original_s42" / "rows" / "faithfulness.csv")
            if r["explainer"] == "random" and r["kind"] == "aopc" and r["value"] != ""}
    dv, dp, n = 0.0, 0.0, 0
    with open(ROOT / ref["faithfulness_rows"], newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["explainer"] != "random" or r["kind"] != "aopc" or r["value"] == "":
                continue
            m = mine.get(key(r))
            if m is None:
                continue
            n += 1
            dv = max(dv, abs(m[0] - float(r["value"])))
            dp = max(dp, abs(m[1] - float(r["p_full"])))
    return {"id_set_equal": r3_ids == want, "n_r3_ids": len(r3_ids),
            "span_geometry_equal": mine_geo == r3_geo, "n_geometry_cells": len(r3_geo),
            "random_aopc_rows_compared": n, "random_aopc_max_abs_diff": dv,
            "p_full_max_abs_diff": dp}


def stage_eval(args, cfg: dict) -> int:
    from absa_xai import qc as QC
    from absa_xai import seal as SEAL

    problems = preflight_unseal(args, cfg)
    if problems:
        for q in problems:
            print(f"  REFUSE: {q}", file=sys.stderr)
        print("Nothing was read.", file=sys.stderr)
        return 2
    out = RV.refuse_results_main_revision(ROOT / main_rel(cfg))
    results, ok = QC.run(["G0", "G1", "G2", "G4", "G12"])
    for r in results:
        print(f"  [{r.status}] {r.gate}: {r.message[:160]}")
    if not ok:
        print("REFUSING: a QC gate is red. Nothing was read.", file=sys.stderr)
        return 2
    stamp = build_stamp(cfg)
    write_env(out, cfg, {"stage": "eval", "split": "test", "round_id": cfg["round_id"]})
    g2 = QC.g2_test_seal(str(cfg["seal_stage"]))
    print(f"  [{g2.status}] G2: {g2.message[:200]}")
    if g2.status != QC.GREEN:
        print("REFUSING: the test split is not built. Nothing was read.", file=sys.stderr)
        return 2
    t0 = time.time()
    reason = f"{cfg['seal_stage']}: IG-500 and category-model evaluation on the test split"
    with SEAL.open_one_family("edurabsa", reason=reason) as guard:
        insts = r3_order(load_split(TEST_CSV))
        n_imp = sum(i.is_implicit_aspect for i in insts)
        print(f"  test: {len(insts)} instances ({len(insts) - n_imp} explicit / {n_imp} implicit)")
        write_run_info(out, "test", insts, cfg)
        print("--- predictions (11 checkpoints) ---")
        predict_all(cfg, insts, out, stamp)
        for tag in cfg["arms"]:
            print(f"--- arm {tag} ---")
            run_arm(cfg, tag, insts, out, stamp)
        summary = {"provenance": stamp, "round_id": cfg["round_id"], "round_dir": cfg["round_dir"],
                   "n_instances": len(insts), "n_implicit": n_imp,
                   "arms": {t: cfg["arms"][t]["explainers"] for t in cfg["arms"]},
                   "predicted_checkpoints": list(cfg["checkpoints"]),
                   "elapsed_hours": (time.time() - t0) / 3600.0,
                   "what_this_is_evidence_of": cfg["is_evidence_of"],
                   "what_this_is_not_evidence_of": cfg["is_not_evidence_of"],
                   "seal": guard.record()}
    (out / "EVAL_SUMMARY.json").write_text(json.dumps(summary, indent=2, default=str),
                                           encoding="utf-8")
    comp = QC.record_seal_completion(str(cfg["seal_stage"]), round_id=str(cfg["round_id"]))
    summary["seal_completion"] = comp
    (out / "EVAL_SUMMARY.json").write_text(json.dumps(summary, indent=2, default=str),
                                           encoding="utf-8")
    return 0


STAGES = {"paths": stage_paths, "pilot": stage_pilot,
          "eval": stage_eval, "verify": stage_verify}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="IG-500 and gold-category model evaluation")
    ap.add_argument("--stage", required=True, choices=sorted(STAGES))
    ap.add_argument("--out", default="", help="smoke run (validation smoke): default "
                                               "runs_smoke/ig500_category_eval_pilot; "
                                               "verify: default runs/ig500_category_eval")
    ap.add_argument("--limit", type=int, default=0, help="smoke run only: number of validation instances")
    args = ap.parse_args(argv)
    if args.limit and args.stage != "pilot":
        raise SystemExit("REFUSING: --limit applies to the smoke run stage only")
    cfg = load_config()
    return STAGES[args.stage](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
