from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa_xai import provenance as PROV
from absa_xai import seal as SEAL
from absa_xai.dataset import IMPLICIT_TOKEN, LABEL2ID

R1 = ROOT / "runs" / "classifier_benchmark"
R1_TEST_PREDS = R1 / "evaluation" / "preds"
R1_VAL_ASPECT_PREDS = R1 / "headline" / "preds"
R1_VAL_DOCLEVEL_PREDS = R1 / "doclevel" / "preds"
R3 = ROOT / "runs" / "explanation_audit"
R3_ROWS = R3 / "rows"
R3_ATTR = R3 / "attributions" / "attributions.jsonl"
TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
VAL_CSV = ROOT / "data" / "processed" / "val.csv"

PHASE_DIR = ROOT / "runs_smoke" / "reference_agreement"
SPAN_DIR = PHASE_DIR / "span_extraction"
SPANS_JSONL = SEAL.TEST_SPANS_JSONL
LEGACY_SPANS_JSONL = SPAN_DIR / "test_spans.jsonl"
SPANS_OPENINGS_LOG = SPAN_DIR / "DERIVED_OPENINGS.jsonl"
SPANS_RECORD = SPAN_DIR / "EXTRACTION_RECORD.json"
SPAN_LOG = PHASE_DIR / "SPAN_EXTRACTION_LOG.md"
TABLE_DIR = PHASE_DIR / "tables"

CHAMPION_ARM = "deberta-v3-base_wce_text_pair"
CHAMPION_SEED = 42
SEEDS = (42, 43, 44, 45, 46)
EXPLAINERS = ("lime", "shap", "ig")
CONTROL = "random"
N_RANDOM_DRAWS = 5

ID2LABEL = {v: k for k, v in LABEL2ID.items()}

B_R3 = 20000
SEED_R3 = 42
SEED_R3_SECOND_STREAM = 542


def closed_guard() -> SEAL.SealGuard:
    return SEAL.SealGuard(allow=False)


def sha256_file(path: Path | str) -> str:
    return PROV.sha256_file(path)


def lib_versions() -> dict[str, str | None]:
    snap = PROV.env_snapshot()
    pk = snap.get("packages", {})
    return {"python": snap.get("python"), "numpy": pk.get("numpy"), "scipy": pk.get("scipy"),
            "pandas": pk.get("pandas"), "scikit-learn": pk.get("scikit-learn"),
            "platform": platform.platform()}


def provenance(writer_file: str, params: dict[str, Any], seed: int | None,
               inputs: Iterable[Path | str]) -> dict[str, Any]:
    """One provenance block per writer run: config/code hashes, the writer's and this
    module's own SHA-256 (code_hash covers absa_xai/ only), the input SHA-256s, versions."""
    inputs = [Path(p) for p in inputs]
    return {
        "config_hash": PROV.config_hash(params),
        "code_hash": PROV.code_hash(),
        "writer": str(Path(writer_file).resolve().relative_to(ROOT).as_posix()),
        "writer_sha256": sha256_file(writer_file)[:16],
        "common_sha256": sha256_file(__file__)[:16],
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lib_versions": lib_versions(),
        "inputs_sha256": {str(p.relative_to(ROOT).as_posix()): sha256_file(p)[:16]
                          for p in inputs},
        "params": params,
    }


def write_table(name: str, rows: list[dict[str, Any]], prov: dict[str, Any],
                extra_sidecar: dict[str, Any] | None = None) -> Path:
    """CSV with the four G4 columns on every row, plus a JSON sidecar with the full block."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"{name}: refusing to write an empty table")
    stamp = {"prov_config_hash": prov["config_hash"], "prov_code_hash": prov["code_hash"],
             "prov_writer_sha256": prov["writer_sha256"], "prov_seed": prov["seed"],
             "prov_timestamp_utc": prov["timestamp_utc"]}
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    cols += list(stamp)
    path = TABLE_DIR / f"{name}.csv"
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({**{k: _fmt(r.get(k)) for k in cols if k not in stamp}, **stamp})
    side = {"table": path.name, "provenance": prov, **(extra_sidecar or {})}
    (TABLE_DIR / f"{name}.provenance.json").write_text(
        json.dumps(side, indent=1, default=str), encoding="utf-8")
    return path


def _fmt(v: Any) -> Any:
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v, default=str)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def read_csv_rows(path: Path | str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def load_preds(path: Path | str) -> dict[str, np.ndarray | list[str]]:
    """One stored prediction file -> ids, review ids, gold, pred (label ints), probs."""
    rows = read_csv_rows(path)
    return {
        "instance_id": [r["instance_id"] for r in rows],
        "review_id": [r.get("review_id") or "" for r in rows],
        "gold": np.array([LABEL2ID[r["gold"]] for r in rows], dtype=int),
        "pred": np.array([LABEL2ID[r["pred"]] for r in rows], dtype=int),
        "probs": np.array([[float(r["p_pos"]), float(r["p_neg"]), float(r["p_neu"])]
                           for r in rows], dtype=float),
        "is_implicit": np.array([int(r["is_implicit_aspect"]) for r in rows], dtype=int)
        if "is_implicit_aspect" in rows[0] else None,
    }


def test_pred_file(arm: str, seed: int) -> Path:
    return R1_TEST_PREDS / f"{arm}_seed{seed}.csv"


def load_spans() -> list[dict[str, Any]]:
    if not SPANS_JSONL.exists() and LEGACY_SPANS_JSONL.exists():
        raise FileNotFoundError(
            f"{LEGACY_SPANS_JSONL} is an old unguarded copy of the test spans; delete it "
            f"and run analysis/reference_agreement/extract_test_spans.py")
    if not SPANS_RECORD.exists() or not SPANS_JSONL.exists():
        raise FileNotFoundError(
            "span-extraction artefact missing: run analysis/reference_agreement/extract_test_spans.py "
            "ONCE before any writer that needs test spans")
    rec = json.loads(SPANS_RECORD.read_text(encoding="utf-8"))
    got = sha256_file(SPANS_JSONL)
    if got != rec["output_sha256"]:
        raise RuntimeError(f"{SPANS_JSONL} SHA-256 {got[:12]} != recorded "
                           f"{rec['output_sha256'][:12]}: the artefact changed after extraction")
    out = []
    with open(SPANS_JSONL, encoding="utf-8") as fh:
        for line in fh:
            out.append(json.loads(line))
    if len(out) != rec["n_rows"]:
        raise RuntimeError("span artefact row count disagrees with its record")
    return out


def load_attributions() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with open(R3_ATTR, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if d["model_tag"] != "champion":
                raise RuntimeError(f"unexpected model_tag {d['model_tag']!r}")
            e = out.setdefault(d["instance_id"], {"random": [None] * N_RANDOM_DRAWS})
            arr = np.asarray(d["scores"], dtype=np.float64)
            if len(arr) != d["n_words"]:
                raise RuntimeError(f"{d['instance_id']}/{d['explainer']}: len(scores) != n_words")
            if e.get("n_words", d["n_words"]) != d["n_words"]:
                raise RuntimeError(f"{d['instance_id']}: n_words differs across explainers")
            e["n_words"] = d["n_words"]
            e["pred"] = int(d["pred"])
            e["pred_prob"] = float(d["pred_prob"])
            if d["explainer"] == CONTROL:
                e["random"][int(d["attr_draw"])] = arr
            else:
                if int(d["attr_draw"]) != 0:
                    raise RuntimeError("non-control explainer with attr_draw != 0")
                e[d["explainer"]] = arr
    for iid, e in out.items():
        if any(a is None for a in e["random"]) or not all(x in e for x in EXPLAINERS):
            raise RuntimeError(f"{iid}: incomplete attribution set")
    return out


def load_plausibility_primary() -> dict[tuple[str, str], dict[str, str]]:
    return load_plausibility_cell("all_words")


def load_plausibility_cell(evaluated_set: str) -> dict[tuple[str, str], dict[str, str]]:
    import pandas as pd
    use = ["instance_id", "explainer", "evaluated_set", "k_rule", "token_f1", "n_gold",
           "n_gold_in_set", "has_gold", "is_implicit", "stratum", "k", "n_words",
           "n_evaluated"]
    parts = []
    for ch in pd.read_csv(R3_ROWS / "plausibility.csv", usecols=use, chunksize=300000):
        parts.append(ch[(ch.evaluated_set == evaluated_set) & (ch.k_rule == "gold_length")])
    df = pd.concat(parts, ignore_index=True)
    return {(r.instance_id, r.explainer): r._asdict() for r in df.itertuples(index=False)}


def load_faith_aopc_comprehensiveness() -> dict[tuple[str, str], float]:
    """{(instance_id, explainer): AOPC comprehensiveness, mask operator, hard} -- the C1 input."""
    import pandas as pd
    use = ["instance_id", "explainer", "operator", "axis", "kind", "value"]
    parts = []
    for ch in pd.read_csv(R3_ROWS / "faithfulness.csv", usecols=use, chunksize=300000):
        parts.append(ch[(ch.operator == "mask") & (ch.axis == "comprehensiveness")
                        & (ch.kind == "aopc")])
    df = pd.concat(parts, ignore_index=True)
    out = {}
    for r in df.itertuples(index=False):
        key = (r.instance_id, r.explainer)
        if key in out:
            raise RuntimeError(f"duplicate AOPC row {key}")
        out[key] = float(r.value)
    return out


def input_key(text: str, aspect: str | None) -> str:
    """The exact model input as absa_xai builds it: (text, aspect or "[implicit]"), cased,
    byte-exact. review_id is NOT part of it (one test input occurs in two reviews)."""
    surface = aspect if aspect else IMPLICIT_TOKEN
    return hashlib.sha256(json.dumps([text, surface], ensure_ascii=False).encode("utf-8")
                          ).hexdigest()


def groups_of(keys: Sequence[str]) -> dict[str, list[int]]:
    g: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(keys):
        g[k].append(i)
    return dict(g)


def token_f1_topk(scores: np.ndarray, gold: Sequence[int], n_words: int) -> float | None:
    from absa_xai.explain import top_k
    from absa_xai.faithfulness import token_f1
    g = sorted(set(int(x) for x in gold))
    if not g:
        return None
    sel = top_k(scores, len(g), list(range(n_words)), by_absolute=False)
    return token_f1(sel, g)


def _top_k_all(scores: np.ndarray, k: int, n_words: int) -> list[int]:
    from absa_xai.explain import top_k
    return top_k(scores, k, list(range(n_words)), by_absolute=False)


def expected_topk_overlap(scores: np.ndarray, k: int, other: Sequence[int]) -> float:
    """E|top-k(scores) & other| when ties at the k-th score are broken uniformly at random.
    `scores` and `other` index the same candidate vector. Exact (linear in the tie draw)."""
    s = np.asarray(scores, dtype=np.float64)
    O = set(int(x) for x in other)
    if k <= 0:
        return 0.0
    t = np.sort(s)[::-1][k - 1]
    sure = np.flatnonzero(s > t)
    tie = np.flatnonzero(s == t)
    r = k - len(sure)
    return float(sum(1 for i in sure if int(i) in O)
                 + r * sum(1 for i in tie if int(i) in O) / len(tie))


def restrict(scores: np.ndarray, cand: Sequence[int], ref: Sequence[int]):
    """(scores over the candidate set, ref re-indexed into it). ref must lie inside cand."""
    pos = {int(c): j for j, c in enumerate(cand)}
    return (np.asarray(scores, dtype=np.float64)[list(cand)],
            [pos[int(g)] for g in ref])


def expected_token_f1_random_ties(scores: np.ndarray, gold: Sequence[int]) -> float | None:
    """Expected token-F1 at k = |gold| (all words) when ties at the k-th score are broken
    UNIFORMLY AT RANDOM rather than by position. Exact, not simulated: at k = |gold|,
    precision = recall = tp/k, so F1 = tp/k is linear in tp and
        E[tp] = |sure & G| + r * |tie & G| / |tie|,
    where `sure` are the words scoring strictly above the k-th score, `tie` those equal to
    it and r = k - |sure| the slots left for the tie. Used for the model-free baselines,
    whose scores tie massively (lexicon zeros, equal distances)."""
    s = np.asarray(scores, dtype=np.float64)
    G = set(int(x) for x in gold)
    k = len(G)
    if k == 0:
        return None
    if not np.isfinite(s).all():
        raise ValueError("non-finite baseline score")
    order = np.sort(s)[::-1]
    t = order[k - 1]
    sure = np.flatnonzero(s > t)
    tie = np.flatnonzero(s == t)
    r = k - len(sure)
    tp = sum(1 for i in sure if int(i) in G) + r * sum(1 for i in tie if int(i) in G) / len(tie)
    return float(tp / k)


def cluster_count_matrix(cluster_ids: Sequence[Any], n_resamples: int, seed: int):
    """(uniq, inv, W): W[b, r] = multiplicity of cluster r in resample b."""
    ids = np.asarray(cluster_ids)
    uniq, inv = np.unique(ids, return_inverse=True)
    R = len(uniq)
    rng = np.random.default_rng(seed)
    W = np.empty((n_resamples, R), dtype=np.int32)
    for b in range(n_resamples):
        W[b] = np.bincount(rng.integers(0, R, R), minlength=R)
    return uniq, inv, W


def cluster_sums(inv: np.ndarray, values: np.ndarray, R: int) -> np.ndarray:
    return np.bincount(inv, weights=np.asarray(values, dtype=np.float64), minlength=R)


def mean_replicates(W: np.ndarray, inv: np.ndarray, values: np.ndarray) -> np.ndarray:
    R = W.shape[1]
    S = cluster_sums(inv, values, R)
    N = np.bincount(inv, minlength=R).astype(np.float64)
    return (W @ S) / (W @ N)


def pct_ci(reps: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    if not np.isfinite(reps).all():
        raise ValueError("non-finite bootstrap replicate")
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def assert_matches_registered(cluster_ids: Sequence[Any], values: np.ndarray,
                              seed: int, n_resamples: int = 200) -> None:
    from absa_xai.metrics import cluster_bootstrap_statistic
    v = np.asarray(values, dtype=np.float64)
    ref = cluster_bootstrap_statistic(cluster_ids, lambda idx: float(np.mean(v[idx])),
                                      n_resamples=n_resamples, alpha=0.05, seed=seed)
    uniq, inv, W = cluster_count_matrix(cluster_ids, n_resamples, seed)
    lo, hi = pct_ci(mean_replicates(W, inv, v))
    if abs(lo - ref["lo"]) > 1e-12 or abs(hi - ref["hi"]) > 1e-12:
        raise AssertionError(f"vectorised bootstrap diverged from the declared one: "
                             f"({lo}, {hi}) vs ({ref['lo']}, {ref['hi']})")


def t_interval(x: Sequence[float], alpha: float = 0.05) -> tuple[float, float, float, float]:
    """Student-t interval on a mean: (mean, sd, lo, hi), df = n - 1."""
    from scipy import stats
    a = np.asarray(x, dtype=np.float64)
    n = len(a)
    m, sd = float(a.mean()), float(a.std(ddof=1))
    h = float(stats.t.ppf(1 - alpha / 2, n - 1) * sd / np.sqrt(n))
    return m, sd, m - h, m + h


def run_main(fn: Callable[[], None]) -> None:
    writer = Path(sys.argv[0]).name or "<interactive>"
    reason = (f"{writer}: re-score read of the derived test-span copy "
              f"(not a test-split read)")
    with SEAL.open_derived(reason) as g:
        fn()
    if g.openings:
        SPANS_OPENINGS_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(SPANS_OPENINGS_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"writer": writer, "code_hash": PROV.code_hash(),
                                 "n_openings": len(g.openings),
                                 "openings": g.openings}) + "\n")


def vader_lexicon_path() -> Path:
    import vaderSentiment
    return Path(vaderSentiment.__file__).resolve().parent / "vader_lexicon.txt"


def load_vader_lexicon() -> dict[str, float]:
    """VADER's published lexicon (Hutto & Gilbert 2014, `hutto2014vader`; vaderSentiment
    package file vader_lexicon.txt): token -> mean valence in [-4, 4]."""
    lex: dict[str, float] = {}
    with open(vader_lexicon_path(), encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0]:
                lex[parts[0]] = float(parts[1])
    return lex


def vader_token(word: str) -> str:
    """VADER's own word normalisation (SentiText._strip_punc_if_word, then lower()):
    strip leading/trailing punctuation unless that leaves <= 2 characters (emoticons)."""
    import string
    stripped = word.strip(string.punctuation)
    return (word if len(stripped) <= 2 else stripped).lower()


def lexicon_scores(words: Sequence[str], lex: dict[str, float]) -> np.ndarray:
    return np.array([abs(lex.get(vader_token(w), 0.0)) for w in words], dtype=np.float64)


def proximity_scores(n_words: int, aspect_ids: Sequence[int], include_aspect: bool
                     ) -> np.ndarray | None:
    """Score = -(word distance to the nearest aspect word). None when there is no located
    aspect occurrence (implicit, or not locatable): the baseline then carries no information
    and is scored as all-tied, i.e. exactly the uniform-chance expectation.
    include_aspect=False (PRIMARY): the aspect's own words are ranked LAST (they are the
    target, not evidence about it). include_aspect=True: they get distance 0 and rank FIRST."""
    A = sorted(set(int(a) for a in aspect_ids))
    if not A:
        return None
    Aa = np.array(A)
    idx = np.arange(n_words)
    d = np.min(np.abs(idx[:, None] - Aa[None, :]), axis=1).astype(np.float64)
    s = -d
    if not include_aspect:
        s[Aa] = -(n_words + 1.0)
    return s


METHODS_ATTR = ("lime", "shap", "ig", "random")
METHODS_BASE = ("proximity", "proximity_incl_aspect", "lexicon_vader")
REF_SETS = ("full", "unique_input", "union_of_spans")


def plausibility_frame(spans=None, attrs=None):
    import pandas as pd
    spans = spans if spans is not None else load_spans()
    attrs = attrs if attrs is not None else load_attributions()
    lex = load_vader_lexicon()
    keys = [s["input_key_sha256"] for s in spans]
    groups = groups_of(keys)
    union_of = {}
    for k, g in groups.items():
        u = set()
        for i in g:
            u.update(spans[i]["gold_word_ids"])
        union_of[k] = sorted(u)
    rows = []
    for i, s in enumerate(spans):
        gold = s["gold_word_ids"]
        if not gold:
            continue
        a = attrs[s["instance_id"]]
        n = s["n_words"]
        if a["n_words"] != n:
            raise AssertionError(f"{s['instance_id']}: attribution n_words {a['n_words']} "
                                 f"!= extracted {n}")
        uni = union_of[keys[i]]
        r = {"instance_id": s["instance_id"], "review_id": int(s["review_id"]),
             "is_implicit": int(s["is_implicit"]), "stratum":
             "implicit" if s["is_implicit"] else "explicit",
             "group_key": keys[i], "group_size": len(groups[keys[i]]),
             "n_words": n, "n_gold": len(gold), "n_union": len(uni),
             "aspect_located": int(bool(s["aspect_word_ids"])),
             "gold_overlaps_aspect": int(bool(set(gold) & set(s["aspect_word_ids"]))),
             "pred": a["pred"]}
        asp = set(s["aspect_word_ids"])
        for ref_name, ref in (("full", gold), ("union", uni)):
            for e in EXPLAINERS:
                r[f"tf1_{e}_{ref_name}"] = token_f1_topk(a[e], ref, n)
                sel = _top_k_all(a[e], len(set(ref)), n)
                r[f"aspshare_{e}_{ref_name}"] = len(set(sel) & asp) / len(sel)
            r[f"tf1_random_{ref_name}"] = float(np.mean(
                [token_f1_topk(d, ref, n) for d in a["random"]]))
            r[f"chance_{ref_name}"] = len(ref) / n
            flat = np.zeros(n)
            for name, inc in (("proximity", False), ("proximity_incl_aspect", True)):
                sc = proximity_scores(n, s["aspect_word_ids"], inc)
                r[f"tf1_{name}_{ref_name}"] = expected_token_f1_random_ties(
                    flat if sc is None else sc, ref)
            r[f"tf1_lexicon_vader_{ref_name}"] = expected_token_f1_random_ties(
                lexicon_scores(s["words"], lex), ref)
        cand = [j for j in range(n) if j not in asp]
        r["n_cand_noasp"] = len(cand)
        lexs = lexicon_scores(s["words"], lex)
        prox = proximity_scores(n, s["aspect_word_ids"], include_aspect=False)
        for ref_name, ref in (("full", gold), ("union", uni)):
            ref_c = sorted(set(ref) - asp)
            r[f"n_ref_{ref_name}_noasp"] = len(ref_c)
            if not ref_c:
                for m in (*EXPLAINERS, "random", "proximity", "lexicon_vader"):
                    r[f"tf1_{m}_{ref_name}_noasp"] = None
                r[f"chance_{ref_name}_noasp"] = None
                continue
            from absa_xai.explain import top_k
            from absa_xai.faithfulness import token_f1
            for e in EXPLAINERS:
                r[f"tf1_{e}_{ref_name}_noasp"] = token_f1(
                    top_k(a[e], len(ref_c), cand, by_absolute=False), ref_c)
            r[f"tf1_random_{ref_name}_noasp"] = float(np.mean(
                [token_f1(top_k(d, len(ref_c), cand, by_absolute=False), ref_c)
                 for d in a["random"]]))
            r[f"chance_{ref_name}_noasp"] = len(ref_c) / len(cand)
            ps, rr = restrict(np.zeros(n) if prox is None else prox, cand, ref_c)
            r[f"tf1_proximity_{ref_name}_noasp"] = expected_token_f1_random_ties(ps, rr)
            ls, rr = restrict(lexs, cand, ref_c)
            r[f"tf1_lexicon_vader_{ref_name}_noasp"] = expected_token_f1_random_ties(ls, rr)
        r["n_lexicon_hits"] = int((lexs > 0).sum())
        rows.append(r)
    return pd.DataFrame(rows)


FOOTING_SUFFIX = {"all_words": "", "aspect_excluded": "_noasp"}
METHOD_FOOTINGS = {
    **{e: ("all_words", "aspect_excluded") for e in (*EXPLAINERS, "random")},
    "proximity": ("aspect_excluded",),
    "proximity_incl_aspect": ("all_words",),
    "lexicon_vader": ("all_words", "aspect_excluded"),
}


def score_col(method: str, suf: str, footing: str) -> tuple[str, str]:
    """(column name, footing) -- refuses a method on a footing it is not scored on."""
    if footing not in METHOD_FOOTINGS[method]:
        raise KeyError(f"{method} is not scored on the {footing} footing")
    return f"tf1_{method}_{suf}{FOOTING_SUFFIX[footing]}", footing


def chance_col(suf: str, footing: str) -> str:
    return f"chance_{suf}{FOOTING_SUFFIX[footing]}"


def subset(df, ref_set: str, stratum: str):
    """(rows, score-column suffix) for a reference set and stratum."""
    d = df[df.stratum == stratum]
    if ref_set == "full":
        return d, "full"
    if ref_set == "unique_input":
        return d[d.group_size == 1], "full"
    if ref_set == "union_of_spans":
        return d, "union"
    raise KeyError(ref_set)


def review_confusions(gold: np.ndarray, pred: np.ndarray, inv: np.ndarray, R: int) -> np.ndarray:
    """(R, 9) per-review confusion counts, cell = 3 * gold + pred."""
    cell = 3 * np.asarray(gold, dtype=int) + np.asarray(pred, dtype=int)
    out = np.zeros((R, 9), dtype=np.float64)
    np.add.at(out, (inv, cell), 1.0)
    return out


def macro_f1_from_conf(conf: np.ndarray) -> np.ndarray:
    """Macro-F1 over the three labels from (..., 9) confusion counts; 0 where a class has
    neither gold nor predicted mass (sklearn zero_division=0 with labels=[0, 1, 2])."""
    c = conf.reshape(conf.shape[:-1] + (3, 3))
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    gold_n = c.sum(axis=-1)
    pred_n = c.sum(axis=-2)
    den = gold_n + pred_n
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    return f1.mean(axis=-1)


def assert_fast_macro_f1(gold, pred, review_ids, seed: int, n_resamples: int = 100) -> None:
    """Self-check of the vectorised path against absa_xai.metrics on a short run."""
    from absa_xai.metrics import cluster_bootstrap_statistic, macro_f1
    g, p = np.asarray(gold), np.asarray(pred)
    ref = cluster_bootstrap_statistic(review_ids, lambda idx: macro_f1(g[idx], p[idx]),
                                      n_resamples=n_resamples, alpha=0.05, seed=seed)
    uniq, inv, W = cluster_count_matrix(review_ids, n_resamples, seed)
    reps = macro_f1_from_conf(W.astype(np.float64) @ review_confusions(g, p, inv, len(uniq)))
    lo, hi = pct_ci(reps)
    if abs(lo - ref["lo"]) > 1e-12 or abs(hi - ref["hi"]) > 1e-12:
        raise AssertionError(f"fast macro-F1 bootstrap diverged: ({lo},{hi}) vs "
                             f"({ref['lo']},{ref['hi']})")
