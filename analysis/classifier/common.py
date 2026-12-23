import json, os, glob, sys
import numpy as np, pandas as pd

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
if ROOT not in sys.path: sys.path.insert(0, ROOT)
RD = os.path.join(ROOT, "runs", "classifier_benchmark")
EV = os.path.join(RD, "evaluation")
OUT = os.path.join(ROOT, "analysis", "tables")
LAB = ["Pos", "Neg", "Neu"]
L2I = {l: i for i, l in enumerate(LAB)}
SEEDS = [42, 43, 44, 45, 46]
ENCODERS = ["deberta-v3-base", "roberta-base", "bert-base-uncased", "distilbert-base-uncased"]
LOSSES = ["ce", "wce", "focal_g2"]
BEST_ASC_ARM = "deberta-v3-base_wce_text_pair"
T_BIND = 0.010329578509194290
T_SENS = 0.013889141221916415
BOOT_N = 2000
BOOT_N_HIGH = 20000
BOOT_SEED = 42
MC_SD_RESAMPLES = 3000
MC_SD_SEED = 12345

METRICS = json.load(open(os.path.join(EV, "metrics.json")))
ARMS = METRICS["arms"]
SUMMARY = json.load(open(os.path.join(EV, "EVAL_SUMMARY.json")))
REPORT = json.load(open(os.path.join(RD, "round_report.json")))
SELECTION = json.load(open(os.path.join(EV, "selection.json")))
RULES = json.load(open(os.path.join(EV, "decision_rules.json")))

def arm_tag(model, loss, seed):
    return f"{model}_{loss}_text_pair_seed{seed}"

def load_runs():
    recs = []
    for ph in ("hp", "headline", "doclevel", "doclevel_overall", "preadapted"):
        for f in sorted(glob.glob(os.path.join(RD, ph, "runs", "*.json"))):
            d = json.load(open(f)); d["_phase"] = ph; d["_file"] = f
            recs.append(d)
    return recs

_MC = pd.read_csv(os.path.join(EV, "mcnemar_inputs.csv"))
REVIEW_ID = _MC["review_id"].values
GOLD = _MC["gold"].map(L2I).values.astype(np.int64)
N_ASC = len(GOLD)
_META = pd.read_csv(os.path.join(EV, "preds", "roberta-base_ce_text_pair_seed42.csv"),
                    usecols=["category", "review_type", "is_implicit_aspect"])
CATEGORY = _META["category"].values
REVIEW_TYPE = _META["review_type"].values
IS_IMPLICIT = _META["is_implicit_aspect"].values.astype(int)

_pred_cache = {}
def preds(tag):
    """int64 predictions for an ASC-unit arm, in the canonical instance order."""
    if tag not in _pred_cache:
        df = pd.read_csv(os.path.join(EV, "preds", tag + ".csv"), usecols=["pred"])
        _pred_cache[tag] = df["pred"].map(L2I).values.astype(np.int64)
    return _pred_cache[tag]

_prob_cache = {}
def probs(tag):
    if tag not in _prob_cache:
        df = pd.read_csv(os.path.join(EV, "preds", tag + ".csv"),
                         usecols=["p_pos", "p_neg", "p_neu"])
        _prob_cache[tag] = df.values.astype(np.float64)
    return _prob_cache[tag]

def correct(tag):
    return (preds(tag) == GOLD)

def mf1_fast(y, yh):
    cm = np.bincount(3 * y + yh, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    p = tp / np.maximum(cm.sum(0), 1e-300)
    r = tp / np.maximum(cm.sum(1), 1e-300)
    f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-300), 0.0)
    f = np.where((cm.sum(0) == 0) & (cm.sum(1) == 0), 0.0, f)
    return float(f.mean())

def f1_class_fast(y, yh, c):
    cm = np.bincount(3 * y + yh, minlength=9).reshape(3, 3)
    tp = cm[c, c]; fp = cm[:, c].sum() - tp; fn = cm[c, :].sum() - tp
    den = 2 * tp + fp + fn
    return float(2 * tp / den) if den else 0.0

_EDGES = np.linspace(0.0, 1.0, 16)
def ece_fast(conf, corr):
    """15-bin ECE, identical definition to absa_xai.metrics.expected_calibration_error."""
    n = len(conf)
    b = np.searchsorted(_EDGES, conf, side="left") - 1
    b = np.clip(b, 0, 14)
    cnt = np.bincount(b, minlength=15).astype(float)
    sc = np.bincount(b, weights=conf, minlength=15)
    sa = np.bincount(b, weights=corr.astype(float), minlength=15)
    m = cnt > 0
    return float(np.sum(cnt[m] / n * np.abs(sa[m] / cnt[m] - sc[m] / cnt[m])))

def _replicates(cluster_ids, statistic, n_resamples, seed):
    ids = np.asarray(cluster_ids)
    uniq, inv = np.unique(ids, return_inverse=True)
    idx_by_cluster = [np.flatnonzero(inv == k) for k in range(len(uniq))]
    rng = np.random.default_rng(seed)
    vals = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        pick = rng.integers(0, len(uniq), len(uniq))
        vals[i] = float(statistic(np.concatenate([idx_by_cluster[k] for k in pick])))
    return vals


def boot_with_mc_sd(cluster_ids, statistic, n_resamples, alpha, seed):
    """Registry CI + the Monte-Carlo SD of each endpoint at this n_resamples.
    """
    from absa_xai import metrics as _MM
    r = _MM.cluster_bootstrap_statistic(cluster_ids, statistic,
                                        n_resamples=n_resamples, alpha=alpha, seed=seed)
    v = _replicates(cluster_ids, statistic, n_resamples, seed)
    lo, hi = np.quantile(v, [alpha / 2, 1 - alpha / 2])
    assert lo == r["lo"] and hi == r["hi"], (
        "replicate mirror diverged from absa_xai.metrics.cluster_bootstrap_statistic "
        "(%r vs %r / %r vs %r)" % (lo, r["lo"], hi, r["hi"]))
    rng = np.random.default_rng(MC_SD_SEED)
    B = len(v)
    qlo, qhi = [], []
    for _ in range(MC_SD_RESAMPLES):
        w = v[rng.integers(0, B, B)]
        a, b = np.quantile(w, [alpha / 2, 1 - alpha / 2])
        qlo.append(a); qhi.append(b)
    out = dict(r)
    out["mc_sd_lo"] = float(np.std(qlo, ddof=1))
    out["mc_sd_hi"] = float(np.std(qhi, ddof=1))
    return out


def mc_sd_gate(ci, bound, side):
    end = ci["lo"] if side == "lo" else ci["hi"]
    sd = ci["mc_sd_lo"] if side == "lo" else ci["mc_sd_hi"]
    d = abs(end - bound)
    return float(d), float(d / sd) if sd > 0 else float("inf"), bool(d < 2 * sd)
