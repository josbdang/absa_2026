from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _common as C
from absa_xai.explain import top_k

HIGH_SHARE, HIGH_CC = 0.50, 0.40
PARAMS = {"item": "top-k overlap", "B": C.B_R3, "seed": C.SEED_R3, "reference": "own gold",
          "k": "|gold & candidates|", "high_rule": {"share_ci_lo_ge": HIGH_SHARE,
                                                    "share_cc_ci_lo_ge": HIGH_CC,
                                                    "where": "explicit, aspect_excluded"}}
PAIRS = (("aspect_excluded", "proximity"), ("aspect_excluded", "lexicon_vader"),
         ("all_words", "proximity_incl_aspect"), ("all_words", "lexicon_vader"))


def main() -> None:
    spans = C.load_spans()
    attrs = C.load_attributions()
    lex = C.load_vader_lexicon()
    recs = []
    for s in spans:
        gold = s["gold_word_ids"]
        if not gold:
            continue
        a = attrs[s["instance_id"]]
        n = s["n_words"]
        asp = set(s["aspect_word_ids"])
        base_full = {"lexicon_vader": C.lexicon_scores(s["words"], lex)}
        pr = C.proximity_scores(n, s["aspect_word_ids"], include_aspect=False)
        pi = C.proximity_scores(n, s["aspect_word_ids"], include_aspect=True)
        base_full["proximity"] = np.zeros(n) if pr is None else pr
        base_full["proximity_incl_aspect"] = np.zeros(n) if pi is None else pi
        for footing in ("aspect_excluded", "all_words"):
            cand = [j for j in range(n) if j not in asp] if footing == "aspect_excluded" \
                else list(range(n))
            k = len(set(gold) & set(cand))
            if k == 0:
                continue
            pos = {c: j for j, c in enumerate(cand)}
            S = {e: [pos[i] for i in top_k(a[e], k, cand)] for e in C.EXPLAINERS}
            R = [[pos[i] for i in top_k(d, k, cand)] for d in a["random"]]
            r = {"instance_id": s["instance_id"], "review_id": int(s["review_id"]),
                 "stratum": "implicit" if s["is_implicit"] else "explicit",
                 "footing": footing, "k": k, "n_cand": len(cand), "chance": k / len(cand)}
            for fb, b in PAIRS:
                if fb != footing:
                    continue
                bs = np.asarray(base_full[b])[cand]
                for e in C.EXPLAINERS:
                    r[f"share_{e}_{b}"] = C.expected_topk_overlap(bs, k, S[e]) / k
                r[f"share_random_{b}"] = float(np.mean(
                    [C.expected_topk_overlap(bs, k, rr) for rr in R])) / k
            for e1, e2 in (("lime", "shap"), ("lime", "ig"), ("shap", "ig")):
                r[f"share_{e1}_{e2}"] = len(set(S[e1]) & set(S[e2])) / k
            recs.append(r)
    df = pd.DataFrame(recs)
    rows = []
    for footing in ("aspect_excluded", "all_words"):
        for stratum in ("explicit", "implicit"):
            d = df[(df.footing == footing) & (df.stratum == stratum)]
            rev = d.review_id.to_numpy()
            u, inv, W = C.cluster_count_matrix(rev, C.B_R3, C.SEED_R3)
            ch = d.chance.to_numpy()
            rch = C.mean_replicates(W, inv, ch)
            comps = [(e, b) for fb, b in PAIRS if fb == footing
                     for e in (*C.EXPLAINERS, "random")]
            comps += [("lime", "shap"), ("lime", "ig"), ("shap", "ig")]
            for m, b in comps:
                x = d[f"share_{m}_{b}"].to_numpy(dtype=float)
                rx = C.mean_replicates(W, inv, x)
                lo, hi = C.pct_ci(rx)
                cc = (x.mean() - ch.mean()) / (1 - ch.mean())
                clo, chi = C.pct_ci((rx - rch) / (1 - rch))
                jac = float(np.mean(x * d.k / (2 * d.k - x * d.k)))
                kind = ("explainer_vs_baseline" if m in C.EXPLAINERS and b in C.METHODS_BASE
                        else "random_vs_baseline" if m == "random" else "explainer_vs_explainer")
                high = int(kind == "explainer_vs_baseline" and lo >= HIGH_SHARE
                           and clo >= HIGH_CC)
                rows.append({"footing": footing, "stratum": stratum, "kind": kind,
                             "method": m, "other": b, "n_instances": len(d),
                             "n_reviews": len(u), "mean_k": float(d.k.mean()),
                             "share": float(x.mean()), "share_ci_lo": lo, "share_ci_hi": hi,
                             "chance": float(ch.mean()), "share_cc": float(cc),
                             "share_cc_ci_lo": clo, "share_cc_ci_hi": chi,
                             "jaccard_plugin": jac, "high_by_rule": high,
                             "high_rule": f"share CI lo >= {HIGH_SHARE} and share_cc CI lo >= "
                                          f"{HIGH_CC} (decisive on explicit, aspect_excluded)"})
    decisive = [r for r in rows if r["footing"] == "aspect_excluded"
                and r["stratum"] == "explicit" and r["kind"] == "explainer_vs_baseline"]
    verdict = {"any_high": int(any(r["high_by_rule"] for r in decisive)),
               "max_share": max(r["share"] for r in decisive),
               "max_share_cc": max(r["share_cc"] for r in decisive)}
    prov = C.provenance(__file__, PARAMS, C.SEED_R3,
                        [C.SPANS_JSONL, C.R3_ATTR, C.vader_lexicon_path()])
    p = C.write_table("t10_topk_overlap", rows, prov, {"D78_3_trigger": verdict})
    for r in rows:
        print(f"{r['footing']:16s} {r['stratum']:9s} {r['kind']:22s} {r['method']:6s} "
              f"{r['other']:22s} share={r['share']:.3f} [{r['share_ci_lo']:.3f},"
              f"{r['share_ci_hi']:.3f}] chance={r['chance']:.3f} cc={r['share_cc']:.3f} "
              f"jac={r['jaccard_plugin']:.3f} high={r['high_by_rule']}")
    print("high-overlap rule:", verdict)
    print("wrote", p)


if __name__ == "__main__":
    C.run_main(main)
