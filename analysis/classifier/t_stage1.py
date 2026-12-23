import json, os
import numpy as np, pandas as pd
import common as C
from absa_xai import metrics as MM
from collections import defaultdict

runs = C.load_runs()
by_tag = {os.path.basename(r["_file"])[:-5]: r for r in runs}

prov_problems = []
for tag, r in by_tag.items():
    p = r.get("provenance", {})
    for k in ("config_hash", "code_hash", "seed", "timestamp_utc"):
        if p.get(k) in (None, ""):
            prov_problems.append(tag + ": missing " + k)
mp = C.METRICS["provenance"]
print("G4: training records missing provenance:", prov_problems)
print("G4: metrics.json provenance:", mp)

rows = []
for tag, a in sorted(C.ARMS.items()):
    model = loss = None
    seed = None
    if "_text_pair" in tag:
        head = tag.split("_text_pair")[0]
        model, loss = head.rsplit("_", 1)
    if "seed" in tag:
        try:
            seed = int(tag.split("seed")[-1].split("_")[0])
        except ValueError:
            seed = None
    vr = by_tag.get(tag.replace("__threshold", ""))
    rows.append(dict(
        arm_tag=tag, model=model, loss=loss, seed=seed,
        is_asc=a.get("is_asc"),
        data_variant=a.get("data_variant", "asc"),
        unit=a.get("unit", "quadruplet"),
        trained=a.get("trained"), explore=a.get("explore"),
        decision_rule=a.get("decision_rule"),
        n=a["n"], n_reviews=a["n_reviews"],
        test_macro_f1=a["macro_f1"], test_accuracy=a["accuracy"],
        test_f1_pos=a["per_class"]["f1"][0], test_f1_neg=a["per_class"]["f1"][1],
        test_f1_neu=a["per_class"]["f1"][2],
        test_ece=a.get("ece"), test_ece_selected_class=a.get("ece_selected_class"),
        test_mf1_clustered_lo=a["bootstrap_macro_f1_review_clustered"]["lo"],
        test_mf1_clustered_hi=a["bootstrap_macro_f1_review_clustered"]["hi"],
        val_macro_f1=(vr["val"]["macro_f1"] if vr else None),
        val_ece=(vr["val"]["ece"] if vr else None),
        best_epoch=(vr.get("best_epoch") if vr else None),
        train_seconds=(vr.get("train_seconds") if vr else None),
    ))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(C.OUT, "03_seed_level_metrics.csv"), index=False)
print("03 rows:", len(S))

arm_groups = {}
for m in C.ENCODERS:
    for l in C.LOSSES:
        arm_groups[m + "_" + l + "_text_pair"] = [C.arm_tag(m, l, s) for s in C.SEEDS]
    arm_groups[m + "_ce_text_pair__threshold"] = [C.arm_tag(m, "ce", s) + "__threshold" for s in C.SEEDS]
arm_groups["roberta-base_ce_text_pair_doclevel"] = ["roberta-base_ce_text_pair_doclevel_seed%d" % s for s in C.SEEDS]
arm_groups["roberta-base_ce_text_pair_doclevel_overall"] = ["roberta-base_ce_text_pair_doclevel_overall_seed%d" % s for s in C.SEEDS]
arm_groups["svm_tfidf"] = ["svm_tfidf_seed%d" % s for s in C.SEEDS]
arm_groups["majority"] = ["majority"]
arm_groups["vader"] = ["vader"]
json.dump({k: v for k, v in arm_groups.items()}, open(os.path.join(os.path.dirname(__file__), "arm_groups.json"), "w"), indent=1)

rows = []
for arm, tags in arm_groups.items():
    a0 = C.ARMS[tags[0]]
    mf1 = MM.seed_summary([C.ARMS[t]["macro_f1"] for t in tags])
    acc = MM.seed_summary([C.ARMS[t]["accuracy"] for t in tags])
    neu = MM.seed_summary([C.ARMS[t]["per_class"]["f1"][2] for t in tags])
    pos = MM.seed_summary([C.ARMS[t]["per_class"]["f1"][0] for t in tags])
    neg = MM.seed_summary([C.ARMS[t]["per_class"]["f1"][1] for t in tags])
    ecek = "ece_selected_class" if a0.get("ece") is None else "ece"
    ece = MM.seed_summary([C.ARMS[t][ecek] for t in tags])
    vals = [by_tag[t]["val"]["macro_f1"] for t in tags if t in by_tag]
    vsum = MM.seed_summary(vals) if vals else {"mean": None, "std": None}
    rows.append(dict(
        arm=arm, n_seeds=len(tags), is_asc=a0.get("is_asc"),
        data_variant=a0.get("data_variant", "asc"), unit=a0.get("unit", "quadruplet"),
        trained=a0.get("trained"), aspect_input=a0.get("aspect_input", "none"),
        n=a0["n"], n_reviews=a0["n_reviews"],
        test_macro_f1_mean=mf1["mean"], test_macro_f1_std=mf1["std"],
        test_macro_f1_min=mf1["min"], test_macro_f1_max=mf1["max"],
        test_accuracy_mean=acc["mean"], test_accuracy_std=acc["std"],
        test_f1_pos_mean=pos["mean"], test_f1_pos_std=pos["std"],
        test_f1_neg_mean=neg["mean"], test_f1_neg_std=neg["std"],
        test_f1_neutral_mean=neu["mean"], test_f1_neutral_std=neu["std"],
        test_ece_mean=ece["mean"], test_ece_std=ece["std"], test_ece_definition=ecek,
        val_macro_f1_mean=vsum["mean"], val_macro_f1_std=vsum["std"],
    ))
B = pd.DataFrame(rows).sort_values("test_macro_f1_mean", ascending=False)
B.to_csv(os.path.join(C.OUT, "02_headline_benchmark.csv"), index=False)
print(B[["arm", "n_seeds", "test_macro_f1_mean", "test_macro_f1_std",
         "test_ece_mean", "test_f1_neutral_mean"]].to_string(index=False))

vv = defaultdict(list)
for tag, r in by_tag.items():
    if r["_phase"] == "hp":
        continue
    vv[r["arm"]].append((r["is_asc"], r["data_variant"], r["val"]["macro_f1"]))
ind = {k: (v[0][0], v[0][1], float(np.std([x[2] for x in v], ddof=1))) for k, v in vv.items()}
w_asc = max((x[2], k) for k, x in ind.items() if x[0] and x[1] == "asc")
w_dv = max((x[2], k) for k, x in ind.items() if x[1] == "asc")
w_all = max((x[2], k) for k, x in ind.items())
print("independent widest std over is_asc & data_variant==asc:", repr(w_asc))
print("independent widest std over data_variant==asc        :", repr(w_dv))
print("independent widest std over ALL non-hp arms           :", repr(w_all))
print("T_bind =", repr(MM.tie_threshold(w_asc[0])), " T_sens =", repr(MM.tie_threshold(w_dv[0])))

tel = []
for arm, tags in arm_groups.items():
    recs = [by_tag[t] for t in tags if t in by_tag]
    if not recs:
        tel.append(dict(arm=arm, n_seeds=len(tags), is_asc=C.ARMS[tags[0]].get("is_asc"),
                        data_variant=C.ARMS[tags[0]].get("data_variant", "asc"),
                        loss="n/a (not trained)", g6_status="NOT APPLICABLE (untrained floor)"))
        continue
    g6v = np.array([r["g6"]["g6_binding_fraction_form_identical"]
                    if r["g6"]["g6_n_form_identical_pairs"] > 0 else np.nan for r in recs], float)
    npairs = recs[0]["g6"]["g6_n_form_identical_pairs"]
    defined = npairs > 0
    loss = recs[0]["loss"]
    d = dict(arm=arm, n_seeds=len(recs), is_asc=recs[0]["is_asc"],
             data_variant=recs[0]["data_variant"], loss=loss,
             g6_status=("DEFINED" if defined else "UNDEFINED (g6_n_pairs = 0)"),
             g6_n_form_identical_pairs=npairs,
             g6_n_reviews=recs[0]["g6"]["n_reviews"],
             g6_mean=(float(np.mean(g6v)) if defined else None),
             g6_std=(float(np.std(g6v, ddof=1)) if defined else None),
             g6_min=(float(np.min(g6v)) if defined else None),
             g6_max=(float(np.max(g6v)) if defined else None),
             g6_floor=0.17648,
             g6_pass=(bool(np.min(g6v) >= 0.17648) if (defined and recs[0]["is_asc"]) else None))
    fin = [r["loss_telemetry_per_epoch"][-1] for r in recs]
    if loss == "focal_g2":
        d["g7c_focal_modulation_mean_final"] = float(np.mean([f["modulation_mean"] for f in fin]))
        d["g7c_focal_frac_downweighted_90pct_final"] = float(np.mean([f["frac_downweighted_90pct"] for f in fin]))
        d["g7c_focal_mean_pt_final"] = float(np.mean([f["mean_pt"] for f in fin]))
    elif loss == "wce":
        d["g7c_wce_effective_class_ratio_final"] = float(np.mean([f["effective_class_ratio"] for f in fin]))
        d["g7c_wce_mean_sample_weight_final"] = float(np.mean([f["mean_sample_weight"] for f in fin]))
    else:
        d["g7c_ce_reweighting_fraction_final"] = float(np.mean([f.get("loss_reweighting_fraction", 0.0) for f in fin]))
    tel.append(d)
TEL = pd.DataFrame(tel)
TEL.to_csv(os.path.join(C.OUT, "12_mechanism_telemetry.csv"), index=False)
print(TEL[["arm", "g6_status", "g6_mean", "g6_min", "g6_pass"]].to_string(index=False))

bind = []
for m in C.ENCODERS:
    for s in C.SEEDS:
        par = C.arm_tag(m, "ce", s)
        th = par + "__threshold"
        ch = int((C.preds(par) != C.preds(th)).sum())
        rr = C.RULES["rules"][par]
        parent_val = by_tag[par]["val"]["macro_f1"]
        bind.append(dict(model=m, seed=s, parent_arm=par,
                         rule_family=rr["kind"],
                         rule_params=json.dumps(rr["params"]),
                         tau=rr["params"].get("tau"),
                         offsets=json.dumps(rr["params"].get("offsets")),
                         val_macro_f1_argmax=parent_val,
                         val_macro_f1_rule=rr["val_macro_f1"],
                         val_gain=rr["val_macro_f1"] - parent_val,
                         test_macro_f1_argmax=C.ARMS[par]["macro_f1"],
                         test_macro_f1_rule=C.ARMS[th]["macro_f1"],
                         test_gain=C.ARMS[th]["macro_f1"] - C.ARMS[par]["macro_f1"],
                         n_labels_changed_test=ch,
                         binding_fraction_test=ch / C.N_ASC))
BIND = pd.DataFrame(bind)
BIND.to_csv(os.path.join(C.OUT, "08b_posthoc_rule_per_seed.csv"), index=False)
print(BIND[["model", "seed", "rule_family", "tau", "val_gain", "test_gain",
            "n_labels_changed_test", "binding_fraction_test"]].to_string(index=False))
print("rule family counts:", BIND.rule_family.value_counts().to_dict())
