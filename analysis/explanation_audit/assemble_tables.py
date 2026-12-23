import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import manifest
import raw_contrasts_io

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "analysis", "tables")
os.makedirs(OUT, exist_ok=True)

allc = raw_contrasts_io.read_raw_contrasts(OUT)
print(allc.contrast.value_counts())


def sel(contrast):
    return allc[allc.contrast == contrast].copy()


f1 = sel("F1")
f3e = sel("F3e")
f1.to_csv(os.path.join(OUT, "22_comprehensiveness_vs_random.csv"), index=False)
manifest.record("22_comprehensiveness_vs_random.csv")
control_tbl = pd.concat([f1.assign(role="F1_registered_explicit"),
                         f3e.assign(role="context_implicit_also_F3e")])
control_tbl.to_csv(os.path.join(OUT, "21_random_control_separation.csv"), index=False)
manifest.record("21_random_control_separation.csv")
readable = bool((f1.ci_lo > 0).all())
print("F1 (control separation) readability check: all 3 explicit CIs exclude 0 in favour:", readable)

sel("F1s").to_csv(os.path.join(OUT, "23_sufficiency_vs_random.csv"), index=False)
manifest.record("23_sufficiency_vs_random.csv")
sel("F1soft").to_csv(os.path.join(OUT, "24_soft_masking_vs_random.csv"), index=False)
manifest.record("24_soft_masking_vs_random.csv")
f2 = sel("F2")
f2.to_csv(os.path.join(OUT, "25_pairwise_comprehensiveness.csv"), index=False)
manifest.record("25_pairwise_comprehensiveness.csv")
sel("F3").to_csv(os.path.join(OUT, "26_implicit_vs_explicit_gap.csv"), index=False)
manifest.record("26_implicit_vs_explicit_gap.csv")

f3e_out = f3e.copy()
f3e_out["half_width_90"] = (f3e_out.ci_hi - f3e_out.ci_lo) / 2
f3e_out["cap_90hw_registered"] = 0.015
f3e_out["exceeds_cap"] = f3e_out["half_width_90"] > f3e_out["cap_90hw_registered"]
f3e_out["tost_equivalence_bound"] = 0.03
f3e_out["tost_would_hold_on_this_number"] = (f3e_out.ci_lo > -0.03) & (f3e_out.ci_hi < 0.03)
f3e_out["registered_clause_b_verdict"] = ("INCONCLUSIVE-UNDERPOWERED (FIXED by from the VALIDATION preflight "
                                          "measurement, before the test split opened -- NOT re-derived from this "
                                          "test-set number, per instruction)")
f3e_out.to_csv(os.path.join(OUT, "27_implicit_tost.csv"), index=False)
manifest.record("27_implicit_tost.csv")

sel("P1").to_csv(os.path.join(OUT, "28_plausibility_explicit.csv"), index=False)
manifest.record("28_plausibility_explicit.csv")
p1i = sel("P1i")
p1i.to_csv(os.path.join(OUT, "29_plausibility_implicit.csv"), index=False)
manifest.record("29_plausibility_implicit.csv")
sel("P2").to_csv(os.path.join(OUT, "30_auprc_vs_random.csv"), index=False)
manifest.record("30_auprc_vs_random.csv")
sel("P3").to_csv(os.path.join(OUT, "31_plausibility_gap.csv"), index=False)
manifest.record("31_plausibility_gap.csv")

a1 = sel("A1")
a1.to_csv(os.path.join(OUT, "32_agreement_minus_control.csv"), index=False)
manifest.record("32_agreement_minus_control.csv")
sel("A1_floor").to_csv(os.path.join(OUT, "32b_random_random_floor.csv"), index=False)
manifest.record("32b_random_random_floor.csv")
a1t = sel("A1t")
a1g = sel("A1g")
pd.concat([a1t, a1g]).to_csv(os.path.join(OUT, "33_raw_agreement.csv"), index=False)
manifest.record("33_raw_agreement.csv")

c1 = sel("C1")
c1.to_csv(os.path.join(OUT, "34_plausibility_faithfulness_correlation.csv"), index=False)
manifest.record("34_plausibility_faithfulness_correlation.csv")
o1 = sel("O1")
o1.to_csv(os.path.join(OUT, "35_operator_robustness_delete.csv"), index=False)
manifest.record("35_operator_robustness_delete.csv")

sign_rows = []
for a, b in [("shap", "lime"), ("shap", "ig"), ("lime", "ig")]:
    fr = f2[f2.sub_label == a + "-" + b].iloc[0]
    orr = o1[o1.sub_label == a + "-" + b].iloc[0]
    sign_rows.append(dict(pair=a + "-" + b, mask_point=fr.point,
                          mask_ci_excludes_0=bool(fr.ci_lo > 0 or fr.ci_hi < 0),
                          delete_point=orr.point,
                          delete_ci_excludes_0=bool(orr.ci_lo > 0 or orr.ci_hi < 0),
                          sign_changed=bool(np.sign(fr.point) != np.sign(orr.point))))
pd.DataFrame(sign_rows).to_csv(os.path.join(OUT, "35b_sign_comparison.csv"), index=False)
manifest.record("35b_sign_comparison.csv")

sel("S1").to_csv(os.path.join(OUT, "36_lime_stability.csv"), index=False)
manifest.record("36_lime_stability.csv")
sel("X1").to_csv(os.path.join(OUT, "37_per_category_omnibus.csv"), index=False)
manifest.record("37_per_category_omnibus.csv")

b37 = pd.read_csv(os.path.join(OUT, "37b_per_category_detail.csv"))
cat_order_37 = b37[b37.explainer == "shap"]["category"].tolist()
rand37 = b37[b37.explainer == "random"].set_index("category")[["mean", "sd"]].rename(
    columns={"mean": "mean_random", "sd": "sd_random"})
real37 = b37[b37.explainer != "random"].merge(rand37, left_on="category", right_index=True, how="left")
real37["diff_mean_minus_random"] = real37["mean"] - real37["mean_random"]
real37["ci_lo"] = None
real37["ci_hi"] = None
real37["category"] = pd.Categorical(real37["category"], categories=cat_order_37, ordered=True)
real37["explainer"] = pd.Categorical(real37["explainer"], categories=["shap", "lime", "ig"], ordered=True)
real37 = real37.sort_values(["category", "explainer"]).reset_index(drop=True)
real37["category"] = real37["category"].astype(str)
real37["explainer"] = real37["explainer"].astype(str)
real37 = real37[["category", "explainer", "n_instances", "mean", "sd", "mean_random", "sd_random",
                 "diff_mean_minus_random", "admitted", "ci_lo", "ci_hi"]]
real37.to_csv(os.path.join(OUT, "37c_per_category_over_control.csv"), index=False)
manifest.record("37c_per_category_over_control.csv")

sel("X2").to_csv(os.path.join(OUT, "38_preadapted_vs_champion.csv"), index=False)
manifest.record("38_preadapted_vs_champion.csv")
sel("A11").to_csv(os.path.join(OUT, "39_seed_sensitivity.csv"), index=False)
manifest.record("39_seed_sensitivity.csv")
sel("A11p").to_csv(os.path.join(OUT, "39b_seed_sensitivity_plausibility.csv"), index=False)
manifest.record("39b_seed_sensitivity_plausibility.csv")
a11_perseed = sel("A11_perseed")
a11_perseed["axis"] = a11_perseed["group"].map({"seed_sensitivity_aopc_comprehensiveness": "aopc_comprehensiveness",
                                                "seed_sensitivity_token_f1_plausibility": "token_f1_plausibility"})
a11_perseed = a11_perseed.sort_values(["axis", "sub_label", "seed"]).reset_index(drop=True)
a11_perseed.to_csv(os.path.join(OUT, "39c_seed_sensitivity_perseed.csv"), index=False)
manifest.record("39c_seed_sensitivity_perseed.csv")

tdf = pd.read_csv(os.path.join(ROOT, "runs/explanation_audit/rows/truncation_stratum.csv"))
non_random = tdf[tdf.explainer != "random"]
random_c = tdf[tdf.explainer == "random"].groupby("instance_id", as_index=False)[
    ["mass_on_invisible", "mass_on_invisible_invariant"]].mean()
random_c["explainer"] = "random"
collapsed = pd.concat([
    non_random[["instance_id", "explainer", "mass_on_invisible", "mass_on_invisible_invariant"]],
    random_c[["instance_id", "explainer", "mass_on_invisible", "mass_on_invisible_invariant"]]])
summary = collapsed.groupby("explainer").agg(
    mean_mass_on_invisible_invariant=("mass_on_invisible_invariant", "mean"),
    sd=("mass_on_invisible_invariant", "std"),
    n=("mass_on_invisible_invariant", "count")).reset_index()
summary["note"] = (" lead, TRAIN split, non-representative by construction, never pooled with the "
                    "test AOPC comparison (different data / different unit). Collapsed to instance "
                    "mean first (random averaged over its 5 attr_draw values per instance) per.")
summary.to_csv(os.path.join(OUT, "42_b181_truncation_lead.csv"), index=False)
manifest.record("42_b181_truncation_lead.csv")


print("assemble_tables.py done")
