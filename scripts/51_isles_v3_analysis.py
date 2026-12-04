"""ISLES'24 re-analysis with the v3 tissue masks (v2 RAPID-style clean-up + robust midline/side fix).

QC rules fixed BEFORE seeing full-run results:
  exclude if registration Dice (DWI vs NCCT brain, covered slices) < 0.85 or DWI covers < 80% of the NCCT brain;
  tissue fate uses DWI-covered slices only (pen_cov, final_cov, pen_lost_cov); 'bilateral' side flagged, kept, and
  dropped in a sensitivity analysis.
Analyses:
  A. v1 vs v2 volumes and QC distribution.
  B. Admission tissue (core, hypoperfusion; v2) -> 3-month mRS (ordinal, adjusted for age and NIHSS); thresholds 20/30/38%,
     Tmax 6/10 s.
  C. Tissue fate (penumbra lost, final infarct, infarct outside hypoperfusion) -> 3-month mRS.
  D. TICI 2c vs 3: penumbra lost, salvage, final infarct (adjusted for core, hypoperfusion, age, NIHSS, onset-to-recanalisation).
  E. Sensitivity: excluding 'bilateral' side, excluding QC failures vs not.
Outputs: local_only/isles_v3_dataset.csv, results/isles_v3_models.csv, results/isles_v3_qc.csv
"""
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
from scipy import stats

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LO, RES = os.path.join(PROJ, "local_only"), os.path.join(PROJ, "results")
v2 = pd.read_csv(os.path.join(PROJ, "kaggle", "isles_v3", "full", "isles_v3.csv"))
old = pd.read_csv(os.path.join(LO, "isles_dataset.csv"))[["subject_id", "tici", "onset_to_recan_min", "nihss_24h", "mrs90_clin"]]
d = v2.merge(old, on="subject_id", how="left")
d["mrs90"] = d.mrs90.fillna(d.mrs90_clin)
d["tici"] = d.tici.astype(str).str.replace(".0", "", regex=False)
d["qc_pass"] = (d.qc_reg_dice >= 0.85) & (d.qc_dwi_cover_brain >= 0.80)
L = lambda s: np.log1p(s.clip(lower=0))
d["contra_frac"] = d.final_contra_ml / d.final_ml.replace(0, np.nan)
for c in ["core_nocl_ml", "core_ml", "core20_ml", "core38_ml", "hyp_ml", "hyp10_ml", "final_cov_ml", "pen_lost_cov_ml", "final_outside_hyp_cov_ml", "pen_cov_ml"]:
    d["l_" + c] = L(d[c])
d["salvage"] = 1 - d.pen_lost_cov_ml / d.pen_cov_ml.replace(0, np.nan)
d.to_csv(os.path.join(LO, "isles_v3_dataset.csv"), index=False)

qc = pd.DataFrame({
    "metric": ["patients", "QC pass", "side: LVO and Tmax agree", "side: Tmax only", "bilateral/undetermined",
               "registration Dice, median (IQR)", "DWI brain coverage, median", "final infarct inside hypoperfusion, median",
               "core v1 -> v2, median mL", "hypoperfusion v1 -> v2, median mL", "CSF removed from v1 core, median mL",
               "LVO/Tmax side conflict", "final infarct >50% contralateral"],
    "value": [len(d), int(d.qc_pass.sum()), int((d.side_src == "lvo+tmax").sum()), int((d.side_src == "tmax_only").sum()),
              int((d.side == "bilateral").sum()),
              f"{d.qc_reg_dice.median():.3f} ({d.qc_reg_dice.quantile(.25):.3f}-{d.qc_reg_dice.quantile(.75):.3f})",
              f"{d.qc_dwi_cover_brain.median():.2f}", f"{d.qc_final_in_hyp.median():.2f} (v1 {d.v1_final_in_hyp.median():.2f})",
              f"{d.v1_core_ml.median():.1f} -> {d.core_ml.median():.1f}", f"{d.v1_hyp_ml.median():.1f} -> {d.hyp_ml.median():.1f}",
              f"{d.v1_core_in_csf_ml.median():.1f}", int(d.side_src.str.startswith("conflict").sum()), int((d.contra_frac > 0.5).sum())]})
qc.to_csv(os.path.join(RES, "isles_v3_qc.csv"), index=False)

out = []


def ordinal(label, D, x):
    D = D.dropna(subset=["mrs90", "age", "nihss", x])
    m = OrderedModel(D.mrs90.astype(int), D[[x, "age", "nihss"]].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=4000)
    out.append({"analysis": label, "x": x, "n": len(D), "OR": np.exp(m.params[x]), "lo": np.exp(m.params[x] - 1.96 * m.bse[x]),
                "hi": np.exp(m.params[x] + 1.96 * m.bse[x]), "p": m.pvalues[x]})


P = d[d.qc_pass]
for x in ["l_core_nocl_ml", "l_core_ml", "l_core20_ml", "l_core38_ml", "l_hyp_ml", "l_hyp10_ml"]:
    ordinal("B. admission tissue -> mRS", P, x)
for x in ["l_pen_lost_cov_ml", "l_final_cov_ml", "l_final_outside_hyp_cov_ml"]:
    ordinal("C. tissue fate -> mRS", P, x)
for x in ["l_core_ml", "l_pen_lost_cov_ml", "l_final_cov_ml"]:
    ordinal("E. sensitivity: excluding bilateral", P[P.side != "bilateral"], x)
    ordinal("E. sensitivity: all patients (no QC exclusion)", d, x)
    ordinal("E. sensitivity: excluding LVO/Tmax side conflict", P[~P.side_src.str.startswith("conflict")], x)
    ordinal("E. sensitivity: excluding final infarct >50% contralateral", P[~(P.contra_frac > 0.5)], x)

K = P[P.tici.isin(["2c", "3"])].copy(); K["is2c"] = (K.tici == "2c").astype(int)
for y in ["l_pen_lost_cov_ml", "l_final_cov_ml", "salvage"]:
    D = K.dropna(subset=[y, "l_core_ml", "l_hyp_ml", "age", "nihss", "onset_to_recan_min"])
    m = smf.ols(f"{y} ~ is2c + l_core_ml + l_hyp_ml + age + nihss + onset_to_recan_min", data=D).fit(cov_type="HC1")
    e, ci = m.params["is2c"], m.conf_int().loc["is2c"]
    mw = stats.mannwhitneyu(K.loc[K.is2c == 1, y].dropna(), K.loc[K.is2c == 0, y].dropna()).pvalue
    out.append({"analysis": "D. TICI 2c vs 3", "x": y, "n": len(D), "OR": np.exp(e) if y != "salvage" else e,
                "lo": np.exp(ci[0]) if y != "salvage" else ci[0], "hi": np.exp(ci[1]) if y != "salvage" else ci[1], "p": m.pvalues["is2c"],
                "p_mannwhitney": mw, "median_2c": K.loc[K.is2c == 1, y[2:] if y != "salvage" else y].median(),
                "median_3": K.loc[K.is2c == 0, y[2:] if y != "salvage" else y].median()})
res = pd.DataFrame(out)
res.to_csv(os.path.join(RES, "isles_v3_models.csv"), index=False)
pd.set_option("display.width", 220)
print(qc.to_string(index=False)); print(res.round(3).to_string(index=False))
print("TICI among QC-pass:", P.tici.value_counts().to_dict())
