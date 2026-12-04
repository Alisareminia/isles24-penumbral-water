"""ISLES'24 (149 thrombectomy patients, open data): reperfusion grade, tissue fate and 3-month outcome.

Inputs: kaggle/isles_tissue/out/isles_tissue.csv (per-patient volumes from the Kaggle job) and the per-patient
clinical files extracted from the Zenodo archive (TICI after intervention, mRS, NIHSS, times).
Questions:
  1. Do TICI 2b patients lose more penumbra and have more infarct growth than TICI 2c-3 patients?
  2. Does penumbra lost / final infarct volume predict 3-month mRS (ordinal), beyond age and NIHSS?
  3. Mediation: TICI 2b -> penumbra lost -> worse 3-month mRS.
Outputs: results/isles_dataset.csv (local_only), results/isles_models.csv
"""
import os
import glob
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
from scipy import stats

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJ, "kaggle", "isles_tissue", "out")
LO, RES = os.path.join(PROJ, "local_only"), os.path.join(PROJ, "results")
rng = np.random.default_rng(48)

t = pd.read_csv(os.path.join(SRC, "isles_tissue.csv"))
clin = []
for f in sorted(glob.glob(os.path.join(SRC, "sub-stroke*_ses-02_outcome.xlsx"))):
    sid = os.path.basename(f).split("_")[0]
    o = pd.read_excel(f).iloc[0].to_dict()
    b = pd.read_excel(f.replace("ses-02_outcome", "ses-01_demographic_baseline")).iloc[0].to_dict()
    clin.append({"subject_id": sid, **{f"o_{k}": v for k, v in o.items()}, **{f"b_{k}": v for k, v in b.items()}})
C = pd.DataFrame(clin)


def minutes(x):
    try:
        h, m, s = str(x).split(":")
        return int(h) * 60 + int(m)
    except Exception:
        return np.nan


C["tici"] = C["o_TICI postinterventional"].astype(str).str.strip().str.lower()
C["onset_to_recan_min"] = C["b_Onset to door"].map(minutes) + C["b_Door to recanalization"].map(minutes)
C["nihss_24h"] = pd.to_numeric(C["o_NIHSS 24h"], errors="coerce")
C["mrs90_clin"] = pd.to_numeric(C["o_mRS 3 months"], errors="coerce")
C["ivt_proxy_af"] = C["b_Atrial fibrillation"]
d = t.merge(C[["subject_id", "tici", "onset_to_recan_min", "nihss_24h", "mrs90_clin", "b_Hypertension", "b_Atrial fibrillation",
               "b_Diabetes", "b_Center"]], on="subject_id", how="left")
d["mrs90"] = d.mrs90.fillna(d.mrs90_clin)
d["rep"] = np.where(d.tici == "2b", "2b", np.where(d.tici.isin(["2c", "3"]), "2c-3", "other"))
d["is2b"] = (d.rep == "2b").astype(int)
d["growth_ml"] = d.final_ml - d.core_ml
d["pen_lost_ml"] = d.final_in_pen_ml
d["salvage"] = 1 - d.final_in_pen_ml / d.penumbra_ml
d["ratio"] = d.hypoperf_ml / d.core_ml.clip(lower=0.5)
d["unfav"] = (d.mrs90 >= 3).astype(float).where(d.mrs90.notna())
L = lambda s: np.log1p(s.clip(lower=0))
d["l_final"], d["l_penlost"], d["l_core"], d["l_hyp"] = L(d.final_ml), L(d.pen_lost_ml), L(d.core_ml), L(d.hypoperf_ml)
d["final_outside_l"] = L(d.final_outside_hyp_ml)
d.to_csv(os.path.join(LO, "isles_dataset.csv"), index=False)

out = []
print("TICI:", d.tici.value_counts(dropna=False).to_dict(), "| with mRS:", int(d.mrs90.notna().sum()))
desc = d.assign(grp=d.tici.replace({"3.0": "3"})).groupby("grp").agg(n=("subject_id", "size"), core=("core_ml", "median"), penumbra=("penumbra_ml", "median"),
                            final=("final_ml", "median"), pen_lost=("pen_lost_ml", "median"), salvage=("salvage", "median"),
                            growth=("growth_ml", "median"), mrs90=("mrs90", "median"), unfav=("unfav", "mean"),
                            nihss=("nihss", "median"), onset_recan=("onset_to_recan_min", "median"))
print(desc.round(2).to_string())

# 1. Reperfusion grade: ISLES'24 contains a single TICI 2b patient, so 2b vs 2c-3 cannot be tested.
#    Secondary comparison instead: near-complete (2c) vs complete (3) reperfusion.
k = d[d.tici.isin(["2c", "3", "3.0"])].copy(); k["is2c"] = (k.tici == "2c").astype(int)
for y, lab in [("l_final", "final infarct (log mL)"), ("l_penlost", "penumbra lost (log mL)"), ("salvage", "penumbral salvage (fraction)")]:
    a, b_ = k.loc[k.is2c == 1, y].dropna(), k.loc[k.is2c == 0, y].dropna()
    mw = stats.mannwhitneyu(a, b_, alternative="two-sided").pvalue
    D = k.dropna(subset=[y, "l_core", "l_hyp", "age", "nihss", "onset_to_recan_min"])
    m = smf.ols(f"{y} ~ is2c + l_core + l_hyp + age + nihss + onset_to_recan_min", data=D).fit(cov_type="HC1")
    eff = m.params["is2c"]; ci = m.conf_int().loc["is2c"]
    out.append({"question": "1. TICI 2c vs 3 (secondary)", "outcome": lab, "n": len(D),
                "estimate": np.exp(eff) if y != "salvage" else eff, "lo": np.exp(ci[0]) if y != "salvage" else ci[0],
                "hi": np.exp(ci[1]) if y != "salvage" else ci[1], "p": m.pvalues["is2c"], "p_mannwhitney": mw,
                "scale": "ratio of (1+mL), adjusted" if y != "salvage" else "difference, adjusted"})

# 2. tissue fate -> 3-month mRS (ordinal), adjusted for age and NIHSS
for x, lab in [("l_final", "final infarct, per log(1+mL)"), ("l_penlost", "penumbra lost, per log(1+mL)"), ("l_core", "core, per log(1+mL)"),
               ("final_outside_l", "infarct outside initial hypoperfusion, per log(1+mL)")]:
    D = d.dropna(subset=[x, "mrs90", "age", "nihss"])
    m = OrderedModel(D.mrs90.astype(int), D[[x, "age", "nihss"]].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=4000)
    out.append({"question": "2. tissue -> 3-month mRS (ordinal)", "outcome": lab, "n": len(D), "estimate": np.exp(m.params[x]),
                "lo": np.exp(m.params[x] - 1.96 * m.bse[x]), "hi": np.exp(m.params[x] + 1.96 * m.bse[x]), "p": m.pvalues[x],
                "scale": "common OR (higher = worse)"})

# 3. Does admission tissue predict outcome less than tissue fate? Compare model fit (AIC) of core+penumbra vs final infarct
base = d.dropna(subset=["mrs90", "age", "nihss", "l_core", "l_hyp", "l_final"])
for lab, cols in [("admission: age + NIHSS + core + hypoperfusion", ["age", "nihss", "l_core", "l_hyp"]),
                  ("+ final infarct (tissue fate)", ["age", "nihss", "l_core", "l_hyp", "l_final"])]:
    m = OrderedModel(base.mrs90.astype(int), base[cols].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=4000)
    out.append({"question": "3. model fit", "outcome": lab, "n": len(base), "estimate": m.aic, "scale": "AIC (lower = better)"})

res = pd.DataFrame(out)
res.to_csv(os.path.join(RES, "isles_models.csv"), index=False)
desc.to_csv(os.path.join(RES, "isles_by_tici.csv"))
pd.set_option("display.width", 220)
print(res.round(3).to_string(index=False))
print("validation: spearman final infarct vs NIHSS 24h:", round(stats.spearmanr(d.final_ml, d.nihss_24h, nan_policy="omit")[0], 2),
      "| final vs mRS90:", round(stats.spearmanr(d.final_ml, d.mrs90, nan_policy="omit")[0], 2))
