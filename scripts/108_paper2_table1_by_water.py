"""Paper 2 manuscript Table 1 (descriptive): patient characteristics by thirds of the water-laden share of the
penumbra (voxel NWU >= 4%), 143 patients in the voxel analyses. Kruskal-Wallis (continuous) and chi-square
(categorical) tests across thirds; descriptive only."""
import os
import numpy as np, pandas as pd
from scipy import stats
PROJ = os.path.expanduser("~/projects/Post thrombectomy Bp")
P = pd.read_csv(os.path.join(PROJ, "kaggle/isles_figs/data3/fd3_patients.csv"))
D = pd.read_csv(os.path.join(PROJ, "local_only/paper2_imaging_patient.csv"))[["subject_id", "sex", "hyp_cov_ml", "final_ml", "im2_nwu_ctrl_med"]]
B = pd.read_csv(os.path.join(PROJ, "local_only/isles_baseline_clinical.csv"))
def hm(x):
    try:
        h, m, s = str(x).split(":"); return int(h) * 60 + int(m) + float(s) / 60
    except Exception:
        return np.nan
for c in ["Door to imaging", "Door to recanalization"]:
    B[c + " min"] = B[c].map(hm)
X = P.merge(D, on="subject_id", how="left").merge(B, on="subject_id", how="left")
X["third"] = pd.qcut(X.share, 3, labels=["Low", "Middle", "High"])
rng = X.groupby("third", observed=True).share.agg(["min", "max", "size"])
print(rng.mul([100, 100, 1]).round(0))
X["ct_reperf_h"] = (X["Door to recanalization min"] - X["Door to imaging min"]) / 60
X.loc[X.ct_reperf_h <= 0, "ct_reperf_h"] = np.nan
X.loc[~X.tici.isin(["2c", "3"]), "ct_reperf_h"] = np.nan
X["female"] = (X.Sex == "F").astype(float).where(X.Sex.notna())
X["munich"] = (X.Center == 1).astype(float)
X["pen_inf_pct"] = 100 * X.lost_frac; X["nwu"] = X.im2_nwu_pen_med; X["share_pct"] = 100 * X.share
X["mrs02"] = (X.mrs90 <= 2).astype(float).where(X.mrs90.notna()); X["dead"] = (X.mrs90 == 6).astype(float).where(X.mrs90.notna())
G = ["Low", "Middle", "High"]
def med(v, d=0, show_n=False):
    v = v.dropna(); q = np.percentile(v, [25, 50, 75]) if len(v) else [np.nan] * 3
    f = lambda z: f"{z:.{d}f}".replace("-", "−")
    s = f"{f(q[1])} ({f(q[0])}–{f(q[2])})" if q[0] >= 0 else f"{f(q[1])} ({f(q[0])} to {f(q[2])})"
    return s + (f", n = {len(v)}" if show_n else "")
def frac(v):
    v = v.dropna(); return f"{int(v.sum())}/{len(v)} ({100 * v.mean():.0f}%)"
def p_cont(col):
    gs = [X.loc[X.third == g, col].dropna() for g in G]; return stats.kruskal(*gs).pvalue
def p_cat(col):
    T = pd.crosstab(X.third, X[col]); return stats.chi2_contingency(T)[1] if T.shape[1] > 1 else np.nan
rows = []
def cont(lbl, col, d=0, show_n=False, sec=None):
    rows.append([lbl, med(X[col], d, show_n)] + [med(X.loc[X.third == g, col], d, show_n) for g in G] + [p_cont(col)])
def cat(lbl, col):
    rows.append([lbl, frac(X[col])] + [frac(X.loc[X.third == g, col]) for g in G] + [p_cat(col)])
def head(lbl):
    rows.append([lbl, "", "", "", "", np.nan])
head("Clinical")
cont("Age, years", "age"); cat("Female sex", "female"); cont("NIHSS at admission", "nihss")
cat("Atrial fibrillation", "Atrial fibrillation"); cat("Diabetes", "Diabetes"); cont("Admission glucose, mg/dL", "Glucose", 0, True)
cat("Wake-up stroke", "Wake-up"); cont("Onset to CT, min", "onset_to_imaging_min", 0, True); cont("Door to CT, min", "Door to imaging min", 0, True)
cat("Munich centre", "munich")
head("Admission imaging")
cont("Hypoperfused volume (Tmax > 6 s), mL", "hyp_cov_ml"); cont("Core (rCBF < 30%), mL", "core_ml", 1); cont("Penumbra, mL", "pen_cov_ml")
cont("Median penumbral NWU, %", "nwu", 1); cont("Median NWU, unaffected tissue, %", "im2_nwu_ctrl_med", 1); cont("Water-laden share of penumbra, %", "share_pct")
head("Reperfusion")
X["t3"] = (X.tici == "3").astype(float).where(X.tici.notna()); X["t2c"] = (X.tici == "2c").astype(float).where(X.tici.notna())
X["tnr"] = X.tici.isna().astype(float)
rows.append(["eTICI 3 / 2c / 2a–2b / not recorded"] + [f"{(s.tici == '3').sum()} / {(s.tici == '2c').sum()} / {s.tici.isin(['2a', '2b', '2a2b', '2a-2b']).sum()} / {s.tici.isna().sum()}" for s in [X] + [X[X.third == g] for g in G]]
            + [stats.chi2_contingency(pd.crosstab(X.third, X.tici.fillna("nr")))[1]])
cont("CT to reperfusion (eTICI 2c–3), h", "ct_reperf_h", 1, True)
head("Outcome")
cont("Final infarct, mL", "final_ml", 1); cont("Penumbra infarcted, %", "pen_inf_pct", 1)
cont("3-month mRS", "mrs90", 0, True); cat("3-month mRS 0–2", "mrs02"); cat("Death at 3 months", "dead")
T = pd.DataFrame(rows, columns=["characteristic", "all", "low", "middle", "high", "p"])
T.to_csv(os.path.join(PROJ, "results/paper2_table1_by_water.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 40); print(T.to_string())
print(X.tici.value_counts(dropna=False).to_dict())
