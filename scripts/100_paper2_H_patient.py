"""Paper 2 Addendum H, patient-level analyses (plan written before running): H5 mediation, H6 futile recanalisation,
H8 24-h NIHSS. Output: results/paper2_expansion_H_patient.csv"""
import glob
import os
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from po_fast import po_nll

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NW = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PROJ, "kaggle", "isles_im2", "full", "c*", "im2_nwu_cells.csv")))], ignore_index=True)
D = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv"))
cs = NW[(NW.core == 0) & (NW.tmax_bin >= 2)].groupby(["subject_id", "nwu_bin"]).n_vox.sum().unstack(fill_value=0)
D = D.merge((cs[[4, 5]].sum(axis=1) / cs.sum(axis=1)).rename("wl_share").reset_index(), on="subject_id", how="left")
D["wl10"] = D.wl_share * 10; D["l_pen"] = np.log1p(D.pen_ml); D["l_lost"] = np.log1p(D.pen_lost_cov_ml); D["l_nih"] = np.log1p(D.nihss); D["l_core"] = np.log1p(D.core_ml)
rng = np.random.default_rng(2026); rows = []
K_ = 7


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note}); print(rows[-1], flush=True)


def po_beta(X, y):
    P_ = X.shape[1]; cum = np.clip(np.array([(y <= j).mean() for j in range(K_ - 1)]), 1e-3, 1 - 1e-3); t0 = np.log(cum / (1 - cum))
    st = np.r_[np.zeros(P_), t0[0], np.log(np.clip(np.diff(t0), 1e-3, None))]
    return minimize(lambda p: po_nll(p, X, y, K_), st, jac=True, method="L-BFGS-B").x[:P_]


# H5 mediation (all patients with mRS; reperfusion category adjusted)
M = D.dropna(subset=["mrs90", "wl10", "age", "nihss", "l_core", "l_pen", "l_lost"]).reset_index(drop=True)
M["rp2c"] = (M.tici == "2c").astype(float); M["rpo"] = (~M.tici.isin(["2c", "3"])).astype(float)
base = ["wl10", "age", "nihss", "l_core", "l_pen", "rp2c", "rpo"]; y = M.mrs90.astype(int).values


def med(df):
    yy = df.mrs90.astype(int).values; X0 = df[base].values; X1 = df[base + ["l_lost"]].values
    mu0, sd0 = X0.mean(0), X0.std(0); mu1, sd1 = X1.mean(0), X1.std(0); sd0[sd0 == 0] = 1; sd1[sd1 == 0] = 1
    b0 = po_beta((X0 - mu0) / sd0, yy)[0] / sd0[0]; b1 = po_beta((X1 - mu1) / sd1, yy)[0] / sd1[0]
    return b0, b1


b0, b1 = med(M); bs = []
for _ in range(2000):
    d_ = M.iloc[rng.integers(0, len(M), len(M))]
    try:
        x0, x1 = med(d_); bs.append((x0, x1, 1 - x1 / x0 if x0 != 0 else np.nan))
    except Exception:
        pass
bs = np.array(bs)
add("H5", "mRS common OR per 10% water-laden penumbra, total (adjusted, no mediator)", len(M), np.exp(b0), *np.exp(np.nanpercentile(bs[:, 0], [2.5, 97.5])), 2 * min(np.mean(bs[:, 0] <= 0), np.mean(bs[:, 0] >= 0)))
add("H5", "same, + log penumbra lost (mediator-adjusted, 'direct')", len(M), np.exp(b1), *np.exp(np.nanpercentile(bs[:, 1], [2.5, 97.5])), 2 * min(np.mean(bs[:, 1] <= 0), np.mean(bs[:, 1] >= 0)))
dd = bs[:, 0] - bs[:, 1]
add("H5", "PRIMARY H5: proportion of the water-mRS association explained by penumbral infarction", len(M), 1 - b1 / b0, *np.nanpercentile(bs[:, 2], [2.5, 97.5]),
    2 * min(np.mean(dd <= 0), np.mean(dd >= 0)), "p = bootstrap test of beta_total - beta_direct = 0")

# H6 futile recanalisation
F = D[D.tici.isin(["2c", "3"])].dropna(subset=["mrs90", "wl10", "age", "nihss", "l_core", "l_pen"]).reset_index(drop=True)
F["fut"] = (F.mrs90 >= 4).astype(int)
cov = ["age", "nihss", "l_core", "l_pen"]
m6 = sm.GLM(F.fut, sm.add_constant(F[cov + ["wl10"]]), family=sm.families.Binomial()).fit()
add("H6", "futile recanalisation (mRS 4-6 after eTICI 2c-3): OR per 10% water-laden penumbra", len(F), np.exp(m6.params["wl10"]), *np.exp(m6.conf_int().loc["wl10"]).values, m6.pvalues["wl10"], f"{F.fut.sum()} futile of {len(F)}")
pr = {"base": np.zeros(len(F)), "water": np.zeros(len(F))}
for i in range(len(F)):
    tr = np.ones(len(F), bool); tr[i] = False
    for nm, cc in [("base", cov), ("water", cov + ["wl10"])]:
        mm = sm.GLM(F.fut[tr], sm.add_constant(F.loc[tr, cc]), family=sm.families.Binomial()).fit()
        pr[nm][i] = np.asarray(mm.predict(sm.add_constant(F.loc[[i], cc], has_constant="add")))[0]
a0, a1 = roc_auc_score(F.fut, pr["base"]), roc_auc_score(F.fut, pr["water"]); ds = []
for _ in range(2000):
    ii = rng.integers(0, len(F), len(F))
    if 0 < F.fut.values[ii].mean() < 1:
        ds.append(roc_auc_score(F.fut.values[ii], pr["water"][ii]) - roc_auc_score(F.fut.values[ii], pr["base"][ii]))
ds = np.array(ds)
add("H6", "PRIMARY H6: LOPO AUC for futile recanalisation, + water minus base (age, NIHSS, core, penumbra)", len(F), a1 - a0, *np.percentile(ds, [2.5, 97.5]),
    2 * min(np.mean(ds <= 0), np.mean(ds >= 0)), f"AUC base {a0:.3f}; + water {a1:.3f}")

# H8 24-h NIHSS
N = D.dropna(subset=["nihss_24h", "wl10", "age", "l_nih", "l_core", "l_pen"]).copy()
N["rp2c"] = (N.tici == "2c").astype(float); N["rp3"] = (N.tici == "3").astype(float)
m8 = sm.OLS(np.log1p(N.nihss_24h), sm.add_constant(N[["wl10", "age", "l_nih", "l_core", "l_pen", "rp2c", "rp3"]])).fit(cov_type="HC3")
add("H8", "PRIMARY H8: 24-h NIHSS ratio (exp beta on log(1+NIHSS)) per 10% water-laden penumbra", len(N), np.exp(m8.params["wl10"]), *np.exp(m8.conf_int().loc["wl10"]).values, m8.pvalues["wl10"])
pd.DataFrame(rows).to_csv(os.path.join(PROJ, "results", "paper2_expansion_H_patient.csv"), index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
