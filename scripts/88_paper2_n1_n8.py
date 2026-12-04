"""Paper 2 Addendum D (results/paper2_fingerprint_plan.md, 2026-12-02): N1 water-corrected mismatch; N8 unaffected-hemisphere CBF.
Output: results/paper2_n1_n8.csv"""
import glob
import os
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from statsmodels.miscmodels.ordinal_model import OrderedModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from po_fast import po_nll, _cuts

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv"))
B = pd.read_csv(os.path.join(PROJ, "local_only", "isles_baseline_clinical.csv"))[["subject_id", "Center"]]
D = D.merge(B, on="subject_id", how="left")
NW = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PROJ, "kaggle", "isles_im2", "full", "c*", "im2_nwu_cells.csv")))], ignore_index=True)
rows = []; rng = np.random.default_rng(88)


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})


pen = NW[(NW.core == 0) & (NW.tmax_bin >= 2)].groupby(["subject_id", "nwu_bin"]).n_vox.sum().unstack(fill_value=0)
D = D.merge((pen[[4, 5]].sum(axis=1) / pen.sum(axis=1)).rename("committed_share").reset_index(), on="subject_id", how="left")   # bins 4-5 = NWU >= 4 %
D["committed_ml"] = D.committed_share * D.pen_cov_ml
D["l_core"] = np.log1p(D.core_ml); D["l_pen"] = np.log1p(D.pen_ml); D["cs10"] = D.committed_share * 10
add("N1", "committed share of penumbra (NWU >= 4 %), median (IQR)", int(D.committed_share.notna().sum()), D.committed_share.median(), D.committed_share.quantile(.25),
    D.committed_share.quantile(.75), np.nan, f"committed mL median {D.committed_ml.median():.1f}")
BASE = ["age", "nihss", "l_core", "l_pen", "rp_other", "rp_unk"]
K = 7


def fit(X, y):
    P = X.shape[1]; cum = np.clip(np.array([(y <= j).mean() for j in range(K - 1)]), 1e-3, 1 - 1e-3); t0 = np.log(cum / (1 - cum))
    st = np.r_[np.zeros(P), t0[0], np.log(np.clip(np.diff(t0), 1e-3, None))]
    r = minimize(lambda p: po_nll(p, X, y, K), st, jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    return r.x[:P]


def cindex(lp, y):
    num = den = 0.0
    for i in range(len(y)):
        d = y[i] - y[i + 1:]; m = d != 0
        if m.any():
            s = np.sign(lp[i] - lp[i + 1:][m]) * np.sign(d[m]); num += (s > 0).sum() + 0.5 * (s == 0).sum(); den += m.sum()
    return num / den


def lopo_c(df, base, extra):
    df = df.dropna(subset=base + extra + ["mrs90"]); y = df.mrs90.astype(int).values; n = len(y)
    out = {}
    for nm, cols in [("base", base), ("ext", base + extra)]:
        X = df[cols].astype(float).values; lp = np.zeros(n)
        for i in range(n):
            tr = np.ones(n, bool); tr[i] = False; mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd == 0] = 1
            Z = (X - mu) / sd; b = fit(Z[tr], y[tr]); lp[i] = Z[i] @ b
        out[nm] = lp
    d0 = cindex(out["ext"], y) - cindex(out["base"], y); ds = []
    for _ in range(2000):
        i = rng.integers(0, n, n); ds.append(cindex(out["ext"][i], y[i]) - cindex(out["base"][i], y[i]))
    ds = np.array(ds)
    return n, d0, np.percentile(ds, 2.5), np.percentile(ds, 97.5), 2 * min(np.mean(ds <= 0), np.mean(ds >= 0)), cindex(out["base"], y), cindex(out["ext"], y)


n, d0, lo, hi, p, cb, ce = lopo_c(D, BASE, ["committed_share"])
add("N1", "PRIMARY N1: LOPO ordinal C, base (age, NIHSS, core, penumbra, reperfusion) vs + committed share (difference)", n, d0, lo, hi, p, f"C base {cb:.3f}; + committed {ce:.3f}")
pN1 = p
n, d0, lo, hi, p, cb, ce = lopo_c(D[D.reperf == "2c3"], ["age", "nihss", "l_core", "l_pen"], ["committed_share"])
add("N1", "LOPO ordinal C, eTICI 2c-3 only: base vs + committed share (difference)", n, d0, lo, hi, p, f"C base {cb:.3f}; + committed {ce:.3f}")


def ordm(df, x, adj):
    df = df.dropna(subset=[x] + adj + ["mrs90"])
    m = OrderedModel(df.mrs90.astype(int).values, df[[x] + adj].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=5000)
    return np.exp(m.params[x]), np.exp(m.params[x] - 1.96 * m.bse[x]), np.exp(m.params[x] + 1.96 * m.bse[x]), m.pvalues[x], len(df)


def qb(df, x, adj):
    q = df.dropna(subset=[x] + adj + ["pen_cov_ml", "pen_lost_cov_ml"]); q = q[q.pen_cov_ml > 0.5]
    m = sm.GLM((q.pen_lost_cov_ml / q.pen_cov_ml).clip(0, 1), sm.add_constant(q[[x] + adj].astype(float)), family=sm.families.Binomial(), var_weights=q.pen_cov_ml).fit(scale="X2")
    return np.exp(m.params[x]), *np.exp(m.conf_int().loc[x]).values, m.pvalues[x], len(q)


for lab, df, adj in [("all", D, BASE), ("eTICI 2c-3", D[D.reperf == "2c3"], ["age", "nihss", "l_core", "l_pen"])]:
    e, lo, hi, p, n = qb(df, "cs10", [a for a in adj if a != "l_pen"] + ["l_hyp"])
    add("N1", f"penumbral infarction OR per 10% committed share ({lab})", n, e, lo, hi, p)
    e, lo, hi, p, n = ordm(df, "cs10", adj)
    add("N1", f"3-month mRS common OR per 10% committed share ({lab})", n, e, lo, hi, p)

# ---------------- N8 unaffected-hemisphere CBF, centre fixed effects
D["l2cbf"] = np.log2(D.ref_cbf)
ce_ = pd.get_dummies(D.Center.astype("Int64").astype(str), prefix="ctr", drop_first=True).astype(float); D = pd.concat([D, ce_], axis=1)
CT = list(ce_.columns)
add("N8", "centres and unaffected-hemisphere CBF by centre (median)", int(D.ref_cbf.notna().sum()), np.nan, np.nan, np.nan, np.nan,
    D.groupby("Center").ref_cbf.median().round(1).to_dict().__repr__())
e, lo, hi, p, n = qb(D, "l2cbf", ["age", "nihss", "l_core", "l_hyp", "rp_other", "rp_unk"] + CT)
add("N8", "PRIMARY N8: penumbral infarction OR per doubling of unaffected-hemisphere CBF (centre FE)", n, e, lo, hi, p)
pN8 = p
e, lo, hi, p, n = ordm(D, "l2cbf", BASE + CT)
add("N8", "3-month mRS common OR per doubling of unaffected-hemisphere CBF (centre FE)", n, e, lo, hi, p)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(PROJ, "results", "paper2_n1_n8.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 110)
print(res.round(4).to_string(index=False))
