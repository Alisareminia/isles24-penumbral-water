"""Paper 2 Addendum J, J3 (sub-visual water) and J4 (end-arterial deep grey matter); plan written before running.
Input: K3 penumbral voxel samples (all patients). Models fit on <= 8,000 voxels per patient (weights rescaled), binomial GLM
with patient-clustered SEs. Output: results/paper2_expansion_J_local.csv"""
import gc, glob, os, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(PROJ, "kaggle", "isles_k3", "full")
V = pd.concat([pd.read_parquet(f, columns=["subject_id", "w", "nwu", "tmax", "rcbf", "rcbv", "rmtt", "depth", "dcore", "gm", "inf"])
               for f in sorted(glob.glob(os.path.join(ROOT, "*", "k3_voxels.parquet")))], ignore_index=True)
rows = []


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note}); print(rows[-1], flush=True)


for c in ["nwu", "tmax", "rcbf", "rcbv", "rmtt", "depth", "dcore"]:
    lo, hi = V[c].quantile([0.005, 0.995]); V[c] = V[c].clip(lo, hi).astype("float32")
V["lrcbf"] = np.log(V.rcbf.clip(lower=0.02)); V["lrcbv"] = np.log(V.rcbv.clip(lower=0.02)); V["nwu2"] = V.nwu / 2
V["tb"] = pd.cut(V.tmax, [0, 8, 10, 14, 20, 1e9], labels=False); V["cb"] = pd.cut(V.rcbf, [-1, 0.5, 0.7, 0.9, 1.1, 1e9], labels=False)
V = V.dropna(subset=["nwu", "tmax", "lrcbf", "lrcbv", "rmtt", "depth", "dcore", "inf"])
n0 = V.groupby("subject_id").size()
V = V.groupby("subject_id", group_keys=False).apply(lambda g: g.sample(min(len(g), 8000), random_state=11)).reset_index(drop=True)
V["w"] = V.w * V.subject_id.map(n0) / V.groupby("subject_id").w.transform("size"); gc.collect()
print("voxels", len(V), "patients", V.subject_id.nunique(), flush=True)
PERF = "cr(tmax, df=4) + cr(lrcbf, df=4) + cr(lrcbv, df=4) + cr(rmtt, df=4) + cr(depth, df=4) + cr(dcore, df=4)"


def fit(df, formula):
    X = dmatrix(formula, df, return_type="dataframe")
    m = sm.GLM(df.inf.values, X, family=sm.families.Binomial(), var_weights=(df.w / df.w.mean()).values).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]})
    return m, X


def orr(m, t):
    return (np.exp(m.params[t]), *np.exp(m.conf_int().loc[t]).values, m.pvalues[t])


# ===== J3 sub-visual water
S = V[V.nwu < 4].reset_index(drop=True)
m, _ = fit(S, PERF + " + nwu2")
add("J3", "PRIMARY J3: sub-visual water (NWU < 4%), OR per 2% + splines of 4 perfusion maps, depth, distance to core", S.subject_id.nunique(), *orr(m, "nwu2"),
    f"{len(S)} voxels; {100 * S.w.sum() / V.w.sum():.0f}% of penumbral volume")
S2 = V[(V.nwu >= 0) & (V.nwu < 4)].reset_index(drop=True)
m, _ = fit(S2, PERF + " + nwu2"); add("J3", "water OR per 2% within 0 <= NWU < 4%", S2.subject_id.nunique(), *orr(m, "nwu2"))
del S, S2; gc.collect()
m, X = fit(V, PERF + " + nwu2")
p1 = m.predict(X); X0 = X.copy(); X0["nwu2"] = np.minimum(V.nwu2.values, 0); p0 = m.predict(X0)
ex = V.w.values * (p1 - p0); sub = (V.nwu >= 0) & (V.nwu < 4)
add("J3", "share of water-attributable excess infarction in sub-visual voxels (0 <= NWU < 4%)", V.subject_id.nunique(), ex[sub.values].sum() / ex.sum(), np.nan, np.nan, np.nan,
    f"excess {ex.sum() * 1:.0f} voxel-units; sub-visual voxels {100 * V.w[sub].sum() / V.w[V.nwu >= 0].sum():.0f}% of NWU>=0 volume")
del X, X0; gc.collect()

# ===== J4 deep grey matter (end-arterial) vs cortical grey vs white
V["cls"] = np.select([(V.gm == 1) & (V.depth < 10), (V.gm == 1) & (V.depth >= 20), V.gm == 0], ["cgm", "dgm", "wm"], "other")
D = V[V.cls != "other"].reset_index(drop=True)
D["dg"] = (D.cls == "dgm").astype(float); D["wmi"] = (D.cls == "wm").astype(float); D["ix_dg"] = D.nwu2 * D.dg; D["ix_wm"] = D.nwu2 * D.wmi
m, _ = fit(D, "nwu2 + dg + wmi + ix_dg + ix_wm + C(tb) + C(cb)")
add("J4", "PRIMARY J4: water (per 2%) x deep grey matter vs cortical grey matter, ratio of ORs", D.subject_id.nunique(), *orr(m, "ix_dg"))
add("J4", "water x white matter vs cortical grey matter, ratio of ORs", D.subject_id.nunique(), *orr(m, "ix_wm"))
for c_, lab in [("cgm", "cortical grey matter (depth < 10 mm)"), ("dgm", "deep grey matter (depth >= 20 mm)"), ("wm", "white matter")]:
    E = D[D.cls == c_]; m, _ = fit(E, "nwu2 + C(tb) + C(cb)")
    add("J4", f"water OR per 2% in {lab}", E.subject_id.nunique(), *orr(m, "nwu2"),
        f"{100 * E.w.sum() / D.w.sum():.0f}% of volume; infarcted {100 * (E.w * E.inf).sum() / E.w.sum():.1f}%; median NWU {E.nwu.median():.1f}")
pd.DataFrame(rows).to_csv(os.path.join(PROJ, "results", "paper2_expansion_J_local.csv"), index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
