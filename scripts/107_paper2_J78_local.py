"""Paper 2 Addendum J7 (water topography, patient level) and J8 (water x leukoaraiosis, voxel level); plan written before
running. Inputs: K3 penumbral voxel samples; atlas-kernel subject table (contralateral WM and cortex HU, MNI QC); patient table.
Output: results/paper2_expansion_J78.csv"""
import gc, glob, os, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = pd.concat([pd.read_parquet(f, columns=["subject_id", "w", "nwu", "tmax", "rcbf", "dcore", "inf"])
               for f in sorted(glob.glob(os.path.join(PROJ, "kaggle", "isles_k3", "full", "*", "k3_voxels.parquet")))], ignore_index=True)
AT = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PROJ, "kaggle", "isles_atlas", "full", "c*", "at_subject.csv")))], ignore_index=True).drop_duplicates("subject_id")
D = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv"))
rows = []


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note}); print(rows[-1], flush=True)


for c in ["nwu", "tmax", "rcbf"]:
    lo, hi = V[c].quantile([0.005, 0.995]); V[c] = V[c].clip(lo, hi).astype("float32")
V = V.dropna(subset=["nwu", "tmax", "rcbf", "inf"])


# ===== J7 water topography (patient level)
def wq(x, w, q):
    o = np.argsort(x); cw = np.cumsum(w[o]) / w.sum(); return float(np.interp(q, cw, x[o]))


T = []
for s, g in V.groupby("subject_id"):
    x, w = g.nwu.values.astype(float), g.w.values.astype(float); r = {"subject_id": s, "iqr": wq(x, w, .75) - wq(x, w, .25), "med": wq(x, w, .5)}
    h = g[g.dcore < 98]
    if len(h) > 200 and h.dcore.nunique() > 10:
        r["grad"] = np.polyfit(np.log2(h.dcore.clip(lower=1)), h.nwu, 1, w=h.w)[0]
    T.append(r)
T = pd.DataFrame(T)
P = D.merge(T, on="subject_id"); P = P[P.pen_cov_ml > 0.5].copy()
ADJ = ["med", "age", "nihss", "l_hyp", "rp_other", "rp_unk"]
for x, lab, prim in [("iqr", "heterogeneity (IQR of penumbral NWU), per 1 SD", True), ("grad", "core-to-periphery water gradient (NWU per doubling of distance), per 1 SD", False)]:
    q = P.dropna(subset=[x] + ADJ + ["pen_cov_ml", "pen_lost_cov_ml"]).copy(); q["z"] = (q[x] - q[x].mean()) / q[x].std()
    m = sm.GLM((q.pen_lost_cov_ml / q.pen_cov_ml).clip(0, 1), sm.add_constant(q[["z"] + ADJ].astype(float)), family=sm.families.Binomial(), var_weights=q.pen_cov_ml).fit(scale="X2")
    add("J7", ("PRIMARY J7: " if prim else "") + f"penumbral infarction OR, water {lab}, adjusted for median water", len(q), np.exp(m.params["z"]), *np.exp(m.conf_int().loc["z"]).values, m.pvalues["z"],
        f"median {q[x].median():.2f}; r with median NWU {np.corrcoef(q[x], q.med)[0, 1]:.2f}")

# ===== J8 water x leukoaraiosis (voxel level)
AT["wmcx"] = AT.at_wm_hu_contra - AT.at_cx_hu_contra
ok = AT[(AT.at_qc_brain_dice >= 0.80) & AT.wmcx.notna()][["subject_id", "wmcx"]]
n0 = V.groupby("subject_id").size()
W = V[V.subject_id.isin(ok.subject_id)].groupby("subject_id", group_keys=False).apply(lambda g: g.sample(min(len(g), 8000), random_state=17)).reset_index(drop=True)
W["w"] = W.w * W.subject_id.map(n0) / W.groupby("subject_id").w.transform("size")
W = W.merge(ok, on="subject_id"); W["wc"] = W.wmcx - ok.wmcx.median(); W["nwu2"] = W.nwu / 2; W["ix"] = W.nwu2 * W.wc
W["tb"] = pd.cut(W.tmax, [0, 8, 10, 14, 20, 1e9], labels=False); W["cb"] = pd.cut(W.rcbf, [-1, 0.5, 0.7, 0.9, 1.1, 1e9], labels=False); del V; gc.collect()


def cl(df, fm, t):
    X = dmatrix(fm, df, return_type="dataframe")
    m = sm.GLM(df.inf.values, X, family=sm.families.Binomial(), var_weights=(df.w / df.w.mean()).values).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]})
    return (np.exp(m.params[t]), *np.exp(m.conf_int().loc[t]).values, m.pvalues[t])


add("J8", "PRIMARY J8: water (per 2%) x WM rarefaction (contralateral WM minus cortex HU, per 1 HU) interaction, ratio of ORs", W.subject_id.nunique(),
    *cl(W, "nwu2 + wc + ix + C(tb) + C(cb)", "ix"), f"median WM-cortex {ok.wmcx.median():.1f} HU (more negative = more rarefied)")
q = ok.wmcx.quantile([1 / 3, 2 / 3]).values; W["t"] = np.digitize(W.wmcx, q)
for t_, lab in enumerate(["most rarefied (lowest WM-cortex HU)", "middle", "least rarefied"]):
    E = W[W.t == t_]; add("J8", f"water OR per 2% in {lab} tertile", E.subject_id.nunique(), *cl(E, "nwu2 + C(tb) + C(cb)", "nwu2"))
pd.DataFrame(rows).to_csv(os.path.join(PROJ, "results", "paper2_expansion_J78.csv"), index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
