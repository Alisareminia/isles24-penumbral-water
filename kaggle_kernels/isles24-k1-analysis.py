"""Paper 2 Addendum G, K1 (plan: results/paper2_fingerprint_plan.md, written before running).
K1a: does NCCT water add to ALL four perfusion maps + geometry for penumbral voxel fate? (natural-spline logistic,
     patient-grouped 10-fold CV, weighted AUC, patient bootstrap of the AUC difference; clustered OR per 2% NWU)
K1b: water in the Tmax 4-6 s ring ("benign oligaemia"): infarction OR per 2% NWU (clustered, adjusted for Tmax and rCBF);
     share of ring infarction that occurs in water-laden (NWU >= 4%) ring tissue.
Implementation notes (fixed before looking at results): NWU, Tmax, rCBF, rCBV, rMTT winsorised at the 0.5/99.5 percentiles
of each region; rCBF and rCBV log-transformed; CV fits on up to 10,000 sampled voxels per patient (weights rescaled);
sampling weight w = region voxels / sampled voxels. Output: results/paper2_expansion_K1.csv"""
import glob
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix, build_design_matrices
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ONK = os.path.exists("/kaggle/input")
PROJ = "/kaggle/working" if ONK else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = sorted(glob.glob("/kaggle/input/**/k1_voxels.parquet", recursive=True)) if ONK else sorted(glob.glob(os.path.join(PROJ, "kaggle", "isles_k1", "full", "c*", "k1_voxels.parquet")))
print(FILES, flush=True)
V = pd.concat([pd.read_parquet(f) for f in FILES], ignore_index=True).drop_duplicates(["subject_id", "region", "nwu", "tmax", "rcbf", "depth"])
OUTR = PROJ if ONK else os.path.join(PROJ, "results"); OUTL = PROJ if ONK else os.path.join(PROJ, "local_only")
rng = np.random.default_rng(2026); rows = []


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})
    print(rows[-1], flush=True)


def prep(d):
    d = d.copy()
    for c in ["nwu", "tmax", "rcbf", "rcbv", "rmtt", "depth", "dcore"]:
        lo, hi = d[c].quantile([0.005, 0.995]); d[c] = d[c].clip(lo, hi)
    d["lrcbf"] = np.log(d.rcbf.clip(lower=0.02)); d["lrcbv"] = np.log(d.rcbv.clip(lower=0.02)); d["nwu2"] = d.nwu / 2
    return d.dropna(subset=["nwu", "tmax", "lrcbf", "lrcbv", "rmtt", "depth", "dcore", "inf"])


PERF = "cr(tmax, df=4) + cr(lrcbf, df=4) + cr(lrcbv, df=4) + cr(rmtt, df=4) + cr(depth, df=4) + cr(dcore, df=4)"


def wauc(y, p, w):
    return roc_auc_score(y, p, sample_weight=w)


import resource, gc
mem = lambda t: print(t, "maxRSS GB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), flush=True)
for c_ in ["nwu", "tmax", "rcbf", "rcbv", "rmtt", "depth", "dcore", "w"]:
    V[c_] = V[c_].astype("float32")
RAW_R, RAW_C = V[V.region == 2].copy(), V[V.region == 1].copy()
# ============ K1a penumbra
Pn = prep(V[V.region == 0]); subs = Pn.subject_id.unique(); del V; gc.collect(); mem("loaded")
print("penumbra voxels", len(Pn), "patients", len(subs), flush=True)
# CV
S = Pn.groupby("subject_id", group_keys=False).apply(lambda g: g.sample(min(len(g), 10000), random_state=7)).reset_index(drop=True)
S["cw"] = S.w * S.subject_id.map(Pn.groupby("subject_id").size()) / S.groupby("subject_id").w.transform("size")  # rescale for the 10,000 subsample
del Pn; gc.collect(); mem("subsampled")
S["vw"] = S.cw / S.cw.mean()
X = dmatrix(PERF + " + nwu2", S, return_type="dataframe")
m = sm.GLM(S.inf.values, X, family=sm.families.Binomial(), var_weights=S.vw.values).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(S.subject_id)[0]})
add("K1a", "penumbral infarction OR per 2% NWU adjusted for splines of Tmax, rCBF, rCBV, rMTT, depth, distance to core", len(subs),
    np.exp(m.params["nwu2"]), *np.exp(m.conf_int().loc["nwu2"]).values, m.pvalues["nwu2"],
    "patient-clustered SEs; <= 10,000 voxels per patient (all 4.2M sampled voxels, earlier run: 1.022, 1.012-1.033, P = 2.3e-5)")
del X, m; gc.collect(); mem("clustered OR done")
# patient fixed effects version (fit on 3,000 voxels per patient for memory)
F3 = S.groupby("subject_id", group_keys=False).apply(lambda g: g.sample(min(len(g), 3000), random_state=11)).reset_index(drop=True)
F3["fw"] = F3.cw * F3.subject_id.map(S.groupby("subject_id").size()) / F3.groupby("subject_id").cw.transform("size")
F3["sid"] = pd.factorize(F3.subject_id)[0]; Xs = dmatrix(PERF + " + nwu2", F3, return_type="dataframe")
Xb = np.hstack([Xs.drop(columns="Intercept").values, np.eye(F3.sid.max() + 1)[F3.sid.values]]).astype(np.float64)
jn = list(Xs.drop(columns="Intercept").columns).index("nwu2"); del Xs; gc.collect(); mem("FE design")
yb, wb, gb = F3.inf.values.astype(float), (F3.fw / F3.fw.mean()).values, F3.sid.values
beta = np.zeros(Xb.shape[1])
for it in range(30):
    eta = np.clip(Xb @ beta, -30, 30); mu_ = 1 / (1 + np.exp(-eta)); W_ = wb * mu_ * (1 - mu_)
    H = (Xb * W_[:, None]).T @ Xb + 1e-8 * np.eye(Xb.shape[1]); g_ = Xb.T @ (wb * (yb - mu_)); step = np.linalg.pinv(H) @ g_; beta += step
    if np.max(np.abs(step)) < 1e-8:
        break
eta = np.clip(Xb @ beta, -30, 30); mu_ = 1 / (1 + np.exp(-eta)); U = Xb * (wb * (yb - mu_))[:, None]
Ug = np.zeros((gb.max() + 1, Xb.shape[1])); np.add.at(Ug, gb, U); Hi = np.linalg.pinv((Xb * (wb * mu_ * (1 - mu_))[:, None]).T @ Xb)
G_ = gb.max() + 1; V_ = Hi @ (Ug.T @ Ug) @ Hi * G_ / (G_ - 1); se_ = np.sqrt(V_[jn, jn]); b_ = beta[jn]
from scipy.stats import norm
class _R: pass
mf = _R(); mf.params = {"nwu2": b_}; mf.pvalues = {"nwu2": 2 * norm.sf(abs(b_ / se_))}
mf.conf_int = lambda: pd.DataFrame([[b_ - 1.96 * se_, b_ + 1.96 * se_]], index=["nwu2"])
del Xb, U, H; gc.collect()
add("K1a", "within-patient (patient fixed effects), same perfusion splines: OR per 2% NWU", len(subs), np.exp(mf.params["nwu2"]),
    *np.exp(mf.conf_int().loc["nwu2"]).values, mf.pvalues["nwu2"], "fit on <= 3,000 voxels per patient")
del F3, mf; gc.collect(); mem("fixed effects done")
fold = dict(zip(subs, rng.permutation(np.arange(len(subs)) % 10)))
S["fold"] = S.subject_id.map(fold); oof = {"perf": np.zeros(len(S)), "perf+water": np.zeros(len(S))}
for f in range(10):
    tr, te = S.fold != f, S.fold == f
    for nm, fm in [("perf", PERF), ("perf+water", PERF + " + cr(nwu, df=4)")]:
        Xtr = dmatrix(fm + " - 1", S[tr], return_type="dataframe"); Xte = build_design_matrices([Xtr.design_info], S[te], return_type="dataframe")[0]
        mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
        lr = LogisticRegression(C=1.0, max_iter=2000).fit((Xtr - mu) / sd, S.inf[tr], sample_weight=S.cw[tr] / S.cw[tr].mean())
        oof[nm][te.values] = lr.predict_proba((Xte - mu) / sd)[:, 1]
    mem(f"fold {f}")
y, w = S.inf.values, S.cw.values
a0, a1 = wauc(y, oof["perf"], w), wauc(y, oof["perf+water"], w)
idx = {s: np.where(S.subject_id.values == s)[0] for s in subs}; bd = []
for b in range(1000):
    ii = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))])
    bd.append(wauc(y[ii], oof["perf+water"][ii], w[ii]) - wauc(y[ii], oof["perf"][ii], w[ii]))
bd = np.array(bd)
add("K1a", "PRIMARY K1a: CV AUC gain from NCCT water over all four perfusion maps + geometry", len(subs), a1 - a0, *np.percentile(bd, [2.5, 97.5]),
    2 * min(np.mean(bd <= 0), np.mean(bd >= 0)), f"AUC perfusion+geometry {a0:.3f}; + water {a1:.3f}; 1000 patient bootstraps")
pK1a = rows[-1]["p"]
# per-patient AUC improvement (patients with both outcomes)
pp = []
for s in subs:
    i = idx[s]
    if 0 < y[i].mean() < 1:
        pp.append(wauc(y[i], oof["perf+water"][i], w[i]) - wauc(y[i], oof["perf"][i], w[i]))
pp = np.array(pp)
from scipy.stats import wilcoxon
add("K1a", "patients whose within-patient AUC improved with water", len(pp), int((pp > 0).sum()), len(pp), np.nan, wilcoxon(pp).pvalue, f"median within-patient change {np.median(pp):+.3f}")

# ============ K1b Tmax 4-6 s ring
R0 = prep(RAW_R); del RAW_R; gc.collect()
R = R0.groupby("subject_id", group_keys=False).apply(lambda g: g.sample(min(len(g), 10000), random_state=13)).reset_index(drop=True)
R["w"] = R.w * R.subject_id.map(R0.groupby("subject_id").size()) / R.groupby("subject_id").w.transform("size"); del R0; gc.collect()
rs = R.subject_id.unique(); R["vw"] = R.w / R.w.mean(); R["wl"] = (R.nwu >= 4).astype(int)
print("ring voxels", len(R), "patients", len(rs), flush=True)
for nm, fm in [("unadjusted", "nwu2"), ("adjusted for splines of Tmax and rCBF", "cr(tmax, df=4) + cr(lrcbf, df=4) + nwu2")]:
    Xr = dmatrix(fm, R, return_type="dataframe")
    mr = sm.GLM(R.inf.values, Xr, family=sm.families.Binomial(), var_weights=R.vw.values).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(R.subject_id)[0]})
    add("K1b", f"Tmax 4-6 s ring: infarction OR per 2% NWU, {nm}", len(rs), np.exp(mr.params["nwu2"]), *np.exp(mr.conf_int().loc["nwu2"]).values, mr.pvalues["nwu2"])
pK1b = rows[-1]["p"]
infw = R.w * R.inf
sh = (infw * R.wl).sum() / infw.sum(); vs = (R.w * R.wl).sum() / R.w.sum()
ridx = {s: np.where(R.subject_id.values == s)[0] for s in rs}; bs = []
for b in range(1000):
    ii = np.concatenate([ridx[s] for s in rng.choice(rs, len(rs))]); r_ = R.iloc[ii]; iw = r_.w * r_.inf
    bs.append((iw * r_.wl).sum() / iw.sum())
add("K1b", "share of ring infarction occurring in water-laden ring tissue (%)", len(rs), 100 * sh, *np.percentile(100 * np.array(bs), [2.5, 97.5]), np.nan,
    f"water-laden tissue is {100 * vs:.1f}% of the ring volume")
for g_, lab in [(1, "water-laden (NWU >= 4%)"), (0, "low-water (NWU < 4%)")]:
    r_ = R[R.wl == g_]; add("K1b", f"ring infarcted %, {lab}", r_.subject_id.nunique(), 100 * (r_.w * r_.inf).sum() / r_.w.sum(), np.nan, np.nan, np.nan)
# core region for reference
C = prep(RAW_C); add("K1ref", "CTP core voxels infarcted % (reference)", C.subject_id.nunique(), 100 * (C.w * C.inf).sum() / C.w.sum(), np.nan, np.nan, np.nan)
res = pd.DataFrame(rows); res.to_csv(os.path.join(OUTR, "paper2_expansion_K1.csv"), index=False)
np.savez_compressed(os.path.join(OUTL, "k1_oof.npz"), y=y, w=w, p0=oof["perf"], p1=oof["perf+water"], sid=S.subject_id.values)
print(res.round(4).to_string(index=False))
