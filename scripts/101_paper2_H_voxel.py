"""Paper 2 Addendum H voxel analyses (plan written before running): H2 CTA filling, H3 neighbourhood water, H4 grey vs white.
Input: K3 voxel samples (penumbra, <= 15,000 per patient) + K3 subject table (CTA QC). Runs on Kaggle (kernel sources = K3
chunks) or locally. Models fit on <= 8,000 voxels per patient (memory), weights rescaled. Output: paper2_expansion_H_voxel.csv"""
import gc, glob, os, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix, build_design_matrices
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ONK = os.path.exists("/kaggle/input")
PROJ = "/kaggle/working" if ONK else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = "/kaggle/input" if ONK else os.path.join(PROJ, "kaggle", "isles_k3", "full")
OUTR = PROJ if ONK else os.path.join(PROJ, "results")
V = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(ROOT, "**", "k3_voxels.parquet"), recursive=True))], ignore_index=True)
S_ = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT, "**", "k3_subject.csv"), recursive=True))], ignore_index=True).drop_duplicates("subject_id")
rng = np.random.default_rng(2026); rows = []


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note}); print(rows[-1], flush=True)


for c in ["nwu", "tmax", "rcbf", "rcbv", "rmtt", "depth", "dcore", "nbw", "fill", "filld"]:
    lo, hi = V[c].quantile([0.005, 0.995]); V[c] = V[c].clip(lo, hi).astype("float32")
V["lrcbf"] = np.log(V.rcbf.clip(lower=0.02)); V["lrcbv"] = np.log(V.rcbv.clip(lower=0.02)); V["nwu2"] = V.nwu / 2; V["nbw2"] = V.nbw / 2
V["tb"] = pd.cut(V.tmax, [0, 8, 10, 14, 20, 1e9], labels=False); V["cb"] = pd.cut(V.rcbf, [-1, 0.5, 0.7, 0.9, 1.1, 1e9], labels=False)
V = V.dropna(subset=["nwu", "tmax", "lrcbf", "lrcbv", "rmtt", "depth", "dcore", "inf"])
n0 = V.groupby("subject_id").size()
V = V.groupby("subject_id", group_keys=False).apply(lambda g: g.sample(min(len(g), 8000), random_state=3)).reset_index(drop=True)
V["w"] = V.w * V.subject_id.map(n0) / V.groupby("subject_id").w.transform("size"); V["vw"] = V.w / V.w.mean(); gc.collect()
print("voxels", len(V), "patients", V.subject_id.nunique(), flush=True)


def cl(df, formula, term):
    X = dmatrix(formula, df, return_type="dataframe")
    m = sm.GLM(df.inf.values, X, family=sm.families.Binomial(), var_weights=(df.w / df.w.mean()).values).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]})
    out = {t: (np.exp(m.params[t]), *np.exp(m.conf_int().loc[t]).values, m.pvalues[t]) for t in ([term] if isinstance(term, str) else term)}
    return m, out


BINS = "C(tb) + C(cb)"
# ===== H2 CTA filling
gate = S_.cta_dice >= 0.75 if "cta_dice" in S_ else pd.Series(False, index=S_.index)
npass, ntot = int(gate.sum()), int(S_.subject_id.isin(V.subject_id).sum())
add("H2", "CTA registration gate: patients with skull Dice >= 0.75", ntot, npass, ntot, np.nan, np.nan, f"{100 * npass / max(ntot, 1):.0f}% pass (gate >= 80%)")
if npass >= 0.8 * ntot:
    H = V[V.subject_id.isin(S_.subject_id[gate]) & np.isfinite(V.fill)].copy()
    H["f10"] = (H.fill - H.fill.median()) * 10; H["ix"] = H.nwu2 * H.f10
    _, o = cl(H, f"nwu2 + f10 + ix + {BINS}", ["ix", "f10", "nwu2"])
    add("H2", "PRIMARY H2: water (per 2%) x CTA filling (per 0.1 ipsi/mirror) interaction, ratio of ORs", H.subject_id.nunique(), *o["ix"], f"{len(H)} voxels")
    add("H2", "CTA filling, OR per +0.1 (at median filling, NWU 0)", H.subject_id.nunique(), *o["f10"])
    _, o2 = cl(H, f"nwu2 + f10 + {BINS}", ["nwu2", "f10"])
    add("H2", "water OR per 2% adjusted for CTA filling + Tmax/rCBF bins", H.subject_id.nunique(), *o2["nwu2"])
    add("H2", "CTA filling OR per +0.1 adjusted for water + Tmax/rCBF bins", H.subject_id.nunique(), *o2["f10"])
    q = H.f10.quantile([1 / 3, 2 / 3]).values; H["ft"] = np.digitize(H.f10, q)
    for t_, lab in enumerate(["poor", "middle", "good"]):
        _, o3 = cl(H[H.ft == t_], f"nwu2 + {BINS}", "nwu2"); add("H2", f"water OR per 2% within {lab} CTA filling tertile", H[H.ft == t_].subject_id.nunique(), *o3["nwu2"])
    del H; gc.collect()
else:
    add("H2", "H2 not run: CTA gate failed", ntot, np.nan, np.nan, np.nan, np.nan)

# ===== H3 neighbourhood water
PERF = "cr(tmax, df=4) + cr(lrcbf, df=4) + cr(lrcbv, df=4) + cr(rmtt, df=4) + cr(depth, df=4) + cr(dcore, df=4)"
N3 = V.dropna(subset=["nbw"]).reset_index(drop=True)
_, o = cl(N3, PERF + " + nwu2 + nbw2", ["nbw2", "nwu2"])
add("H3", "PRIMARY H3: neighbourhood water (10-20 mm annulus, per 2%) beyond own NWU + all perfusion splines", N3.subject_id.nunique(), *o["nbw2"])
add("H3", "own NWU per 2% in the same model", N3.subject_id.nunique(), *o["nwu2"])
subs = N3.subject_id.unique(); fold = dict(zip(subs, rng.permutation(np.arange(len(subs)) % 10))); N3["fold"] = N3.subject_id.map(fold)
oof = {k: np.zeros(len(N3)) for k in ["own", "own+nbhd"]}
for f in range(10):
    tr, te = N3.fold != f, N3.fold == f
    for nm, fm in [("own", PERF + " + cr(nwu, df=4)"), ("own+nbhd", PERF + " + cr(nwu, df=4) + cr(nbw, df=4)")]:
        Xtr = dmatrix(fm + " - 1", N3[tr], return_type="dataframe"); Xte = build_design_matrices([Xtr.design_info], N3[te], return_type="dataframe")[0]
        mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
        lr = LogisticRegression(C=1.0, max_iter=2000).fit((Xtr - mu) / sd, N3.inf[tr], sample_weight=N3.w[tr] / N3.w[tr].mean())
        oof[nm][te.values] = lr.predict_proba((Xte - mu) / sd)[:, 1]
    print("H3 fold", f, flush=True)
y, w = N3.inf.values, N3.w.values; a0, a1 = roc_auc_score(y, oof["own"], sample_weight=w), roc_auc_score(y, oof["own+nbhd"], sample_weight=w)
idx = {s: np.where(N3.subject_id.values == s)[0] for s in subs}; bd = []
for _ in range(1000):
    ii = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))])
    bd.append(roc_auc_score(y[ii], oof["own+nbhd"][ii], sample_weight=w[ii]) - roc_auc_score(y[ii], oof["own"][ii], sample_weight=w[ii]))
bd = np.array(bd)
add("H3", "CV AUC gain from neighbourhood water over own water + perfusion", len(subs), a1 - a0, *np.percentile(bd, [2.5, 97.5]), 2 * min(np.mean(bd <= 0), np.mean(bd >= 0)), f"AUC {a0:.3f} -> {a1:.3f}")
del N3, oof; gc.collect()

# ===== H4 grey vs white
V["ix"] = V.nwu2 * V.gm
_, o = cl(V, f"nwu2 + gm + ix + {BINS}", ["ix", "gm"])
add("H4", "PRIMARY H4: water (per 2%) x grey matter interaction, ratio of ORs (GM vs WM)", V.subject_id.nunique(), *o["ix"])
add("H4", "grey vs white matter penumbra, OR for infarction (at NWU 0)", V.subject_id.nunique(), *o["gm"])
for g_, lab in [(0, "white matter"), (1, "grey matter")]:
    _, o4 = cl(V[V.gm == g_], f"nwu2 + {BINS}", "nwu2"); add("H4", f"water OR per 2% in {lab} penumbra", V[V.gm == g_].subject_id.nunique(), *o4["nwu2"],
                                                         f"infarcted {100 * (V.w * V.inf)[V.gm == g_].sum() / V.w[V.gm == g_].sum():.1f}%")
pd.DataFrame(rows).to_csv(os.path.join(OUTR, "paper2_expansion_H_voxel.csv"), index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
