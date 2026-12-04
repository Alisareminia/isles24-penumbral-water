"""Paper 2 Addendum J, J1 (focal swelling), J2 (grey-white differentiation loss), J5 (full NCCT early-sign profile) and J6
(one-scan water from the CTP baseline); plan written before running. Input: kernel J voxel samples (penumbra) + subject table.
Models: binomial GLM, patient-clustered SEs, <= 5,000 voxels per patient (memory) (weights rescaled); CV = patient-grouped 10-fold,
seed 2026, logistic on standardised spline bases, 1,000 patient bootstraps. Output: paper2_expansion_J_kernel.csv"""
import gc, glob, os, resource, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix, build_design_matrices
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ONK = os.path.exists("/kaggle/input")
PROJ = "/kaggle/working" if ONK else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = "/kaggle/input" if ONK else os.path.join(PROJ, "kaggle", "isles_j", "full")
OUTR = PROJ if ONK else os.path.join(PROJ, "results")
V = pd.concat([pd.read_parquet(f).astype({"w": "float32"}) for f in sorted(glob.glob(os.path.join(ROOT, "**", "j_voxels.parquet"), recursive=True))], ignore_index=True)
S_ = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT, "**", "j_subject.csv"), recursive=True))], ignore_index=True).drop_duplicates("subject_id")
rng = np.random.default_rng(2026); rows = []


def add(idea, analysis, n, est, lo, hi, p, note=""):
    print("maxrss GB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, flush=True)
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note}); print(rows[-1], flush=True)


for c in ["nwu", "tmax", "rcbf", "rcbv", "rmtt", "depth", "dcore", "swell", "gwd", "nwu_ctp"]:
    lo, hi = V[c].quantile([0.005, 0.995]); V[c] = V[c].clip(lo, hi).astype("float32")
V["lrcbf"] = np.log(V.rcbf.clip(lower=0.02)); V["lrcbv"] = np.log(V.rcbv.clip(lower=0.02)); V["nwu2"] = V.nwu / 2
V["sw10"] = V.swell / 10; V["gw10"] = V.gwd / 10; V["nwuc2"] = V.nwu_ctp / 2
V = V.dropna(subset=["nwu", "tmax", "lrcbf", "lrcbv", "rmtt", "depth", "dcore", "inf"])
n0 = V.groupby("subject_id").size()
V = V.groupby("subject_id", group_keys=False).apply(lambda g: g.sample(min(len(g), 5000), random_state=13)).reset_index(drop=True)
V["w"] = V.w * V.subject_id.map(n0) / V.groupby("subject_id").w.transform("size"); gc.collect()
print("voxels", len(V), "patients", V.subject_id.nunique(), flush=True)
PERF = "cr(tmax, df=4) + cr(lrcbf, df=4) + cr(lrcbv, df=4) + cr(rmtt, df=4) + cr(depth, df=4) + cr(dcore, df=4)"


def cl(df, formula, terms):
    X = dmatrix(formula, df, return_type="dataframe")
    m = sm.GLM(df.inf.values, X, family=sm.families.Binomial(), var_weights=(df.w / df.w.mean()).values).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]})
    return {t: (np.exp(m.params[t]), *np.exp(m.conf_int().loc[t]).values, m.pvalues[t]) for t in terms}


def cv_gain(df, f0, f1, label, idea, prim=False):
    subs = df.subject_id.unique(); fold = dict(zip(subs, rng.permutation(np.arange(len(subs)) % 10))); fo = df.subject_id.map(fold).values
    oof = {0: np.zeros(len(df)), 1: np.zeros(len(df))}
    for f in range(10):
        tr, te = fo != f, fo == f
        for k, fm in [(0, f0), (1, f1)]:
            Xtr = dmatrix(fm + " - 1", df[tr], return_type="dataframe"); Xte = build_design_matrices([Xtr.design_info], df[te], return_type="dataframe")[0]
            mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
            lr = LogisticRegression(C=1.0, max_iter=2000).fit((Xtr - mu) / sd, df.inf[tr], sample_weight=df.w[tr] / df.w[tr].mean())
            oof[k][te] = lr.predict_proba((Xte - mu) / sd)[:, 1]
    y, w = df.inf.values, df.w.values; a0, a1 = roc_auc_score(y, oof[0], sample_weight=w), roc_auc_score(y, oof[1], sample_weight=w)
    idx = {s: np.where(df.subject_id.values == s)[0] for s in subs}; bd = []
    for _ in range(1000):
        ii = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))])
        bd.append(roc_auc_score(y[ii], oof[1][ii], sample_weight=w[ii]) - roc_auc_score(y[ii], oof[0][ii], sample_weight=w[ii]))
    bd = np.array(bd)
    add(idea, ("PRIMARY " + idea + ": " if prim else "") + label, len(subs), a1 - a0, *np.percentile(bd, [2.5, 97.5]), 2 * min(np.mean(bd <= 0), np.mean(bd >= 0)), f"AUC {a0:.3f} -> {a1:.3f}")
    return oof


# ===== J1 focal swelling
D = V.dropna(subset=["swell"]).reset_index(drop=True)
o = cl(D, PERF + " + nwu2 + sw10", ["sw10", "nwu2"])
add("J1", "PRIMARY J1: focal swelling (CSF effacement, per +10 points) beyond NWU + splines of 4 perfusion maps, depth, distance to core", D.subject_id.nunique(), *o["sw10"],
    f"median swelling {D.swell.median():.1f} points; r with NWU {np.corrcoef(D.swell, D.nwu)[0, 1]:.2f}")
add("J1", "NWU per 2% in the same model", D.subject_id.nunique(), *o["nwu2"])
o = cl(D, PERF + " + sw10", ["sw10"]); add("J1", "swelling per +10 points without NWU (perfusion splines only)", D.subject_id.nunique(), *o["sw10"])
D["ix"] = D.sw10 * D.nwu2; o = cl(D, PERF + " + nwu2 + sw10 + ix", ["ix"]); add("J1", "swelling x NWU interaction, ratio of ORs", D.subject_id.nunique(), *o["ix"])
del D; gc.collect()
# ===== J2 grey-white differentiation loss
D = V.dropna(subset=["gwd"]).reset_index(drop=True)
o = cl(D, PERF + " + nwu2 + gw10", ["gw10", "nwu2"])
add("J2", "PRIMARY J2: loss of grey-white differentiation (per +10% local-contrast loss) beyond NWU + splines", D.subject_id.nunique(), *o["gw10"],
    f"median {D.gwd.median():.1f}%; r with NWU {np.corrcoef(D.gwd, D.nwu)[0, 1]:.2f}")
add("J2", "NWU per 2% in the same model", D.subject_id.nunique(), *o["nwu2"])
o = cl(D, PERF + " + gw10", ["gw10"]); add("J2", "grey-white loss per +10% without NWU", D.subject_id.nunique(), *o["gw10"])
del D; gc.collect()
# ===== J5 full NCCT early-sign profile
D = V.dropna(subset=["swell", "gwd"]).reset_index(drop=True)
cv_gain(D, PERF + " + cr(nwu, df=4)", PERF + " + cr(nwu, df=4) + cr(swell, df=4) + cr(gwd, df=4)", "CV AUC gain of swelling + grey-white loss over perfusion + NWU", "J5", prim=True)
del D; gc.collect()
# ===== J6 one-scan water from the CTP baseline
ok = S_.subject_id[S_.ctp_skull_dice_fov >= 0.7] if "ctp_skull_dice_fov" in S_ else pd.Series([], dtype=object)
add("J6", "CTP registration gate: FOV skull Dice >= 0.7", len(S_), len(ok), len(S_), np.nan, np.nan,
    f"{100 * len(ok) / max(len(S_), 1):.0f}% pass; median baseline frames {S_.get('ctp_base_frames', pd.Series([np.nan])).median()}")
D = V[V.subject_id.isin(ok)].dropna(subset=["nwu_ctp"]).reset_index(drop=True)
o = cl(D, PERF + " + nwuc2", ["nwuc2"])
add("J6", "PRIMARY J6: CTP-baseline NWU, OR per 2% + splines of 4 perfusion maps, depth, distance to core", D.subject_id.nunique(), *o["nwuc2"], f"{len(D)} voxels")
o = cl(D, PERF + " + nwu2", ["nwu2"]); add("J6", "NCCT NWU per 2%, same patients and voxels", D.subject_id.nunique(), *o["nwu2"])
o = cl(D, PERF + " + nwu2 + nwuc2", ["nwuc2", "nwu2"])
add("J6", "CTP-baseline NWU adjusted for NCCT NWU", D.subject_id.nunique(), *o["nwuc2"]); add("J6", "NCCT NWU adjusted for CTP-baseline NWU", D.subject_id.nunique(), *o["nwu2"])
add("J6", "voxel agreement CTP vs NCCT NWU, Pearson r", len(D), float(np.corrcoef(D.nwu_ctp, D.nwu)[0, 1]), np.nan, np.nan, np.nan)
pm = D.groupby("subject_id")[["nwu", "nwu_ctp"]].median(); dd = pm.nwu_ctp - pm.nwu
add("J6", "patient median penumbral NWU, CTP vs NCCT: Pearson r", len(pm), float(np.corrcoef(pm.nwu, pm.nwu_ctp)[0, 1]), np.nan, np.nan, np.nan,
    f"Bland-Altman bias {dd.mean():.2f}%, limits {dd.mean() - 1.96 * dd.std():.2f} to {dd.mean() + 1.96 * dd.std():.2f}")
cv_gain(D, PERF, PERF + " + cr(nwu_ctp, df=4)", "CV AUC gain of CTP-baseline NWU over perfusion", "J6")
cv_gain(D, PERF, PERF + " + cr(nwu, df=4)", "CV AUC gain of NCCT NWU over perfusion (same voxels)", "J6")
cv_gain(D, PERF + " + cr(nwu_ctp, df=4)", PERF + " + cr(nwu, df=4)", "CV AUC: NCCT NWU minus CTP-baseline NWU (each with perfusion)", "J6")
pd.DataFrame(rows).to_csv(os.path.join(OUTR, "paper2_expansion_J_kernel.csv"), index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
