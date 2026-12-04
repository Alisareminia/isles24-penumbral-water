"""Paper 2 Addendum K (plan written before running): robustness of the J1 swelling result. Runs on Kaggle; inputs = kernel K
chunks. Model as J1: binomial GLM, patient-clustered SEs, PERF splines + NWU per 2%, <= 5,000 voxels per patient."""
import gc, glob, os, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix

warnings.filterwarnings("ignore")
V = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("/kaggle/input/**/k_voxels.parquet", recursive=True))], ignore_index=True)
S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("/kaggle/input/**/k_subject.csv", recursive=True))], ignore_index=True).drop_duplicates("subject_id")
rows = []


def add(check, analysis, n, est, lo, hi, p, note=""):
    rows.append({"check": check, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note}); print(rows[-1], flush=True)


for c in ["nwu", "tmax", "rcbf", "rcbv", "rmtt", "depth", "dcore", "sw10", "sw15", "sw20", "sw15s"]:
    lo, hi = V[c].quantile([0.005, 0.995]); V[c] = V[c].clip(lo, hi).astype("float32")
V["lrcbf"] = np.log(V.rcbf.clip(lower=0.02)); V["lrcbv"] = np.log(V.rcbv.clip(lower=0.02)); V["nwu2"] = V.nwu / 2
for c in ["sw10", "sw15", "sw20", "sw15s"]:
    V[c + "_t"] = V[c] / 10
V = V.dropna(subset=["nwu", "tmax", "lrcbf", "lrcbv", "rmtt", "depth", "dcore", "inf"])
n0 = V.groupby("subject_id").size()
V = V.groupby("subject_id", group_keys=False).apply(lambda g: g.sample(min(len(g), 5000), random_state=13)).reset_index(drop=True)
V["w"] = V.w * V.subject_id.map(n0) / V.groupby("subject_id").w.transform("size"); gc.collect()
V = V.merge(S[["subject_id", "sym_dice", "csf_asym"]], on="subject_id", how="left")
print("voxels", len(V), "patients", V.subject_id.nunique(), flush=True)
PERF = "cr(tmax, df=4) + cr(lrcbf, df=4) + cr(lrcbv, df=4) + cr(rmtt, df=4) + cr(depth, df=4) + cr(dcore, df=4)"


def cl(df, fm, t):
    df = df.dropna(subset=[x for x in df.columns if x in fm.replace("(", " ").replace(")", " ").replace("+", " ").replace(",", " ").split()]).reset_index(drop=True)
    X = dmatrix(fm, df, return_type="dataframe")
    m = sm.GLM(df.inf.values, X, family=sm.families.Binomial(), var_weights=(df.w / df.w.mean()).values).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]})
    return df.subject_id.nunique(), np.exp(m.params[t]), *np.exp(m.conf_int().loc[t]).values, m.pvalues[t]


base = PERF + " + nwu2"
add("ref", "J1 replication: swelling 15 mm per +10 points, all voxels", *cl(V, base + " + sw15_t", "sw15_t"))
# K1 swelling without hypodensity
E = V[V.nwu < 2]; add("K1", "swelling 15 mm in voxels with NWU < 2% (swelling without hypodensity)", *cl(E, base + " + sw15_t", "sw15_t"), f"{100 * E.w.sum() / V.w.sum():.0f}% of volume")
E = V[V.nwu < 0]; add("K1", "swelling 15 mm in voxels with NWU < 0%", *cl(E, base + " + sw15_t", "sw15_t"))
# K2 rCBV
for lab, E in [("rCBV >= 1 (vasodilated/preserved)", V[V.rcbv >= 1]), ("rCBV < 1", V[V.rcbv < 1])]:
    add("K2", f"swelling 15 mm in voxels with {lab}", *cl(E, base + " + sw15_t", "sw15_t"), f"{100 * E.w.sum() / V.w.sum():.0f}% of volume")
V["hcbv"] = (V.rcbv >= 1).astype(float); V["ix"] = V.sw15_t * V.hcbv
add("K2", "swelling x rCBV >= 1 interaction, ratio of ORs", *cl(V, base + " + sw15_t + hcbv + ix", "ix"))
E = V[(V.nwu < 2) & (V.rcbv >= 1)]; add("K1+K2", "swelling in voxels with NWU < 2% AND rCBV >= 1 (classic reversible-swelling profile)", *cl(E, base + " + sw15_t", "sw15_t"))
# K3 sulcal-only, cortical voxels
E = V[V.depth < 10]; add("K3", "sulcal-only effacement (ventricles excluded), cortical voxels (depth < 10 mm)", *cl(E, base + " + sw15s_t", "sw15s_t"))
add("K3", "all-CSF effacement, cortical voxels (depth < 10 mm), for comparison", *cl(E, base + " + sw15_t", "sw15_t"))
# K4 windows
add("K4", "window 10 mm", *cl(V, base + " + sw10_t", "sw10_t")); add("K4", "window 20 mm", *cl(V, base + " + sw20_t", "sw20_t"))
# K5 midline symmetry
ok = V.sym_dice >= 0.90; add("K5", "exclude patients with midline symmetry Dice < 0.90", *cl(V[ok], base + " + sw15_t", "sw15_t"),
                             f"{int((S.sym_dice < 0.90).sum())} patients excluded; median symmetry Dice {S.sym_dice.median():.3f}")
# K6 atrophy asymmetry
add("K6", "adjusted for global CSF asymmetry outside the hypoperfusion (patient level)", *cl(V, base + " + sw15_t + csf_asym", "sw15_t"),
    f"median global CSF asymmetry {S.csf_asym.median():.2f} points")
add("K6", "global CSF asymmetry itself (per 1 point)", *cl(V, base + " + sw15_t + csf_asym", "csf_asym"))
pd.DataFrame(rows).to_csv("/kaggle/working/paper2_expansion_K_swelling.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
