"""Paper 2 Addendum L (CSF threshold 10/20 HU; plan written before running), adapted from Addendum K (plan written before running): robustness of the J1 swelling result. Runs on Kaggle; inputs = kernel K
chunks. Model as J1: binomial GLM, patient-clustered SEs, PERF splines + NWU per 2%, <= 5,000 voxels per patient."""
import gc, glob, os, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix

warnings.filterwarnings("ignore")
V = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("/kaggle/input/**/l_voxels.parquet", recursive=True))], ignore_index=True)
S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("/kaggle/input/**/l_subject.csv", recursive=True))], ignore_index=True).drop_duplicates("subject_id")
rows = []


def add(check, analysis, n, est, lo, hi, p, note=""):
    rows.append({"check": check, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note}); print(rows[-1], flush=True)


for c in ["nwu", "tmax", "rcbf", "rcbv", "rmtt", "depth", "dcore", "sw10", "sw15", "sw20", "sw15s", "sw15_h10", "sw15_h20", "sw15s_h10", "sw15s_h20"]:
    lo, hi = V[c].quantile([0.005, 0.995]); V[c] = V[c].clip(lo, hi).astype("float32")
V["lrcbf"] = np.log(V.rcbf.clip(lower=0.02)); V["lrcbv"] = np.log(V.rcbv.clip(lower=0.02)); V["nwu2"] = V.nwu / 2
for c in ["sw15", "sw15s", "sw15_h10", "sw15_h20", "sw15s_h10", "sw15s_h20"]:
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
for h in ["h10", "h20"]:
    r_ = float(np.corrcoef(V["sw15_" + h], V.sw15)[0, 1])
    add("L1", f"swelling 15 mm, CSF < {h[1:]} HU, all penumbral voxels (ROBUSTNESS TEST)", *cl(V, base + f" + sw15_{h}_t", f"sw15_{h}_t"),
        f"r with 15 HU score {r_:.3f}; median brain CSF share {100 * S['csf_share_' + h].median():.1f}%")
add("ref", "replication at CSF < 15 HU, all penumbral voxels", *cl(V, base + " + sw15_t", "sw15_t"), f"median brain CSF share {100 * S.csf_share_h15.median():.1f}%")
E = V[V.depth < 10]
for h in ["h10", "h20"]:
    add("L2", f"sulcal-only swelling, CSF < {h[1:]} HU, cortical voxels (depth < 10 mm)", *cl(E, base + f" + sw15s_{h}_t", f"sw15s_{h}_t"))
add("ref", "sulcal-only swelling at CSF < 15 HU, cortical voxels (K3 replication)", *cl(E, base + " + sw15s_t", "sw15s_t"))
pd.DataFrame(rows).to_csv("/kaggle/working/paper2_expansion_L_csf_threshold.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
