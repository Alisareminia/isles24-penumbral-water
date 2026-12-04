"""Paper 2 Addendum H, H7 (EXPLORATORY; plan + fix recorded before running): CT leakage from raw 4D CTP and penumbral fate.
Leakage contrast = (late 3-frame mean minus early 3-frame mean, 9x9 tissue mean) ipsilateral minus mirror, per 5 HU.
Gate: CTP-FOV skull Dice >= 0.7 in >= 80% of patients. Models: binomial GLM, patient-clustered, Tmax + rCBF bins,
<= 8,000 voxels per patient. Output: results/paper2_expansion_H7.csv"""
import glob, os, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(PROJ, "kaggle", "isles_h7", "full")
V = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(ROOT, "*", "h7_voxels.parquet")))], ignore_index=True)
S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT, "*", "h7_subject.csv")))], ignore_index=True).drop_duplicates("subject_id")
rows = []


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note}); print(rows[-1], flush=True)


ok = S.ctp_skull_dice_fov >= 0.7
add("H7", "CTP registration gate: FOV skull Dice >= 0.7", len(S), int(ok.sum()), len(S), np.nan, np.nan,
    f"{100 * ok.mean():.0f}% pass; median FOV skull Dice {S.ctp_skull_dice_fov.median():.2f}, head Dice {S.ctp_head_dice_fov.median():.3f}")
V = V[V.subject_id.isin(S.subject_id[ok])]
for c in ["nwu", "leak_d", "leak", "tmax", "rcbf"]:
    lo, hi = V[c].quantile([0.005, 0.995]); V[c] = V[c].clip(lo, hi)
n0 = V.groupby("subject_id").size()
V = V.groupby("subject_id", group_keys=False).apply(lambda g: g.sample(min(len(g), 8000), random_state=5)).reset_index(drop=True)
V["w"] = V.w * V.subject_id.map(n0) / V.groupby("subject_id").w.transform("size")
V["tb"] = pd.cut(V.tmax, [0, 8, 10, 14, 20, 1e9], labels=False); V["cb"] = pd.cut(V.rcbf, [-1, 0.5, 0.7, 0.9, 1.1, 1e9], labels=False)
V["lk5"] = V.leak_d / 5; V["nwu2"] = V.nwu / 2; V["ix"] = V.lk5 * V.nwu2


def cl(fm, terms):
    X = dmatrix(fm, V, return_type="dataframe")
    m = sm.GLM(V.inf.values, X, family=sm.families.Binomial(), var_weights=(V.w / V.w.mean()).values).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(V.subject_id)[0]})
    return {t: (np.exp(m.params[t]), *np.exp(m.conf_int().loc[t]).values, m.pvalues[t]) for t in terms}


n = V.subject_id.nunique()
o = cl("lk5 + C(tb) + C(cb)", ["lk5"]); add("H7", "leakage contrast (ipsi - mirror, per 5 HU), OR for penumbral infarction, Tmax/rCBF bins", n, *o["lk5"])
o = cl("lk5 + nwu2 + C(tb) + C(cb)", ["lk5", "nwu2"])
add("H7", "leakage per 5 HU, adjusted for water", n, *o["lk5"]); add("H7", "water per 2%, adjusted for leakage", n, *o["nwu2"])
o = cl("lk5 + nwu2 + ix + C(tb) + C(cb)", ["ix"]); add("H7", "leakage x water interaction, ratio of ORs", n, *o["ix"])
add("H7", "correlation of leakage contrast with NWU (voxels)", len(V), float(np.corrcoef(V.leak_d, V.nwu)[0, 1]), np.nan, np.nan, np.nan)
pd.DataFrame(rows).to_csv(os.path.join(PROJ, "results", "paper2_expansion_H7.csv"), index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
