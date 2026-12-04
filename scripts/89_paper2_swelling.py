"""Paper 2 N6 follow-up swelling (plan: results/paper2_fingerprint_plan.md, Addendum D + validity gate, 2026-12-02).
Gate passed (swelling index vs log final infarct Spearman rho 0.33, P = 0.0001). Tests: penumbral NWU -> swelling index
(primary), committed share -> swelling; eTICI 2c vs 3 -> swelling; swelling -> 3-month mRS beyond infarct volume.
Output: results/paper2_swelling.csv"""
import glob
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(PROJ, "kaggle", "isles_swell", "full", "c*", "sw_subject.csv"))]).drop_duplicates("subject_id")
D = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv")).merge(S[["subject_id"] + [c for c in S.columns if c.startswith("sw_")]], on="subject_id", how="left")
NW = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PROJ, "kaggle", "isles_im2", "full", "c*", "im2_nwu_cells.csv")))], ignore_index=True)
pen = NW[(NW.core == 0) & (NW.tmax_bin >= 2)].groupby(["subject_id", "nwu_bin"]).n_vox.sum().unstack(fill_value=0)
D = D.merge((pen[[4, 5]].sum(axis=1) / pen.sum(axis=1)).rename("committed_share").reset_index(), on="subject_id", how="left")
D["sw100"] = D.sw_index * 100; D["l_final"] = np.log1p(D.final_cov_ml); D["nwu2"] = D.im2_nwu_pen_med / 2; D["cs10"] = D.committed_share * 10
D["is2c"] = np.where(D.tici == "2c", 1, np.where(D.tici == "3", 0, np.nan)); D["l_core"] = np.log1p(D.core_ml)
rows = []


def add(analysis, n, est, lo, hi, p, note=""):
    rows.append({"analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})


r_, p_ = stats.spearmanr(np.log1p(D.dropna(subset=["sw_index"]).final_cov_ml), D.dropna(subset=["sw_index"]).sw_index)
add("validity gate: Spearman swelling index vs log final infarct", int(D.sw_index.notna().sum()), r_, np.nan, np.nan, p_, "gate: rho > 0.2 and P < 0.05")
for lab, f, x, adjnote in [("PRIMARY N6: swelling index (x100) per 2% penumbral NWU", "sw100 ~ nwu2 + l_final + age + nihss", "nwu2", "adj log final infarct, age, NIHSS"),
                           ("swelling index (x100) per 2% penumbral NWU, + log core, reperfusion", "sw100 ~ nwu2 + l_final + l_core + age + nihss + rp_other + rp_unk", "nwu2", ""),
                           ("swelling index (x100) per 10% committed share", "sw100 ~ cs10 + l_final + age + nihss", "cs10", "adj log final infarct, age, NIHSS"),
                           ("swelling index (x100), eTICI 2c vs 3", "sw100 ~ is2c + l_final + age + nihss", "is2c", "adj log final infarct, age, NIHSS"),
                           ("maximum midline shift (mm) per 2% penumbral NWU", "sw_shift_max_mm ~ nwu2 + l_final + age + nihss", "nwu2", "")]:
    q = D.dropna(subset=[c for c in ["sw100", "sw_shift_max_mm", x, "l_final", "age", "nihss"] if c in f or c == x])
    m = smf.ols(f, data=q).fit(cov_type="HC1")
    add(lab, int(m.nobs), m.params[x], *m.conf_int().loc[x].values, m.pvalues[x], adjnote)
q = D.dropna(subset=["sw100", "mrs90", "l_final", "age", "nihss"])
mo = OrderedModel(q.mrs90.astype(int).values, q[["sw100", "l_final", "age", "nihss"]].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=5000)
b, se = mo.params["sw100"], mo.bse["sw100"]
add("3-month mRS common OR per 0.01 swelling index, adjusted for log final infarct, age, NIHSS", len(q), np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), mo.pvalues["sw100"])
res = pd.DataFrame(rows)
res.to_csv(os.path.join(PROJ, "results", "paper2_swelling.csv"), index=False)
pd.set_option("display.width", 240); pd.set_option("display.max_colwidth", 100)
print(res.round(4).to_string(index=False))
