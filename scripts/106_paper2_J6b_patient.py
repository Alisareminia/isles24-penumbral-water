"""Paper 2 Addendum J6b (pre-registered before full-run results): patient-level one-scan water. CTP-baseline water-laden
share (penumbral voxels with NWU_CTP >= 4%, voxel-weighted, per 10%) -> 3-month mRS (proportional odds; adjusted for age,
NIHSS, log core, log penumbra, reperfusion category), vs the NCCT share from the same voxels; LOPO ordinal C base vs base +
share. CIs from 1,000 patient bootstraps. Output: results/paper2_expansion_J6b.csv"""
import glob, os, sys, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from po_fast import po_nll

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(PROJ, "kaggle", "isles_j", "full")
V = pd.concat([pd.read_parquet(f, columns=["subject_id", "w", "nwu", "nwu_ctp"]) for f in sorted(glob.glob(os.path.join(ROOT, "*", "j_voxels.parquet")))], ignore_index=True)
S_ = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT, "*", "j_subject.csv")))], ignore_index=True).drop_duplicates("subject_id")
V = V[V.subject_id.isin(S_.subject_id[S_.ctp_skull_dice_fov >= 0.7])].dropna(subset=["nwu", "nwu_ctp"])
sh = V.assign(c=(V.nwu_ctp >= 4) * V.w, n=(V.nwu >= 4) * V.w).groupby("subject_id")[["c", "n", "w"]].sum()
sh = pd.DataFrame({"ctp10": 10 * sh.c / sh.w, "ncct10": 10 * sh.n / sh.w}).reset_index()
D = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv")).merge(sh, on="subject_id")
D["l_pen"] = np.log1p(D.pen_ml); D["l_core"] = np.log1p(D.core_ml)
D["rp2c"] = (D.tici == "2c").astype(float); D["rpo"] = (~D.tici.isin(["2c", "3"])).astype(float)
M = D.dropna(subset=["mrs90", "age", "nihss", "l_core", "l_pen", "ctp10", "ncct10"]).reset_index(drop=True); y = M.mrs90.astype(int).values; K_ = 7
BASE = ["age", "nihss", "l_core", "l_pen", "rp2c", "rpo"]; rng = np.random.default_rng(2026); rows = []


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note}); print(rows[-1], flush=True)


def po(X, yy):
    P_ = X.shape[1]; cum = np.clip(np.array([(yy <= j).mean() for j in range(K_ - 1)]), 1e-3, 1 - 1e-3); t0 = np.log(cum / (1 - cum))
    st = np.r_[np.zeros(P_), t0[0], np.log(np.clip(np.diff(t0), 1e-3, None))]
    return minimize(lambda p: po_nll(p, X, yy, K_), st, jac=True, method="L-BFGS-B").x[:P_]


def beta(df, var):
    X = df[[var] + BASE].values; mu, sd = X.mean(0), X.std(0); sd[sd == 0] = 1
    return po((X - mu) / sd, df.mrs90.astype(int).values)[0] / sd[0]


def cidx(lp, yy):
    num = den = 0.0
    for i in range(len(yy)):
        d_ = yy[i] - yy[i + 1:]; m_ = d_ != 0
        if m_.any():
            s_ = np.sign(lp[i] - lp[i + 1:][m_]) * np.sign(d_[m_]); num += (s_ > 0).sum() + 0.5 * (s_ == 0).sum(); den += m_.sum()
    return num / den


add("J6b", "agreement of patient water-laden share, CTP vs NCCT (Pearson r)", len(M), float(np.corrcoef(M.ctp10, M.ncct10)[0, 1]), np.nan, np.nan, np.nan,
    f"median share CTP {10 * M.ctp10.median():.0f}%, NCCT {10 * M.ncct10.median():.0f}%")
for var, lab in [("ctp10", "CTP-baseline"), ("ncct10", "NCCT")]:
    b = beta(M, var); bs = []
    for _ in range(1000):
        try:
            bs.append(beta(M.iloc[rng.integers(0, len(M), len(M))], var))
        except Exception:
            pass
    bs = np.array(bs)
    add("J6b", f"3-month mRS common OR per 10% {lab} water-laden penumbra (adjusted)", len(M), np.exp(b), *np.exp(np.percentile(bs, [2.5, 97.5])), 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))
lp = {}
for k, cols in [("base", BASE), ("ctp", BASE + ["ctp10"]), ("ncct", BASE + ["ncct10"])]:
    X = M[cols].values; o = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.ones(len(y), bool); tr[i] = False; mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd == 0] = 1
        o[i] = ((X[i] - mu) / sd) @ po((X[tr] - mu) / sd, y[tr])
    lp[k] = o
for k in ["ctp", "ncct"]:
    d0 = cidx(lp[k], y) - cidx(lp["base"], y); ds = []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y)); ds.append(cidx(lp[k][i], y[i]) - cidx(lp["base"][i], y[i]))
    ds = np.array(ds)
    add("J6b", f"LOPO ordinal C gain, base + {k.upper()} water share vs base", len(y), d0, *np.percentile(ds, [2.5, 97.5]), 2 * min(np.mean(ds <= 0), np.mean(ds >= 0)),
        f"C base {cidx(lp['base'], y):.3f}; with share {cidx(lp[k], y):.3f}")
pd.DataFrame(rows).to_csv(os.path.join(PROJ, "results", "paper2_expansion_J6b.csv"), index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
