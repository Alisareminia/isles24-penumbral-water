"""Paper 2: I4 ghost core (pre-specified, Addendum C) and robustness of I2 penumbral NWU (added 2026-12-02 after seeing I2).
I4: within CTP core voxels, infarction OR per 2% NWU (adjusted for Tmax, rCBF bins and patient factors, patient-clustered);
    patient level: share of core not infarcted ('ghost core') vs median core NWU (Spearman).
I2 robustness: (a) patient-level mRS model also adjusted for log core volume and penumbra volume; (b) + log final infarct
(does NWU act through tissue loss?); (c) mRS restricted to eTICI 2c-3; (d) voxel model restricted to rCBF >= 0.5 (far from
core-like flow); (e) NWU dose-response by bin with patient fixed effects; (f) penumbral NWU as a dichotomy (>= 4%) for
clinical reading. Output: results/paper2_nwu_ghostcore.csv"""
import glob
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NW = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PROJ, "kaggle", "isles_im2", "full", "c*", "im2_nwu_cells.csv")))], ignore_index=True)
D = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv"))
NMID = {0: -4, 1: -1, 2: 1, 3: 3, 4: 6, 5: 10}
rows = []


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})


Z = D[["subject_id", "age", "nihss", "l_hyp", "rp_other", "rp_unk"]].copy()
for c in ["age", "nihss", "l_hyp"]:
    Z[c] = (Z[c] - Z[c].mean()) / Z[c].std()


def cells(core_flag, extra=None):
    x = NW[(NW.core == core_flag) & (NW.tmax_bin >= 2)]
    if extra is not None:
        x = x[extra(x)]
    a = x.groupby(["subject_id", "nwu_bin", "tmax_bin", "rcbf_bin"], as_index=False).agg(n=("n_vox", "sum"), k=("n_inf", "sum")).merge(Z, on="subject_id")
    a["nwu2"] = a.nwu_bin.map(NMID) / 2
    dm = pd.get_dummies(a[["tmax_bin", "rcbf_bin"]].astype(str), drop_first=True).astype(float)
    return pd.concat([a, dm], axis=1), list(dm.columns)


def vglm(df, terms):
    df = df.dropna(subset=terms); X = sm.add_constant(df[terms].astype(float)); y = np.column_stack([df.k.values, (df.n - df.k).values])
    return sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]}), df.subject_id.nunique()


ADJ = ["age", "nihss", "l_hyp", "rp_other", "rp_unk"]
# ---------------- I4 ghost core
C, TC = cells(1)
m, n = vglm(C, ["nwu2"] + TC + ADJ)
add("I4", "PRIMARY I4: CTP-core voxel infarction OR per 2% NWU (adjusted)", n, np.exp(m.params["nwu2"]), *np.exp(m.conf_int().loc["nwu2"]).values, m.pvalues["nwu2"])
for b_ in sorted(NMID):
    s = C[C.nwu_bin == b_]
    if s.n.sum() > 0:
        add("I4", f"descriptive: CTP-core voxels infarcted %, NWU bin {NMID[b_]}%", s.subject_id.nunique(), 100 * s.k.sum() / s.n.sum(), np.nan, np.nan, np.nan, f"{s.n.sum()} voxels")
g = D[(D.core_cov_ml > 1)].copy(); g["ghost_frac"] = 1 - (g.final_in_core_ml / g.core_ml).clip(0, 1)
t = g[["ghost_frac", "im2_nwu_core_med"]].dropna(); r_, p_ = stats.spearmanr(t.ghost_frac, t.im2_nwu_core_med)
add("I4", "patient level: Spearman ghost-core share vs median core NWU (core > 1 mL)", len(t), r_, np.nan, np.nan, p_, f"median ghost-core share {t.ghost_frac.median():.2f}")

# ---------------- I2 robustness
D["nwu_pen2"] = D.im2_nwu_pen_med / 2; D["l_core"] = np.log1p(D.core_ml); D["l_pen"] = np.log1p(D.pen_ml); D["l_final"] = np.log1p(D.final_cov_ml)


def ordm(df, x, adj):
    df = df.dropna(subset=x + adj + ["mrs90"])
    m = OrderedModel(df.mrs90.astype(int).values, df[x + adj].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=5000)
    b, se = m.params[x[0]], m.bse[x[0]]
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), m.pvalues[x[0]], len(df)


base = ["age", "nihss", "l_hyp", "rp_other", "rp_unk"]
for lab, adj, df in [("+ log core + log penumbra", base + ["l_core", "l_pen"], D),
                     ("+ log core + log penumbra + log final infarct (mediation check)", base + ["l_core", "l_pen", "l_final"], D),
                     ("eTICI 2c-3 only, + log core", ["age", "nihss", "l_hyp", "l_core"], D[D.reperf == "2c3"]),
                     ("reperfusion unknown only, + log core", ["age", "nihss", "l_hyp", "l_core"], D[D.reperf == "unknown"])]:
    e, lo, hi, p, n = ordm(df, ["nwu_pen2"], adj)
    add("I2-rob", f"3-month mRS common OR per 2% penumbral NWU, {lab}", n, e, lo, hi, p)
D["nwu_hi"] = (D.im2_nwu_pen_med >= 4).astype(float).where(D.im2_nwu_pen_med.notna())
e, lo, hi, p, n = ordm(D, ["nwu_hi"], base + ["l_core", "l_pen"])
add("I2-rob", "3-month mRS common OR, penumbral NWU >= 4% vs < 4% (+ core, penumbra)", n, e, lo, hi, p, f"{int(D.nwu_hi.sum())} patients >= 4%")
for g_, lab in [(1, ">= 4%"), (0, "< 4%")]:
    s = D[D.nwu_hi == g_]
    add("I2-rob", f"descriptive: 3-month mRS 0-2 %, penumbral NWU {lab}", int(s.mrs90.notna().sum()), 100 * (s.mrs90 <= 2).mean(), np.nan, np.nan, np.nan,
        f"median penumbra lost {s.pen_lost_cov_ml.median():.1f} mL")
P, TC = cells(0, lambda x: x.rcbf_bin >= 2)
m, n = vglm(P, ["nwu2"] + TC + ADJ)
add("I2-rob", "voxel OR per 2% NWU, penumbra with rCBF >= 0.50 only", n, np.exp(m.params["nwu2"]), *np.exp(m.conf_int().loc["nwu2"]).values, m.pvalues["nwu2"])
P, TC = cells(0)
fe = pd.get_dummies(P.subject_id, drop_first=True).astype(float); fe.columns = [f"fe{i}" for i in range(fe.shape[1])]
Pf = pd.concat([P.reset_index(drop=True), fe.reset_index(drop=True)], axis=1)
nb = pd.get_dummies(Pf.nwu_bin.astype(str), prefix="nb").astype(float).drop(columns="nb_2")   # reference: NWU 0-2 %
Pf = pd.concat([Pf, nb], axis=1)
m, n = vglm(Pf, list(nb.columns) + TC + list(fe.columns))
for c in nb.columns:
    add("I2-rob", f"within-patient dose-response: OR for NWU bin {NMID[int(c[3:])]}% vs 0-2 %", n, np.exp(m.params[c]), *np.exp(m.conf_int().loc[c]).values, m.pvalues[c])

res = pd.DataFrame(rows)
res.to_csv(os.path.join(PROJ, "results", "paper2_nwu_ghostcore.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 100)
print(res.round(4).to_string(index=False))
