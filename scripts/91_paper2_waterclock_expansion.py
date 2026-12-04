"""Paper 2 water-clock expansion (plan: results/paper2_fingerprint_plan.md, Addendum E, 2026-12-02): E1 (primary), E2, E3, E5, E6.
Voxel data: kaggle/isles_im2/full/c*/im2_nwu_cells.csv (NWU 9x9 mirrored). Output: results/paper2_waterclock_expansion.csv"""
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
B = pd.read_csv(os.path.join(PROJ, "local_only", "isles_baseline_clinical.csv"))[["subject_id", "Atrial fibrillation", "Wake-up", "Glucose"]]
D = D.drop(columns=[c for c in ["Glucose"] if c in D.columns]).merge(B, on="subject_id", how="left")
pen = NW[(NW.core == 0) & (NW.tmax_bin >= 2)]
cs = pen.groupby(["subject_id", "nwu_bin"]).n_vox.sum().unstack(fill_value=0)
D = D.merge((cs[[4, 5]].sum(axis=1) / cs.sum(axis=1)).rename("committed_share").reset_index(), on="subject_id", how="left")
D["is2c"] = np.where(D.tici == "2c", 1, np.where(D.tici == "3", 0, np.nan))
D["l_core"] = np.log1p(D.core_ml); D["l_pen"] = np.log1p(D.pen_ml)
Z = lambda s: (s - s.mean()) / s.std()
for c in ["age", "nihss", "l_core", "l_hyp"]:
    D[c + "_z"] = Z(D[c])
rows = []; rng = np.random.default_rng(91)


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})


def vglm(df, terms):
    df = df.dropna(subset=terms); X = sm.add_constant(df[terms].astype(float)); y = np.column_stack([df.k.values, (df.n - df.k).values])
    return sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]}), df.subject_id.nunique()


def cells(src, by):
    a = src.groupby(["subject_id"] + by, as_index=False).agg(n=("n_vox", "sum"), k=("n_inf", "sum"))
    a = a.merge(D[["subject_id", "is2c", "age_z", "nihss_z", "l_core_z", "l_hyp_z", "rp_other", "rp_unk", "onset_to_imaging_min", "Wake-up"]], on="subject_id")
    return a


def dums(a, cols):
    dm = pd.get_dummies(a[cols].astype(str), drop_first=True).astype(float); return pd.concat([a, dm], axis=1), list(dm.columns)


# ---------------------------------------------------------------- E1 (primary): 2c x committed
p1 = pen.assign(comm=(pen.nwu_bin >= 4).astype(int))
E1 = cells(p1, ["comm", "tmax_bin", "rcbf_bin"]); E1 = E1[E1.is2c.notna()]
E1, TC = dums(E1, ["tmax_bin", "rcbf_bin"]); E1["ix"] = E1.is2c * E1.comm
terms = ["is2c", "comm", "ix"] + TC + ["age_z", "nihss_z", "l_core_z"]
m, n = vglm(E1, terms); b = m.params; cv = m.cov_params()
z0 = abs(b["ix"] / m.bse["ix"]); lab = E1.drop_duplicates("subject_id")[["subject_id", "is2c"]]; c = 0; Bp = 5000
for _ in range(Bp):
    sh = dict(zip(lab.subject_id, rng.permutation(lab.is2c.values))); Ep = E1.copy(); Ep["is2c"] = Ep.subject_id.map(sh); Ep["ix"] = Ep.is2c * Ep.comm
    mp, _ = vglm(Ep, terms); c += abs(mp.params["ix"] / mp.bse["ix"]) >= z0
add("E1", "PRIMARY E1: 2c x committed penumbra, ratio of ORs (< 1 = 2c excess confined to non-committed tissue)", n, np.exp(b["ix"]),
    *np.exp(m.conf_int().loc["ix"]).values, m.pvalues["ix"], f"permutation P {(c + 1) / (Bp + 1):.4f} ({Bp})")
for lab_, x in [("non-committed (NWU < 4%)", 0), ("committed (NWU >= 4%)", 1)]:
    e = b["is2c"] + x * b["ix"]; v = cv.loc["is2c", "is2c"] + x * x * cv.loc["ix", "ix"] + 2 * x * cv.loc["is2c", "ix"]
    add("E1", f"eTICI 2c vs 3 OR for infarction, {lab_} penumbra", n, np.exp(e), np.exp(e - 1.96 * v ** .5), np.exp(e + 1.96 * v ** .5), 2 * stats.norm.sf(abs(e / v ** .5)))
for g, gl in [(0, "3"), (1, "2c")]:
    for x, xl in [(0, "non-committed"), (1, "committed")]:
        s = E1[(E1.is2c == g) & (E1.comm == x)]
        add("E1", f"descriptive: penumbral infarct %, eTICI {gl}, {xl}", s.subject_id.nunique(), 100 * s.k.sum() / s.n.sum(), np.nan, np.nan, np.nan, f"{s.n.sum()} voxels")
# committed-vs-noncommitted OR within each grade
for g, gl in [(0, "3"), (1, "2c")]:
    e = b["comm"] + g * b["ix"]; v = cv.loc["comm", "comm"] + g * g * cv.loc["ix", "ix"] + 2 * g * cv.loc["comm", "ix"]
    add("E1", f"committed vs non-committed OR, eTICI {gl}", n, np.exp(e), np.exp(e - 1.96 * v ** .5), np.exp(e + 1.96 * v ** .5), 2 * stats.norm.sf(abs(e / v ** .5)))
pE = {}

# ---------------------------------------------------------------- E2: NWU x Tmax stratum (6-10 s vs >= 10 s)
NMID = {0: -4, 1: -1, 2: 1, 3: 3, 4: 6, 5: 10}
E2 = cells(pen, ["nwu_bin", "tmax_bin", "rcbf_bin"]); E2["nwu2"] = E2.nwu_bin.map(NMID) / 2; E2["sev"] = (E2.tmax_bin >= 4).astype(int)
E2, TC2 = dums(E2, ["tmax_bin", "rcbf_bin"]); E2["ix"] = E2.nwu2 * E2.sev
m, n = vglm(E2, ["nwu2", "ix"] + TC2 + ["age_z", "nihss_z", "l_hyp_z", "rp_other", "rp_unk"]); b = m.params; cv = m.cov_params()
add("E2", "NWU (per 2%) x severe hypoperfusion (Tmax >= 10 s), ratio of ORs", n, np.exp(b["ix"]), *np.exp(m.conf_int().loc["ix"]).values, m.pvalues["ix"]); pE["E2"] = m.pvalues["ix"]
for x, xl in [(0, "Tmax 6-10 s (moderate)"), (1, "Tmax >= 10 s (severe)")]:
    e = b["nwu2"] + x * b["ix"]; v = cv.loc["nwu2", "nwu2"] + x * x * cv.loc["ix", "ix"] + 2 * x * cv.loc["nwu2", "ix"]
    add("E2", f"OR per 2% NWU, {xl}", n, np.exp(e), np.exp(e - 1.96 * v ** .5), np.exp(e + 1.96 * v ** .5), 2 * stats.norm.sf(abs(e / v ** .5)))

# ---------------------------------------------------------------- E3: tissue clock vs wall clock
D["nwu_z"] = Z(D.im2_nwu_pen_med); D["t_img_z"] = Z(D.onset_to_imaging_min)
q = D.dropna(subset=["nwu_z", "t_img_z", "pen_cov_ml", "pen_lost_cov_ml", "age_z", "nihss_z", "l_hyp_z"]); q = q[q.pen_cov_ml > 0.5]
m = sm.GLM((q.pen_lost_cov_ml / q.pen_cov_ml).clip(0, 1), sm.add_constant(q[["nwu_z", "t_img_z", "age_z", "nihss_z", "l_hyp_z", "rp_other", "rp_unk"]].astype(float)),
           family=sm.families.Binomial(), var_weights=q.pen_cov_ml).fit(scale="X2")
for x, xl in [("nwu_z", "penumbral NWU (per SD)"), ("t_img_z", "onset-to-imaging time (per SD)")]:
    add("E3", f"penumbral infarction OR, {xl}, mutually adjusted", len(q), np.exp(m.params[x]), *np.exp(m.conf_int().loc[x]).values, m.pvalues[x])
pE["E3"] = m.pvalues["nwu_z"]
q2 = q.dropna(subset=["mrs90"])
mo = OrderedModel(q2.mrs90.astype(int).values, q2[["nwu_z", "t_img_z", "age_z", "nihss_z", "l_hyp_z", "rp_other", "rp_unk"]].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=5000)
for x, xl in [("nwu_z", "penumbral NWU (per SD)"), ("t_img_z", "onset-to-imaging time (per SD)")]:
    add("E3", f"3-month mRS common OR, {xl}, mutually adjusted", len(q2), np.exp(mo.params[x]), np.exp(mo.params[x] - 1.96 * mo.bse[x]), np.exp(mo.params[x] + 1.96 * mo.bse[x]), mo.pvalues[x])
w = D.dropna(subset=["im2_nwu_pen_med", "Wake-up"])
add("E3", "penumbral NWU median: wake-up vs known onset (Mann-Whitney)", len(w), w[w["Wake-up"] == 1].im2_nwu_pen_med.median(), w[w["Wake-up"] == 0].im2_nwu_pen_med.median(), np.nan,
    stats.mannwhitneyu(w[w["Wake-up"] == 1].im2_nwu_pen_med, w[w["Wake-up"] == 0].im2_nwu_pen_med).pvalue, f"estimate = wake-up, lo = known onset; n wake-up {int((w['Wake-up'] == 1).sum())}")
Ew = E2[E2["Wake-up"] == 1]
if Ew.subject_id.nunique() >= 10:
    m, n = vglm(Ew, ["nwu2"] + TC2 + ["age_z", "nihss_z", "l_hyp_z"])
    add("E3", "wake-up strokes only: penumbral voxel infarction OR per 2% NWU", n, np.exp(m.params["nwu2"]), *np.exp(m.conf_int().loc["nwu2"]).values, m.pvalues["nwu2"])

# ---------------------------------------------------------------- E5: predictors of penumbral NWU
D["glu_z"] = Z(D.Glucose.where(D.Glucose > 20)); D["hir_z"] = Z(D.hir); D["rcbv_z"] = Z(D.im2_rcbv_pen_med)
D["af"] = D["Atrial fibrillation"]
import json as _j
D["occ_ica"] = D.im2_clot_cow_overlap.fillna("{}").map(lambda s: int(any(k in _j.loads(s) for k in ["4", "6"]))) if "im2_clot_cow_overlap" in D else np.nan
X5 = ["age_z", "nihss_z", "glu_z", "af", "t_img_z", "hir_z", "rcbv_z", "l_core_z", "occ_ica"]
q = D.dropna(subset=["im2_nwu_pen_med"] + [x for x in X5 if x != "t_img_z"])
m = sm.OLS(q.im2_nwu_pen_med, sm.add_constant(q[[x for x in X5 if x != "t_img_z"]].astype(float))).fit(cov_type="HC1")
for x in [x for x in X5 if x != "t_img_z"]:
    add("E5", f"predictor of median penumbral NWU (%): {x}", len(q), m.params[x], *m.conf_int().loc[x].values, m.pvalues[x], "per SD for _z terms")
pE["E5"] = m.f_pvalue

# ---------------------------------------------------------------- E6: decision curve, mRS 0-2, eTICI 2c-3
q = D[(D.reperf == "2c3")].dropna(subset=["mrs90", "age", "nihss", "l_core", "l_pen", "committed_share"]).reset_index(drop=True)
y = (q.mrs90 <= 2).astype(int).values; n = len(y)
pred = {}
for nm, cols in [("base", ["age", "nihss", "l_core", "l_pen"]), ("+committed", ["age", "nihss", "l_core", "l_pen", "committed_share"])]:
    p = np.zeros(n); X = q[cols].astype(float).values
    for i in range(n):
        tr = np.ones(n, bool); tr[i] = False
        mm = sm.Logit(y[tr], sm.add_constant(X[tr])).fit(disp=0); p[i] = mm.predict(sm.add_constant(X, has_constant="add")[i:i + 1])[0]
    pred[nm] = p


def nb(p, thr):
    tp = ((p >= thr) & (y == 1)).sum(); fp = ((p >= thr) & (y == 0)).sum(); return tp / n - fp / n * thr / (1 - thr)


for thr in [0.3, 0.4, 0.5, 0.6, 0.7]:
    d0 = nb(pred["+committed"], thr) - nb(pred["base"], thr); ds = []
    for _ in range(2000):
        i = rng.integers(0, n, n); yy = y[i]
        f = lambda p: ((p[i] >= thr) & (yy == 1)).sum() / n - ((p[i] >= thr) & (yy == 0)).sum() / n * thr / (1 - thr)
        ds.append(f(pred["+committed"]) - f(pred["base"]))
    add("E6", f"net benefit gain for mRS 0-2 at threshold {thr:.1f} (+committed share vs base), eTICI 2c-3", n, d0, *np.percentile(ds, [2.5, 97.5]), np.nan,
        f"NB base {nb(pred['base'], thr):.3f}; treat-all {y.mean() - (1 - y.mean()) * thr / (1 - thr):.3f}")
from sklearn.metrics import roc_auc_score
aucs = {k: roc_auc_score(y, v) for k, v in pred.items()}
dd = []
for _ in range(2000):
    i = rng.integers(0, n, n)
    if len(set(y[i])) < 2:
        continue
    dd.append(roc_auc_score(y[i], pred["+committed"][i]) - roc_auc_score(y[i], pred["base"][i]))
dd = np.array(dd)
add("E6", "LOPO AUC for mRS 0-2, eTICI 2c-3: + committed share minus base", n, aucs["+committed"] - aucs["base"], *np.percentile(dd, [2.5, 97.5]), 2 * min(np.mean(dd <= 0), np.mean(dd >= 0)),
    f"AUC base {aucs['base']:.3f}; + committed {aucs['+committed']:.3f}")
pE["E6"] = rows[-1]["p"]

pv = np.array(list(pE.values())); o = np.argsort(pv); qv = np.empty(len(pv)); cmn = 1.0
for r_, i in list(enumerate(o))[::-1]:
    cmn = min(cmn, pv[i] * len(pv) / (r_ + 1)); qv[i] = cmn
for (k, p_), q_ in zip(pE.items(), qv):
    add("FDR", f"{k} primary test (E4 added after kernel)", np.nan, np.nan, np.nan, np.nan, p_, f"q {q_:.3f} (within E2/E3/E5/E6)")
res = pd.DataFrame(rows)
res.to_csv(os.path.join(PROJ, "results", "paper2_waterclock_expansion.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 110)
print(res.round(4).to_string(index=False))
