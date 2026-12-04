"""Paper 2 Addendum F (plan: results/paper2_fingerprint_plan.md, written 2026-12-02 before running; requested by an external
novelty review). F1 incremental voxel-level prediction of penumbral fate (CTP vs CTP + NCCT water, patient-grouped 10-fold CV);
F2 cross-centre validation (ISLES centre 1 Munich <-> centre 2 Zurich); F3 water x reperfusion completeness (continuous NWU,
clustered + within-patient, permutation); F4 water vs time on a common scale. Output: results/paper2_novelty_F.csv"""
import glob
import os
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import minimize
from statsmodels.miscmodels.ordinal_model import OrderedModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from po_fast import po_nll

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NW = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PROJ, "kaggle", "isles_im2", "full", "c*", "im2_nwu_cells.csv")))], ignore_index=True)
D = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv"))
B = pd.read_csv(os.path.join(PROJ, "local_only", "isles_baseline_clinical.csv"))[["subject_id", "Center"]]
D = D.merge(B, on="subject_id", how="left")
rows = []; rng = np.random.default_rng(2026)


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})


NMID = {0: -4, 1: -1, 2: 1, 3: 3, 4: 6, 5: 10}
P = NW[(NW.core == 0) & (NW.tmax_bin >= 2)].groupby(["subject_id", "nwu_bin", "tmax_bin", "rcbf_bin"], as_index=False).agg(n=("n_vox", "sum"), k=("n_inf", "sum"))
P = P.merge(D[["subject_id", "Center", "age", "nihss", "l_core_ml", "tici"]], on="subject_id")
dT = pd.get_dummies(P[["tmax_bin", "rcbf_bin"]].astype(str), drop_first=True).astype(float); BASE = list(dT.columns)
dN = pd.get_dummies(P.nwu_bin.astype(str), prefix="nb", drop_first=True).astype(float); NWUc = list(dN.columns)
P = pd.concat([P.reset_index(drop=True), dT.reset_index(drop=True), dN.reset_index(drop=True)], axis=1)
vox = D.set_index("subject_id").vox_ml


def fit(df, terms):
    X = sm.add_constant(df[terms].astype(float), has_constant="add"); y = np.column_stack([df.k.values, (df.n - df.k).values])
    return sm.GLM(y, X, family=sm.families.Binomial()).fit()


def pred(m, df, terms):
    return m.predict(sm.add_constant(df[terms].astype(float), has_constant="add"))


def auc_cells(p, n, k):
    """Exact voxel AUC from aggregated cells (ties within a cell count 1/2)."""
    o = np.argsort(p); p, n, k = p[o], n[o], k[o]; neg = n - k
    # group equal predictions
    up, inv = np.unique(p, return_inverse=True); K = np.bincount(inv, k); N = np.bincount(inv, neg)
    cneg = np.cumsum(N) - N
    return (np.sum(K * cneg) + 0.5 * np.sum(K * N)) / (K.sum() * N.sum())


def brier(p, n, k):
    return np.sum(k * (1 - p) ** 2 + (n - k) * p ** 2) / n.sum()


def dice_patient(df, p, thr):
    out = {}
    for s, g in df.assign(p=p).groupby("subject_id"):
        pos = g.p >= thr; tp = g.k[pos].sum(); fp = (g.n - g.k)[pos].sum(); fn = g.k[~pos].sum()
        out[s] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else np.nan
    return pd.Series(out)


def best_thr(df, p):
    grid = np.arange(0.05, 0.61, 0.025); m_ = [dice_patient(df, p, t).mean() for t in grid]; return grid[int(np.nanargmax(m_))]


def cv_predict(df, folds):
    pb, pn = np.zeros(len(df)), np.zeros(len(df)); thr_b, thr_n = {}, {}
    for f in np.unique(folds):
        tr, te = df[folds != f], df[folds == f]
        mb, mn = fit(tr, BASE), fit(tr, BASE + NWUc)
        pb[folds == f] = pred(mb, te, BASE); pn[folds == f] = pred(mn, te, BASE + NWUc)
        thr_b[f] = best_thr(tr, pred(mb, tr, BASE)); thr_n[f] = best_thr(tr, pred(mn, tr, BASE + NWUc))
    return pb, pn, thr_b, thr_n


def boot_diff(df, pb, pn, B=2000):
    subs = df.subject_id.values; us = np.unique(subs); idx = {s: np.where(subs == s)[0] for s in us}
    d_auc, d_bri = [], []
    for _ in range(B):
        ii = np.concatenate([idx[s] for s in rng.choice(us, len(us))])
        n, k = df.n.values[ii], df.k.values[ii]
        d_auc.append(auc_cells(pn[ii], n, k) - auc_cells(pb[ii], n, k)); d_bri.append(brier(pn[ii], n, k) - brier(pb[ii], n, k))
    return np.array(d_auc), np.array(d_bri)


# ---------------- F1 patient-grouped 10-fold CV, all patients
subs = P.subject_id.unique(); perm = rng.permutation(subs); fold_of = {s: i % 10 for i, s in enumerate(perm)}
folds = P.subject_id.map(fold_of).values
pb, pn, thr_b, thr_n = cv_predict(P, folds)
n_, k_ = P.n.values, P.k.values
ab, an = auc_cells(pb, n_, k_), auc_cells(pn, n_, k_); bb_, bn_ = brier(pb, n_, k_), brier(pn, n_, k_)
da, dbr = boot_diff(P, pb, pn)
add("F1", "PRIMARY F1: voxel AUC for penumbral infarction, CTP + NCCT water minus CTP alone (10-fold CV by patient)", len(subs), an - ab, *np.percentile(da, [2.5, 97.5]),
    2 * min(np.mean(da <= 0), np.mean(da >= 0)), f"AUC CTP {ab:.3f}; CTP + water {an:.3f}; {n_.sum() / 1e6:.1f} M voxels")
add("F1", "Brier score difference (CTP + water minus CTP; negative = better)", len(subs), bn_ - bb_, *np.percentile(dbr, [2.5, 97.5]),
    2 * min(np.mean(dbr <= 0), np.mean(dbr >= 0)), f"Brier CTP {bb_:.4f}; + water {bn_:.4f}")
db = pd.concat([dice_patient(P[folds == f], pb[folds == f], thr_b[f]) for f in np.unique(folds)])
dn = pd.concat([dice_patient(P[folds == f], pn[folds == f], thr_n[f]) for f in np.unique(folds)])
lost = D.set_index("subject_id").pen_lost_cov_ml; keep = [s for s in db.index if lost.get(s, 0) >= 1 and pd.notna(db[s]) and pd.notna(dn[s])]
w = stats.wilcoxon(dn[keep] - db[keep])
add("F1", "per-patient Dice of predicted penumbral infarct: CTP + water minus CTP (median difference)", len(keep), np.median(dn[keep] - db[keep]),
    np.percentile(dn[keep] - db[keep], 25), np.percentile(dn[keep] - db[keep], 75), w.pvalue,
    f"median Dice CTP {db[keep].median():.3f}; + water {dn[keep].median():.3f}; improved in {int((dn[keep] > db[keep]).sum())}/{len(keep)}")
pF1 = rows[0]["p"]

# ---------------- F2 cross-centre validation
pF2 = []
for tr_c, te_c in [(1, 2), (2, 1)]:
    tr, te = P[P.Center == tr_c], P[P.Center == te_c]
    mb, mn = fit(tr, BASE), fit(tr, BASE + NWUc); pbt, pnt = pred(mb, te, BASE).values, pred(mn, te, BASE + NWUc).values
    ab2, an2 = auc_cells(pbt, te.n.values, te.k.values), auc_cells(pnt, te.n.values, te.k.values)
    da2, _ = boot_diff(te.reset_index(drop=True), pbt, pnt, B=2000)
    p2 = 2 * min(np.mean(da2 <= 0), np.mean(da2 >= 0)); pF2.append(p2)
    add("F2", f"cross-centre: train centre {tr_c}, test centre {te_c}: AUC difference (CTP + water minus CTP)", te.subject_id.nunique(), an2 - ab2, *np.percentile(da2, [2.5, 97.5]), p2,
        f"test AUC CTP {ab2:.3f}; + water {an2:.3f}")
    nw_or = np.exp(fit(tr.assign(nwu2=tr.nwu_bin.map(NMID) / 2), ["nwu2"] + BASE).params["nwu2"]); nw_te = np.exp(fit(te.assign(nwu2=te.nwu_bin.map(NMID) / 2), ["nwu2"] + BASE).params["nwu2"])
    add("F2", f"OR per 2% NWU (CTP-adjusted) in centre {tr_c} vs centre {te_c}", np.nan, nw_or, nw_te, np.nan, np.nan, "estimate = training centre, lo = test centre")

# ---------------- F3 water x reperfusion completeness (continuous)
E = P[P.tici.isin(["2c", "3"])].dropna(subset=["age", "nihss", "l_core_ml"]).copy(); E["is2c"] = (E.tici == "2c").astype(int); E["nwu2"] = E.nwu_bin.map(NMID) / 2; E["ix"] = E.nwu2 * E.is2c
for c in ["age", "nihss", "l_core_ml"]:
    E[c + "_z"] = (E[c] - E[c].mean()) / E[c].std()
ADJ = ["age_z", "nihss_z", "l_core_ml_z"]


def cl_fit(df, terms):
    X = sm.add_constant(df[terms].astype(float)); y = np.column_stack([df.k.values, (df.n - df.k).values])
    return sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]})


T3 = ["nwu2", "is2c", "ix"] + BASE + ADJ
m3 = cl_fit(E, T3); z0 = abs(m3.params["ix"] / m3.bse["ix"])
lab = E.drop_duplicates("subject_id")[["subject_id", "is2c"]]; cnt = 0; Bp = 5000
for _ in range(Bp):
    sh = dict(zip(lab.subject_id, rng.permutation(lab.is2c.values))); Ep = E.copy(); Ep["is2c"] = Ep.subject_id.map(sh); Ep["ix"] = Ep.nwu2 * Ep.is2c
    mp = cl_fit(Ep, T3); cnt += abs(mp.params["ix"] / mp.bse["ix"]) >= z0
add("F3", "water (per 2%) x eTICI 2c: ratio of ORs for penumbral infarction (clustered)", E.subject_id.nunique(), np.exp(m3.params["ix"]), *np.exp(m3.conf_int().loc["ix"]).values,
    m3.pvalues["ix"], f"permutation P {(cnt + 1) / (Bp + 1):.4f}; single centre (all eTICI from centre 1)")
cv = m3.cov_params()
for g, gl in [(0, "eTICI 3"), (1, "eTICI 2c")]:
    e = m3.params["nwu2"] + g * m3.params["ix"]; v = cv.loc["nwu2", "nwu2"] + g * g * cv.loc["ix", "ix"] + 2 * g * cv.loc["nwu2", "ix"]
    add("F3", f"OR per 2% NWU for penumbral infarction, {gl}", E[E.is2c == g].subject_id.nunique(), np.exp(e), np.exp(e - 1.96 * v ** .5), np.exp(e + 1.96 * v ** .5), 2 * stats.norm.sf(abs(e / v ** .5)))
fe = pd.get_dummies(E.subject_id, drop_first=True).astype(float); fe.columns = [f"fe{i}" for i in range(fe.shape[1])]
Ef = pd.concat([E.reset_index(drop=True), fe.reset_index(drop=True)], axis=1)
mf = cl_fit(Ef, ["nwu2", "ix"] + BASE + list(fe.columns))
add("F3", "within-patient (patient fixed effects): water x eTICI 2c, ratio of ORs", E.subject_id.nunique(), np.exp(mf.params["ix"]), *np.exp(mf.conf_int().loc["ix"]).values, mf.pvalues["ix"],
    f"OR per 2% NWU within patients: eTICI 3 {np.exp(mf.params['nwu2']):.3f}, 2c {np.exp(mf.params['nwu2'] + mf.params['ix']):.3f}")
pF3 = m3.pvalues["ix"]

# ---------------- F4 water vs time on a common scale
Q = D.dropna(subset=["im2_nwu_pen_med", "onset_to_imaging_min", "age", "nihss", "l_hyp", "pen_cov_ml", "pen_lost_cov_ml"]).copy(); Q = Q[Q.pen_cov_ml > 0.5]
for c, src in [("nwu_z", "im2_nwu_pen_med"), ("time_z", "onset_to_imaging_min"), ("age_z", "age"), ("nihss_z", "nihss"), ("hyp_z", "l_hyp")]:
    Q[c] = (Q[src] - Q[src].mean()) / Q[src].std()
base4 = ["age_z", "nihss_z", "hyp_z", "rp_other", "rp_unk"]


def qb(df, terms):
    return sm.GLM((df.pen_lost_cov_ml / df.pen_cov_ml).clip(0, 1), sm.add_constant(df[terms].astype(float)), family=sm.families.Binomial(), var_weights=df.pen_cov_ml).fit(scale="X2")


m0 = qb(Q, base4); phi = qb(Q, base4 + ["nwu_z", "time_z"]).scale
for x, lab_ in [("nwu_z", "tissue water"), ("time_z", "onset-to-imaging time")]:
    m1 = qb(Q, base4 + [x]); lr = (m0.deviance - m1.deviance) / phi
    add("F4", f"penumbral infarction: scaled deviance drop (LR chi2, 1 df) from adding {lab_}", len(Q), lr, np.nan, np.nan, stats.chi2.sf(lr, 1))
Qm = Q.dropna(subset=["mrs90"]).reset_index(drop=True)


def ordm(df, cols):
    return OrderedModel(df.mrs90.astype(int).values, df[cols].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=5000)


o0 = ordm(Qm, base4)
for x, lab_ in [("nwu_z", "tissue water"), ("time_z", "onset-to-imaging time")]:
    o1 = ordm(Qm, base4 + [x]); lr = 2 * (o1.llf - o0.llf)
    add("F4", f"3-month mRS: LR chi2 (1 df) from adding {lab_}", len(Qm), lr, np.nan, np.nan, stats.chi2.sf(lr, 1))
db_ = []
for _ in range(1000):
    ii = rng.integers(0, len(Q), len(Q)); Qb = Q.iloc[ii]
    try:
        mb_ = qb(Qb, base4 + ["nwu_z", "time_z"]); db_.append(mb_.params["nwu_z"] - mb_.params["time_z"])
    except Exception:
        pass
mj = qb(Q, base4 + ["nwu_z", "time_z"]); d0 = mj.params["nwu_z"] - mj.params["time_z"]; db_ = np.array(db_)
add("F4", "difference in standardised log-OR (water minus time), penumbral infarction, mutually adjusted", len(Q), d0, *np.percentile(db_, [2.5, 97.5]),
    2 * min(np.mean(db_ <= 0), np.mean(db_ >= 0)), f"OR per SD water {np.exp(mj.params['nwu_z']):.2f}, time {np.exp(mj.params['time_z']):.2f}")
pF4 = rows[-1]["p"]

pv = np.array(pF2 + [pF3, pF4]); o = np.argsort(pv); q = np.empty(len(pv)); cmn = 1.0
for r_, i in list(enumerate(o))[::-1]:
    cmn = min(cmn, pv[i] * len(pv) / (r_ + 1)); q[i] = cmn
for nm, p_, q_ in zip(["F2 centre 1 -> 2", "F2 centre 2 -> 1", "F3 water x 2c", "F4 water vs time"], pv, q):
    add("FDR", nm, np.nan, np.nan, np.nan, np.nan, p_, f"q {q_:.3f}")
res = pd.DataFrame(rows)
res.to_csv(os.path.join(PROJ, "results", "paper2_novelty_F.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 115)
print(res.round(4).to_string(index=False))
