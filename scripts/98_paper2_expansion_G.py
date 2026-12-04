"""Paper 2 Addendum G, local analyses (plan: results/paper2_fingerprint_plan.md, written 2026-12-02 before running).
G1 water x imaging-to-reperfusion time (time-critical tissue) + g-computed mL lost per +30 min by water level;
G2 water x glucose; G3 water-corrected mismatch; G4 point of no return. Output: results/paper2_expansion_G.csv"""
import glob
import os
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from po_fast import po_nll

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NW = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PROJ, "kaggle", "isles_im2", "full", "c*", "im2_nwu_cells.csv")))], ignore_index=True)
D = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv"))
B = pd.read_csv(os.path.join(PROJ, "local_only", "isles_baseline_clinical.csv"))


def hm(x):
    try:
        h_, m_ = str(x).split(":")[:2]; return int(h_) * 60 + int(m_)
    except Exception:
        return np.nan


B["img_to_recan_h"] = (B["Door to recanalization"].map(hm) - B["Door to imaging"].map(hm)) / 60
D = D.drop(columns=[c for c in ["Glucose"] if c in D.columns]).merge(B[["subject_id", "img_to_recan_h", "Glucose", "Center"]], on="subject_id", how="left")
D.loc[D.img_to_recan_h <= 0, "img_to_recan_h"] = np.nan
D["glu"] = D.Glucose.where(D.Glucose > 20) / 18.0
D["is2c"] = np.where(D.tici == "2c", 1, np.where(D.tici == "3", 0, np.nan)); D["l_core"] = np.log1p(D.core_ml)
for c, src in [("age_z", "age"), ("nihss_z", "nihss"), ("core_z", "l_core")]:
    D[c] = (D[src] - D[src].mean()) / D[src].std()
NMID = {0: -4, 1: -1, 2: 1, 3: 3, 4: 6, 5: 10}
P = NW[(NW.core == 0) & (NW.tmax_bin >= 2)].groupby(["subject_id", "nwu_bin", "tmax_bin", "rcbf_bin"], as_index=False).agg(n=("n_vox", "sum"), k=("n_inf", "sum"))
P = P.merge(D[["subject_id", "age_z", "nihss_z", "core_z", "is2c", "img_to_recan_h", "glu", "vox_ml", "rp_other", "rp_unk"]], on="subject_id")
P["nwu2"] = P.nwu_bin.map(NMID) / 2; P["wl"] = (P.nwu_bin >= 4).astype(int)
dm = pd.get_dummies(P[["tmax_bin", "rcbf_bin"]].astype(str), drop_first=True).astype(float); TC = list(dm.columns)
P = pd.concat([P.reset_index(drop=True), dm.reset_index(drop=True)], axis=1)
rows = []; rng = np.random.default_rng(2026)


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})


def glm(df, terms, cluster=True):
    X = sm.add_constant(df[terms].astype(float), has_constant="add"); y = np.column_stack([df.k.values, (df.n - df.k).values])
    m = sm.GLM(y, X, family=sm.families.Binomial())
    return m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]}) if cluster else m.fit()


# ================= G1 time-critical tissue
E = P[P.is2c.notna() & P.img_to_recan_h.notna()].dropna(subset=["age_z", "nihss_z", "core_z"]).copy()
tmed = E.drop_duplicates("subject_id").img_to_recan_h.median(); E["tc"] = E.img_to_recan_h - tmed; E["ix"] = E.nwu2 * E.tc
T1 = ["nwu2", "tc", "ix", "is2c"] + TC + ["age_z", "nihss_z", "core_z"]
m1 = glm(E, T1); npat = E.subject_id.nunique()
add("G1", "PRIMARY G1: water (per 2%) x imaging-to-reperfusion time (per hour), ratio of ORs", npat, np.exp(m1.params["ix"]), *np.exp(m1.conf_int().loc["ix"]).values,
    m1.pvalues["ix"], f"median imaging-to-reperfusion {tmed:.2f} h (IQR {E.drop_duplicates('subject_id').img_to_recan_h.quantile(.25):.2f}-{E.drop_duplicates('subject_id').img_to_recan_h.quantile(.75):.2f})")
add("G1", "OR per hour of imaging-to-reperfusion time (at NWU 0)", npat, np.exp(m1.params["tc"]), *np.exp(m1.conf_int().loc["tc"]).values, m1.pvalues["tc"])
fe = pd.get_dummies(E.subject_id, drop_first=True).astype(float); fe.columns = [f"fe{i}" for i in range(fe.shape[1])]
Ef = pd.concat([E.reset_index(drop=True), fe.reset_index(drop=True)], axis=1)
mf = glm(Ef, ["nwu2", "ix"] + TC + list(fe.columns))
add("G1", "within-patient (patient fixed effects): water x time, ratio of ORs", npat, np.exp(mf.params["ix"]), *np.exp(mf.conf_int().loc["ix"]).values, mf.pvalues["ix"])
# stratified time effect in low-water vs water-laden tissue
E["tc_wl"] = E.tc * E.wl; E["tc_lw"] = E.tc * (1 - E.wl)
m1b = glm(E, ["wl", "tc_lw", "tc_wl", "is2c"] + TC + ["age_z", "nihss_z", "core_z"])
for k_, lab in [("tc_lw", "low-water (NWU < 4%)"), ("tc_wl", "water-laden (NWU >= 4%)")]:
    add("G1", f"OR per hour of delay for infarction, {lab} penumbra", npat, np.exp(m1b.params[k_]), *np.exp(m1b.conf_int().loc[k_]).values, m1b.pvalues[k_])


def gcomp(df, fit_):
    X0 = sm.add_constant(df[T1].astype(float), has_constant="add")
    d1 = df.copy(); d1["tc"] = d1.tc + 0.5; d1["ix"] = d1.nwu2 * d1.tc
    X1 = sm.add_constant(d1[T1].astype(float), has_constant="add")
    p0, p1 = fit_.predict(X0), fit_.predict(X1); out = {}
    for w_, nm in [(0, "low"), (1, "wl")]:
        s_ = df.wl.values == w_
        out[nm] = 100 * np.sum(df.n.values[s_] * (p1[s_] - p0[s_])) / np.sum(df.n.values[s_])
    return out


g0 = gcomp(E, m1); subs = E.subject_id.unique(); idx = {s: np.where(E.subject_id.values == s)[0] for s in subs}; bl, bw, bd = [], [], []
for _ in range(2000):
    ii = np.concatenate([idx[s] for s in rng.choice(subs, len(subs))]); Eb = E.iloc[ii].reset_index(drop=True)
    try:
        f_ = glm(Eb, T1, cluster=False); g_ = gcomp(Eb, f_); bl.append(g_["low"]); bw.append(g_["wl"]); bd.append(g_["wl"] - g_["low"])
    except Exception:
        pass
add("G1", "mL of penumbra lost per 100 mL per +30 min delay: low-water tissue (g-computation)", npat, g0["low"], *np.percentile(bl, [2.5, 97.5]), np.nan)
add("G1", "mL of penumbra lost per 100 mL per +30 min delay: water-laden tissue (g-computation)", npat, g0["wl"], *np.percentile(bw, [2.5, 97.5]), np.nan)
bd = np.array(bd)
add("G1", "difference water-laden minus low-water (mL per 100 mL per 30 min)", npat, g0["wl"] - g0["low"], *np.percentile(bd, [2.5, 97.5]), 2 * min(np.mean(bd <= 0), np.mean(bd >= 0)))
pG1 = m1.pvalues["ix"]

# ================= G2 water x glucose
Gd = P.dropna(subset=["glu", "age_z", "nihss_z", "core_z"]).copy(); Gd["gc"] = Gd.glu - Gd.drop_duplicates("subject_id").glu.median(); Gd["ix"] = Gd.nwu2 * Gd.gc
m2 = glm(Gd, ["nwu2", "gc", "ix"] + TC + ["age_z", "nihss_z", "core_z", "rp_other", "rp_unk"])
add("G2", "water (per 2%) x glucose (per mmol/L), ratio of ORs for penumbral infarction", Gd.subject_id.nunique(), np.exp(m2.params["ix"]), *np.exp(m2.conf_int().loc["ix"]).values,
    m2.pvalues["ix"], "glucose perturbed +/-5% in the public data")
pG2 = m2.pvalues["ix"]

# ================= G3 water-corrected mismatch
cs = NW[(NW.core == 0) & (NW.tmax_bin >= 2)].groupby(["subject_id", "nwu_bin"]).n_vox.sum().unstack(fill_value=0)
D = D.merge((cs[[4, 5]].sum(axis=1) / cs.sum(axis=1)).rename("wl_share").reset_index(), on="subject_id", how="left")
Q = D.dropna(subset=["wl_share", "core_ml", "pen_ml"]).copy(); Q["pen_corr"] = Q.pen_ml * (1 - Q.wl_share)


def tm(core, pen):
    ratio = np.where(core > 0, (core + pen) / np.maximum(core, 1e-9), np.inf)
    return (core < 70) & (ratio >= 1.8) & (pen >= 15)


Q["tm_std"], Q["tm_corr"] = tm(Q.core_ml.values, Q.pen_ml.values), tm(Q.core_ml.values, Q.pen_corr.values)
nre = int((Q.tm_std & ~Q.tm_corr).sum())
add("G3", "target mismatch with CTP penumbra / with water-corrected penumbra (patients)", len(Q), int(Q.tm_std.sum()), int(Q.tm_corr.sum()), np.nan, np.nan,
    f"reclassified out of target mismatch: {nre}; median water-corrected penumbra {Q.pen_corr.median():.0f} vs CTP {Q.pen_ml.median():.0f} mL")
if nre > 0:
    rc_ = Q[Q.tm_std & ~Q.tm_corr]; st_ = Q[Q.tm_std & Q.tm_corr]
    add("G3", "3-month mRS 0-2 %: reclassified vs still target mismatch", int(rc_.mrs90.notna().sum()), 100 * (rc_.mrs90 <= 2).mean(), 100 * (st_.mrs90 <= 2).mean(), np.nan,
        stats.mannwhitneyu(rc_.mrs90.dropna(), st_.mrs90.dropna()).pvalue if rc_.mrs90.notna().sum() > 1 else np.nan, "estimate = reclassified, lo = still eligible; Mann-Whitney on mRS")
K_ = 7


def fit_po(X, y):
    P_ = X.shape[1]; cum = np.clip(np.array([(y <= j).mean() for j in range(K_ - 1)]), 1e-3, 1 - 1e-3); t0 = np.log(cum / (1 - cum))
    st = np.r_[np.zeros(P_), t0[0], np.log(np.clip(np.diff(t0), 1e-3, None))]
    return minimize(lambda p: po_nll(p, X, y, K_), st, jac=True, method="L-BFGS-B").x[:P_]


def cidx(lp, y):
    num = den = 0.0
    for i in range(len(y)):
        d_ = y[i] - y[i + 1:]; m_ = d_ != 0
        if m_.any():
            s_ = np.sign(lp[i] - lp[i + 1:][m_]) * np.sign(d_[m_]); num += (s_ > 0).sum() + 0.5 * (s_ == 0).sum(); den += m_.sum()
    return num / den


Qm = Q.dropna(subset=["mrs90", "age", "nihss", "l_core"]).reset_index(drop=True); y = Qm.mrs90.astype(int).values; lp = {}
for nm, col in [("CTP penumbra", "pen_ml"), ("water-corrected penumbra", "pen_corr")]:
    X = np.c_[Qm.age, Qm.nihss, Qm.l_core, np.log1p(Qm[col])]; out_ = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.ones(len(y), bool); tr[i] = False; mu, sd = X[tr].mean(0), X[tr].std(0); Z = (X - mu) / sd
        out_[i] = Z[i] @ fit_po(Z[tr], y[tr])
    lp[nm] = out_
d0 = cidx(lp["water-corrected penumbra"], y) - cidx(lp["CTP penumbra"], y); ds = []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y)); ds.append(cidx(lp["water-corrected penumbra"][i], y[i]) - cidx(lp["CTP penumbra"][i], y[i]))
ds = np.array(ds)
add("G3", "LOPO ordinal C for 3-month mRS: water-corrected minus CTP penumbra (with age, NIHSS, core)", len(y), d0, *np.percentile(ds, [2.5, 97.5]), 2 * min(np.mean(ds <= 0), np.mean(ds >= 0)),
    f"C CTP penumbra {cidx(lp['CTP penumbra'], y):.3f}; water-corrected {cidx(lp['water-corrected penumbra'], y):.3f}")
pG3 = rows[-1]["p"]

# ================= G4 point of no return: eTICI 3 with fast reperfusion
F4 = P[(P.is2c == 0) & (P.img_to_recan_h <= tmed)]
subs4 = F4.subject_id.unique()
for b_ in sorted(NMID):
    s_ = F4[F4.nwu_bin == b_]; est = 100 * s_.k.sum() / s_.n.sum(); bs_ = []
    for _ in range(1000):
        pick = rng.choice(subs4, len(subs4)); ss = pd.concat([s_[s_.subject_id == p_] for p_ in pick])
        if ss.n.sum() > 0:
            bs_.append(100 * ss.k.sum() / ss.n.sum())
    add("G4", f"eTICI 3 + fast reperfusion: penumbra infarcted %, NWU bin {NMID[b_]}%", s_.subject_id.nunique(), est, *np.percentile(bs_, [2.5, 97.5]), np.nan, f"{s_.n.sum()} voxels")

pv = np.array([pG1, pG2, pG3]); o = np.argsort(pv); q = np.empty(3); cm = 1.0
for r_, i in list(enumerate(o))[::-1]:
    cm = min(cm, pv[i] * 3 / (r_ + 1)); q[i] = cm
for nm, p_, q_ in zip(["G1 water x time", "G2 water x glucose", "G3 corrected mismatch"], pv, q):
    add("FDR", nm, np.nan, np.nan, np.nan, np.nan, p_, f"q {q_:.3f} (K1/K2 added when available)")
res = pd.DataFrame(rows)
res.to_csv(os.path.join(PROJ, "results", "paper2_expansion_G.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 110)
print(res.round(4).to_string(index=False))
