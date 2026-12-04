"""Paper 2 imaging analyses on all ISLES'24 patients (plan: results/paper2_fingerprint_plan.md, Addenda B and B2, 2026-12-02).
I1 collateral hierarchy: Circle of Willis communicating segments, CTA leptomeningeal index (registered CTA, QC-passed),
   perfusion collateral markers (HIR, penumbral rCBV) -> penumbral infarction (patient-level quasi-binomial) and 3-month mRS.
I2 penumbral water clock: admission NCCT net water uptake (NWU) -> voxel infarction within penumbra (binomial, patient-clustered),
   LOPO prediction check, NWU vs onset-to-imaging time, penumbral NWU -> mRS.
Input: kaggle/isles_im2/full/ (im2_subject.csv, im2_cow.csv, im2_nwu_cells.csv; concatenated from parallel chunks),
local_only/isles_v3_dataset.csv, local_only/isles_baseline_clinical.csv. Output: results/paper2_imaging_all.csv"""
import glob
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IM = os.path.join(PROJ, "kaggle", "isles_im2", "full")
rd = lambda name: pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(IM, "*", name)) + glob.glob(os.path.join(IM, name)))], ignore_index=True).drop_duplicates()
S, COW, NW = rd("im2_subject.csv"), rd("im2_cow.csv"), rd("im2_nwu_cells.csv")
S = S.drop_duplicates("subject_id")
V = pd.read_csv(os.path.join(PROJ, "local_only", "isles_v3_dataset.csv"))
V["tici"] = V.tici.astype(str).str.replace(".0", "", regex=False)
B = pd.read_csv(os.path.join(PROJ, "local_only", "isles_baseline_clinical.csv"))


def hm(x):
    try:
        h_, m_ = str(x).split(":")[:2]; return int(h_) * 60 + int(m_)
    except Exception:
        return np.nan


B["onset_to_imaging_min"] = B["Onset to door"].map(hm) + B["Door to imaging"].map(hm)
D = V.merge(S[["subject_id"] + [c for c in S.columns if c.startswith("im2_")]], on="subject_id", how="left").merge(
    B[["subject_id", "onset_to_imaging_min", "Glucose"]], on="subject_id", how="left")
D["reperf"] = np.where(D.tici.isin(["2c", "3"]), "2c3", np.where(D.tici.isin(["2a", "2b"]), "2a2b", "unknown"))
D["rp_other"] = (D.reperf == "2a2b").astype(int); D["rp_unk"] = (D.reperf == "unknown").astype(int)
D["hir"] = D.hyp10_ml / D.hyp_ml.replace(0, np.nan)
D["l_hyp"] = np.log1p(D.hyp_ml)
rows = []


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})


add("data", "patients in ISLES'24 training set / with imaging-2 extraction", len(V), len(S), np.nan, np.nan, np.nan)
add("data", "reperfusion category counts", len(D), np.nan, np.nan, np.nan, np.nan, D.reperf.value_counts().to_dict().__repr__())

# ---------------------------------------------------------------- CoW features
R_L = {"PCA": (2, 3), "ICA": (4, 6), "MCA": (5, 7), "Pcom": (8, 9), "ACA": (11, 12)}
cw = COW.pivot_table(index="subject_id", columns="label", values="n_vox", aggfunc="first").fillna(0)
fi = COW.pivot_table(index="subject_id", columns="label", values="frac_ipsi", aggfunc="first")
feat = []
for s in cw.index:
    if s not in fi.index:
        feat.append({"subject_id": s, "cow_side_ok": 0}); continue
    rs = [fi.loc[s].get(a) for a, _ in R_L.values()]; ls = [fi.loc[s].get(b) for _, b in R_L.values()]
    rm, lm = np.nanmean([x for x in rs if pd.notna(x)] or [np.nan]), np.nanmean([x for x in ls if pd.notna(x)] or [np.nan])
    if np.isnan(rm) and np.isnan(lm):
        feat.append({"subject_id": s, "cow_side_ok": 0}); continue
    ipsi_right = (rm if not np.isnan(rm) else 0) >= (lm if not np.isnan(lm) else 0)
    ip = {k: (a if ipsi_right else b) for k, (a, b) in R_L.items()}; co = {k: (b if ipsi_right else a) for k, (a, b) in R_L.items()}
    g = lambda L: cw.loc[s].get(L, 0)
    feat.append({"subject_id": s, "cow_side_ok": int(abs(rm - lm) > 0.5 if not (np.isnan(rm) or np.isnan(lm)) else 0),
                 "acom": int(g(10) >= 10), "pcom_ipsi": int(g(ip["Pcom"]) >= 10), "pcom_contra": int(g(co["Pcom"]) >= 10),
                 "aca_ratio_l2": np.log2((g(ip["ACA"]) + 1) / (g(co["ACA"]) + 1)), "mca_ipsi_present": int(g(ip["MCA"]) >= 10)})
CW = pd.DataFrame(feat)
D = D.merge(CW, on="subject_id", how="left")
D["cow_score"] = D[["acom", "pcom_ipsi", "pcom_contra"]].sum(axis=1, min_count=1)
# CTA leptomeningeal index with QC
D["cta_qc"] = (D.im2_qc_bone_dice >= 0.70) & (D.im2_qc_cow_on_vessel >= 0.50)
D["lepto_l2"] = np.where(D.cta_qc, np.log2((D.im2_ves_hyp + 1) / (D.im2_ves_hyp_mirror + 1)), np.nan)
add("data", "CTA registration QC pass", int(D.im2_cta_src.notna().sum()), int(D.cta_qc.sum()), np.nan, np.nan, np.nan,
    f"skull Dice median {D.im2_qc_bone_dice.median():.2f}; CoW-on-vessel median {D.im2_qc_cow_on_vessel.median():.2f}")
for v in ["acom", "pcom_ipsi", "pcom_contra"]:
    add("data", f"CoW {v} present, %", int(D[v].notna().sum()), 100 * D[v].mean(), np.nan, np.nan, np.nan)

# ---------------------------------------------------------------- I1 penumbral infarction (patient-level quasi-binomial)
D["pen_n"] = D.pen_cov_ml; D["pen_k"] = D.pen_lost_cov_ml
ADJ = ["age", "nihss", "l_hyp", "rp_other", "rp_unk"]


def qb(df, x, adj=ADJ):
    df = df.dropna(subset=x + adj + ["pen_n", "pen_k"]); df = df[df.pen_n > 0.5]
    X = sm.add_constant(df[x + adj].astype(float)); frac = (df.pen_k / df.pen_n).clip(0, 1)
    m = sm.GLM(frac, X, family=sm.families.Binomial(), var_weights=df.pen_n).fit(scale="X2")
    return m, len(df)


def ordm(df, x, adj=["age", "nihss", "l_hyp", "rp_other", "rp_unk"]):
    df = df.dropna(subset=x + adj + ["mrs90"])
    return OrderedModel(df.mrs90.astype(int).values, df[x + adj].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=5000), len(df)


layers = [("CoW: Acom present", ["acom"]), ("CoW: ipsilateral Pcom present", ["pcom_ipsi"]), ("CoW: contralateral Pcom present", ["pcom_contra"]),
          ("CoW: communicating segments (0-3)", ["cow_score"]), ("CTA leptomeningeal index (log2 ipsi/mirror) [PRIMARY I1]", ["lepto_l2"]),
          ("perfusion: HIR (per 0.1)", ["hir10"]), ("perfusion: penumbral rCBV (per 0.1)", ["rcbv10"])]
D["hir10"] = D.hir * 10; D["rcbv10"] = D.im2_rcbv_pen_med * 10
pI1 = None
for lab, x in layers:
    m, n = qb(D, x); b, se = m.params[x[0]], m.bse[x[0]]
    add("I1", f"penumbral infarction OR: {lab}", n, np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), m.pvalues[x[0]])
    if "PRIMARY" in lab:
        pI1 = m.pvalues[x[0]]
    mo, n2 = ordm(D, x); b, se = mo.params[x[0]], mo.bse[x[0]]
    add("I1", f"3-month mRS common OR: {lab}", n2, np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), mo.pvalues[x[0]])
# joint model (all three layers)
J = ["cow_score", "lepto_l2", "hir10", "rcbv10"]
m, n = qb(D, J)
for x in J:
    add("I1", f"penumbral infarction OR, joint model: {x}", n, np.exp(m.params[x]), *np.exp(m.conf_int().loc[x]).values, m.pvalues[x])
mo, n2 = ordm(D, J)
for x in J:
    b, se = mo.params[x], mo.bse[x]
    add("I1", f"3-month mRS common OR, joint model: {x}", n2, np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), mo.pvalues[x])
# collateral layers vs each other (are they measuring the same thing?)
for a, b_ in [("cow_score", "lepto_l2"), ("lepto_l2", "hir"), ("cow_score", "hir"), ("lepto_l2", "im2_rcbv_pen_med")]:
    t = D[[a, b_]].dropna(); r_, p_ = stats.spearmanr(t[a], t[b_])
    add("I1", f"Spearman {a} vs {b_}", len(t), r_, np.nan, np.nan, p_)

# ---------------------------------------------------------------- I2 penumbral water clock (voxel level)
NMID = {0: -4, 1: -1, 2: 1, 3: 3, 4: 6, 5: 10}
P = NW[(NW.core == 0) & (NW.tmax_bin >= 2)].groupby(["subject_id", "nwu_bin", "tmax_bin", "rcbf_bin"], as_index=False).agg(n=("n_vox", "sum"), k=("n_inf", "sum"))
P = P.merge(D[["subject_id", "age", "nihss", "l_hyp", "rp_other", "rp_unk", "reperf", "onset_to_imaging_min"]], on="subject_id")
P["nwu2"] = P.nwu_bin.map(NMID) / 2
dm = pd.get_dummies(P[["tmax_bin", "rcbf_bin"]].astype(str), drop_first=True).astype(float)
P = pd.concat([P, dm], axis=1); TC = list(dm.columns)
Pz = P.copy()
for c in ["age", "nihss", "l_hyp"]:
    Pz[c] = (Pz[c] - D[c].mean()) / D[c].std()


def vglm(df, terms):
    df = df.dropna(subset=terms)
    X = sm.add_constant(df[terms].astype(float)); y = np.column_stack([df.k.values, (df.n - df.k).values])
    return sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]}), df.subject_id.nunique()


m, n = vglm(Pz, ["nwu2"] + TC + ["age", "nihss", "l_hyp", "rp_other", "rp_unk"])
add("I2", "PRIMARY I2: penumbral voxel infarction OR per 2% NWU (adjusted for Tmax bin, rCBF bin, patient factors)", n, np.exp(m.params["nwu2"]),
    *np.exp(m.conf_int().loc["nwu2"]).values, m.pvalues["nwu2"])
pI2 = m.pvalues["nwu2"]
m0, _ = vglm(Pz, ["nwu2"])
add("I2", "penumbral voxel infarction OR per 2% NWU (unadjusted)", n, np.exp(m0.params["nwu2"]), *np.exp(m0.conf_int().loc["nwu2"]).values, m0.pvalues["nwu2"])
for g in ["2c3", "unknown"]:
    mg, ng = vglm(Pz[Pz.reperf == g], ["nwu2"] + TC + ["age", "nihss", "l_hyp"])
    add("I2", f"per 2% NWU, reperfusion {g} only", ng, np.exp(mg.params["nwu2"]), *np.exp(mg.conf_int().loc["nwu2"]).values, mg.pvalues["nwu2"])
# within-patient (patient fixed effects via conditional logic: add patient dummies) - removes all between-patient confounding
Pf = Pz.copy(); fe = pd.get_dummies(Pf.subject_id, drop_first=True).astype(float); fe.columns = [f"fe{i}" for i in range(fe.shape[1])]
Pf = pd.concat([Pf.reset_index(drop=True), fe.reset_index(drop=True)], axis=1)
mf, nf = vglm(Pf, ["nwu2"] + TC + list(fe.columns))
add("I2", "within-patient (patient fixed effects): OR per 2% NWU", nf, np.exp(mf.params["nwu2"]), *np.exp(mf.conf_int().loc["nwu2"]).values, mf.pvalues["nwu2"])
for b_ in sorted(NMID):
    s = P[P.nwu_bin == b_]
    add("I2", f"descriptive: penumbral infarct %, NWU bin {NMID[b_]}%", s.subject_id.nunique(), 100 * s.k.sum() / s.n.sum(), np.nan, np.nan, np.nan, f"{s.n.sum()} voxels")
# LOPO: does NWU improve patient-level prediction of penumbra lost?
base = TC; full = ["nwu2"] + TC
errs = {"tissue": [], "tissue+NWU": []}; vox = D.set_index("subject_id").vox_ml
for s in P.subject_id.unique():
    tr, te = P[P.subject_id != s], P[P.subject_id == s]
    obs = te.k.sum() * vox.get(s, np.nan)
    for nm, terms in [("tissue", base), ("tissue+NWU", full)]:
        X = sm.add_constant(tr[terms].astype(float), has_constant="add"); y = np.column_stack([tr.k, tr.n - tr.k])
        mm = sm.GLM(y, X, family=sm.families.Binomial()).fit()
        pred = (mm.predict(sm.add_constant(te[terms].astype(float), has_constant="add")) * te.n).sum() * vox.get(s, np.nan)
        errs[nm].append(abs(np.log1p(pred) - np.log1p(obs)))
dif = np.array(errs["tissue"]) - np.array(errs["tissue+NWU"]); rng = np.random.default_rng(84)
bs = [rng.choice(dif, len(dif)).mean() for _ in range(5000)]
add("I2", "LOPO: reduction in mean |log error| of penumbra lost when NWU is added", len(dif), dif.mean(), *np.percentile(bs, [2.5, 97.5]),
    2 * min(np.mean(np.array(bs) <= 0), np.mean(np.array(bs) >= 0)), f"tissue-only {np.mean(errs['tissue']):.3f} vs +NWU {np.mean(errs['tissue+NWU']):.3f}")
# NWU vs time, and patient-level outcome
t = D[["im2_nwu_pen_med", "onset_to_imaging_min"]].dropna(); r_, p_ = stats.spearmanr(t.iloc[:, 0], t.iloc[:, 1])
add("I2", "Spearman penumbral NWU vs onset-to-imaging time", len(t), r_, np.nan, np.nan, p_)
t = D[["im2_nwu_ctrl_med", "onset_to_imaging_min"]].dropna(); r_, p_ = stats.spearmanr(t.iloc[:, 0], t.iloc[:, 1])
add("I2", "Spearman control-tissue NWU vs onset-to-imaging time (negative control)", len(t), r_, np.nan, np.nan, p_)
D["nwu_pen2"] = D.im2_nwu_pen_med / 2
mo, n2 = ordm(D, ["nwu_pen2"]); b, se = mo.params["nwu_pen2"], mo.bse["nwu_pen2"]
add("I2", "3-month mRS common OR per 2% penumbral NWU (adjusted)", n2, np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), mo.pvalues["nwu_pen2"])
add("I2", "penumbral vs control-tissue NWU, median (patients)", int(D.im2_nwu_pen_med.notna().sum()), D.im2_nwu_pen_med.median(), D.im2_nwu_ctrl_med.median(),
    np.nan, stats.wilcoxon(D.dropna(subset=["im2_nwu_pen_med", "im2_nwu_ctrl_med"]).im2_nwu_pen_med, D.dropna(subset=["im2_nwu_pen_med", "im2_nwu_ctrl_med"]).im2_nwu_ctrl_med).pvalue,
    "estimate = penumbra median, lo = control median")

# ---------------------------------------------------------------- FDR across I1/I2 primaries
pv = np.array([pI1, pI2]); q = np.minimum(1, pv * 2 / (np.argsort(np.argsort(pv)) + 1))
add("FDR", "I1 primary (CTA leptomeningeal index)", np.nan, np.nan, np.nan, np.nan, pI1, f"q {q[0]:.3f}")
add("FDR", "I2 primary (penumbral NWU)", np.nan, np.nan, np.nan, np.nan, pI2, f"q {q[1]:.3f}")
res = pd.DataFrame(rows)
res.to_csv(os.path.join(PROJ, "results", "paper2_imaging_all.csv"), index=False)
D.drop(columns=[c for c in D.columns if c.startswith("v1_")]).to_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv"), index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 110)
print(res.round(4).to_string(index=False))
