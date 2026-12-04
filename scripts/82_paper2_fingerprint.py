"""Paper 2: voxel-level tissue fingerprint of eTICI 2c vs 3 (plan: results/paper2_fingerprint_plan.md, 2026-12-02).
Input: kaggle/isles_fp/full/fp_cells.csv (voxel counts per patient x Tmax x rCBF x depth x distance-from-core x in-hypoperfusion
cell, ipsilateral and contralateral) and fp_subject.csv; clinical/QC from local_only/isles_v3_dataset.csv.
P1  2c x Tmax severity on penumbral infarction (binomial GLM, patient-clustered SEs; patient-level permutation of TICI)
S1  2c x superficial depth;  S2  2c x distance from core;  S3 fragmentation;  S5 value-of-eTICI-3 model (LOPO);  S7 negative
control (contralateral). Sensitivity for P1/S1 as in the plan. Output: results/paper2_fingerprint.csv,
results/paper2_value_tici3.csv (per-patient counterfactuals, no identifiers beyond the public ISLES subject code)."""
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
FP = os.path.join(PROJ, "kaggle", "isles_fp", "full")
cells = pd.read_csv(os.path.join(FP, "fp_cells.csv"))
subj = pd.read_csv(os.path.join(FP, "fp_subject.csv"))
clin = pd.read_csv(os.path.join(PROJ, "local_only", "isles_v3_dataset.csv"))
clin["tici"] = clin.tici.astype(str).str.replace(".0", "", regex=False)
fpcols = [c for c in subj.columns if c.startswith("fp_")] + ["subject_id", "vox_ml"]
P = clin.merge(subj[fpcols], on="subject_id", how="inner", suffixes=("", "_fp"))
P = P[P.tici.isin(["2c", "3"])].copy()
P["is2c"] = (P.tici == "2c").astype(int); P["t_h"] = P.onset_to_recan_min / 60
P["qc_flag"] = (P.side == "bilateral") | P.side_src.astype(str).str.startswith("conflict") | (P.contra_frac > 0.5)
P["agez"] = (P.age - P.age.mean()) / P.age.std(); P["nihz"] = (P.nihss - P.nihss.mean()) / P.nihss.std()
P["corez"] = (P.l_core_ml - P.l_core_ml.mean()) / P.l_core_ml.std()
P["tz"] = (P.t_h - P.t_h.mean()) / P.t_h.std()
TMID = {2: 7, 3: 9, 4: 12, 5: 17, 6: 24}
DMID = {1: 2.5, 2: 7.5, 3: 15, 4: 30}
rows = []
rng = np.random.default_rng(2026)


def add(analysis, n, est, lo, hi, p, note=""):
    rows.append({"analysis": analysis, "n_patients": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})


def glm(df, terms, weights=None):
    X = sm.add_constant(df[terms].astype(float))
    y = np.column_stack([df.k.values, (df.n - df.k).values])
    return sm.GLM(y, X, family=sm.families.Binomial(), var_weights=weights).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]})


# ---------------------------------------------------------------- penumbral voxel table (v3 penumbra = in hypoperfusion, not core)
pen = cells[(cells.side == "ipsi") & (cells.in_hyp == 1) & (cells.dcore_bin > 0) & (cells.tmax_bin >= 2)]
pen = pen[pen.subject_id.isin(P.subject_id)]


def agg(by, src=pen):
    a = src.groupby(["subject_id"] + by, as_index=False).agg(n=("n_vox", "sum"), k=("n_inf", "sum"))
    return a.merge(P[["subject_id", "is2c", "agez", "nihz", "corez", "tz", "t_h", "qc_flag"]], on="subject_id")


ADJ_T = ["agez", "nihz", "corez", "tz"]; ADJ = ["agez", "nihz", "corez"]

# ---------------------------------------------------------------- P1
T = agg(["tmax_bin"]); T["l2t"] = np.log2(T.tmax_bin.map(TMID)); T["l2tc"] = T.l2t - np.log2(10); T["ix"] = T.is2c * T.l2tc


def p1(df, adj, label, perm=0, weights=None):
    df = df.dropna(subset=adj)
    if isinstance(weights, str) and weights == "equal":   # each patient contributes equal total weight
        weights = 1e4 / df.groupby("subject_id").n.transform("sum").values
    m = glm(df, ["is2c", "l2tc", "ix"] + adj, weights)
    b, se = m.params["ix"], m.bse["ix"]; npat = df.subject_id.nunique()
    note = f"{int(df.drop_duplicates('subject_id').is2c.sum())} eTICI 2c; 2c OR at Tmax 10 s {np.exp(m.params['is2c']):.2f}"
    pp = np.nan
    if perm:
        lab = df.drop_duplicates("subject_id")[["subject_id", "is2c"]].reset_index(drop=True); z0 = abs(b / se); c = 0
        for _ in range(perm):
            sh = dict(zip(lab.subject_id, rng.permutation(lab.is2c.values)))
            dp = df.copy(); dp["is2c"] = dp.subject_id.map(sh); dp["ix"] = dp.is2c * dp.l2tc
            mp = glm(dp, ["is2c", "l2tc", "ix"] + adj)
            c += abs(mp.params["ix"] / mp.bse["ix"]) >= z0
        pp = (c + 1) / (perm + 1); note += f"; permutation P {pp:.4f} ({perm})"
    add(f"P1 {label}: 2c x Tmax, ratio of ORs per doubling of Tmax", npat, np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), m.pvalues["ix"], note)
    return m


m_p1 = p1(T, ADJ_T, "PRIMARY (complete case, adjusted incl. time)", perm=5000)
# Tmax-specific 2c ORs from the primary model
cv = m_p1.cov_params()
for tb, mid in TMID.items():
    x = np.log2(mid) - np.log2(10); e = m_p1.params["is2c"] + x * m_p1.params["ix"]
    v = cv.loc["is2c", "is2c"] + x * x * cv.loc["ix", "ix"] + 2 * x * cv.loc["is2c", "ix"]
    add(f"P1 eTICI 2c vs 3 OR for penumbral infarction, Tmax bin {mid} s", T.dropna(subset=ADJ_T).subject_id.nunique(), np.exp(e),
        np.exp(e - 1.96 * v ** .5), np.exp(e + 1.96 * v ** .5), 2 * stats.norm.sf(abs(e / v ** .5)))
# observed infarct proportion by grade and Tmax bin (pooled voxels; descriptive)
for g in [0, 1]:
    for tb, mid in TMID.items():
        s = T[(T.is2c == g) & (T.tmax_bin == tb)]
        add(f"descriptive: penumbral infarct %, eTICI {'2c' if g else '3'}, Tmax ~{mid} s", s.subject_id.nunique(), 100 * s.k.sum() / s.n.sum(),
            np.nan, np.nan, np.nan, f"{s.n.sum()} voxels")
# sensitivity
p1(T, ADJ, "sensitivity: no time term (all patients)")
p1(T[~T.qc_flag], ADJ_T, "sensitivity: excluding QC flags")
p1(T[T.tmax_bin <= 5], ADJ_T, "sensitivity: Tmax 6-20 s only")
Tr = agg(["tmax_bin"], pen[pen.rcbf_bin >= 2]); Tr["l2tc"] = np.log2(Tr.tmax_bin.map(TMID)) - np.log2(10); Tr["ix"] = Tr.is2c * Tr.l2tc
p1(Tr, ADJ_T, "sensitivity: penumbra restricted to rCBF >= 0.50")
p1(T, ADJ_T, "sensitivity: each patient weighted equally", weights="equal")
loo = []
Tc = T.dropna(subset=ADJ_T)
for s in Tc.subject_id.unique():
    m = glm(Tc[Tc.subject_id != s], ["is2c", "l2tc", "ix"] + ADJ_T); loo.append(np.exp(m.params["ix"]))
add("P1 sensitivity: leave-one-patient-out range (ratio of ORs)", Tc.subject_id.nunique(), np.median(loo), min(loo), max(loo), np.nan)

# ---------------------------------------------------------------- S1 depth (superficial = depth < 8 mm)
pen2 = pen.copy(); pen2["sup"] = (pen2.depth_bin <= 1).astype(int)
S = agg(["tmax_bin", "sup"], pen2); S["l2tc"] = np.log2(S.tmax_bin.map(TMID)) - np.log2(10); S["ix"] = S.is2c * S.sup
s1 = {}


def s1fit(df, adj, label):
    df = df.dropna(subset=adj); m = glm(df, ["is2c", "sup", "ix", "l2tc"] + adj); b, se = m.params["ix"], m.bse["ix"]
    add(f"S1 {label}: 2c x superficial (<8 mm), ratio of ORs", df.subject_id.nunique(), np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), m.pvalues["ix"],
        f"2c OR deep {np.exp(m.params['is2c']):.2f}; superficial {np.exp(m.params['is2c'] + b):.2f}")
    return m.pvalues["ix"]


s1["main"] = s1fit(S, ADJ_T, "adjusted incl. time")
s1fit(S, ADJ, "sensitivity: no time term")
s1fit(S[~S.qc_flag], ADJ_T, "sensitivity: excluding QC flags")
for g in [0, 1]:
    for sp in [0, 1]:
        s = S[(S.is2c == g) & (S.sup == sp)]
        add(f"descriptive: penumbral infarct %, eTICI {'2c' if g else '3'}, {'superficial' if sp else 'deep'}", s.subject_id.nunique(),
            100 * s.k.sum() / s.n.sum(), np.nan, np.nan, np.nan)

# ---------------------------------------------------------------- S2 distance from core
D2 = agg(["dcore_bin", "tmax_bin"]); D2["l2d"] = np.log2(D2.dcore_bin.map(DMID)) - np.log2(10)
D2["l2tc"] = np.log2(D2.tmax_bin.map(TMID)) - np.log2(10); D2["ix"] = D2.is2c * D2.l2d
has_core = P.set_index("subject_id").core_ml > 0.3


def s2fit(df, label):
    df = df.dropna(subset=ADJ_T); m = glm(df, ["is2c", "l2d", "ix", "l2tc"] + ADJ_T); b, se = m.params["ix"], m.bse["ix"]
    add(f"S2 {label}: 2c x distance from core, ratio of ORs per doubling of distance", df.subject_id.nunique(), np.exp(b), np.exp(b - 1.96 * se),
        np.exp(b + 1.96 * se), m.pvalues["ix"])
    return m.pvalues["ix"]


s2p = s2fit(D2, "adjusted incl. time")
s2fit(D2[D2.subject_id.map(has_core).fillna(False)], "sensitivity: patients with core > 0.3 mL")

# ---------------------------------------------------------------- S3 fragmentation
F = P.dropna(subset=["l_core_ml", "l_hyp_ml", "age", "nihss", "t_h"]).copy()
nb = smf.glm("fp_n_comp ~ is2c + l_core_ml + l_hyp_ml + age + nihss + t_h", data=F, family=sm.families.NegativeBinomial(alpha=1.0)).fit(cov_type="HC1")
add("S3 number of infarct components (>= 0.05 mL), rate ratio 2c vs 3", len(F), np.exp(nb.params["is2c"]), *np.exp(nb.conf_int().loc["is2c"]).values, nb.pvalues["is2c"],
    f"median 2c {F[F.is2c == 1].fp_n_comp.median():.0f} vs 3 {F[F.is2c == 0].fp_n_comp.median():.0f}")
m = smf.ols("l_final_outside_hyp_cov_ml ~ is2c + l_core_ml + l_hyp_ml + age + nihss + t_h", data=F).fit(cov_type="HC1")
add("S3 infarct outside baseline hypoperfusion, ratio of (mL+1) 2c vs 3", len(F), np.exp(m.params["is2c"]), *np.exp(m.conf_int().loc["is2c"]).values, m.pvalues["is2c"])
F["l_nonlargest"] = np.log1p(F.fp_nonlargest_ml)
m = smf.ols("l_nonlargest ~ is2c + l_core_ml + l_hyp_ml + age + nihss + t_h", data=F).fit(cov_type="HC1")
add("S3 infarct volume outside the largest component, ratio of (mL+1) 2c vs 3", len(F), np.exp(m.params["is2c"]), *np.exp(m.conf_int().loc["is2c"]).values, m.pvalues["is2c"])
s3p = nb.pvalues["is2c"]

# ---------------------------------------------------------------- S7 negative control: contralateral hemisphere
C = cells[(cells.side == "contra") & cells.subject_id.isin(P.subject_id)].groupby("subject_id", as_index=False).agg(n=("n_vox", "sum"), k=("n_inf", "sum"))
C = C.merge(P[["subject_id", "is2c", "agez", "nihz", "corez", "tz"]], on="subject_id").dropna()
m = glm(C, ["is2c"] + ADJ_T)
add("S7 negative control: contralateral infarct proportion, OR 2c vs 3", len(C), np.exp(m.params["is2c"]), *np.exp(m.conf_int().loc["is2c"]).values, m.pvalues["is2c"], "expected null")

# ---------------------------------------------------------------- BH-FDR across S1-S4 (S4 from script 81)
s4 = pd.read_csv(os.path.join(PROJ, "results", "paper2_time_value.csv"))
s4p = s4[s4.analysis.str.startswith("penumbra lost: 2c x time, ratio per hour (pre-specified")].p.iloc[0]
pv = np.array([s1["main"], s2p, s3p, s4p]); o = np.argsort(pv); q = np.empty(4); cm = 1.0
for r_, i in list(enumerate(o))[::-1]:
    cm = min(cm, pv[i] * 4 / (r_ + 1)); q[i] = cm
for nm, p_, q_ in zip(["S1 depth", "S2 distance from core", "S3 fragmentation", "S4 time"], pv, q):
    add(f"FDR family S1-S4: {nm}", np.nan, np.nan, np.nan, np.nan, p_, f"q {q_:.3f}")

# ---------------------------------------------------------------- S5 value of eTICI 3 (leave-one-patient-out)
hyp = cells[(cells.side == "ipsi") & (cells.in_hyp == 1) & (cells.tmax_bin >= 2) & cells.subject_id.isin(P.subject_id)].copy()
hyp["sup"] = (hyp.depth_bin <= 1).astype(int); hyp["core"] = (hyp.dcore_bin == 0).astype(int)
H = hyp.groupby(["subject_id", "tmax_bin", "rcbf_bin", "sup", "core"], as_index=False).agg(n=("n_vox", "sum"), k=("n_inf", "sum"))
H = H.merge(P[["subject_id", "is2c", "vox_ml", "agez", "nihz", "tz"]], on="subject_id")
H["l2tc"] = np.log2(H.tmax_bin.map(TMID)) - np.log2(10)
Xcat = pd.get_dummies(H[["tmax_bin", "rcbf_bin"]].astype(str), drop_first=True).astype(float)
H = pd.concat([H, Xcat], axis=1)
base = list(Xcat.columns) + ["sup", "core"]
H["ix_t"] = H.is2c * H.l2tc; H["ix_s"] = H.is2c * H.sup
spec = {"tissue only": base, "tissue + TICI": base + ["is2c", "ix_t", "ix_s"]}


def fitpred(train, test, terms):
    X = sm.add_constant(train[terms].astype(float), has_constant="add")
    y = np.column_stack([train.k.values, (train.n - train.k).values])
    m = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    Xt = sm.add_constant(test[terms].astype(float), has_constant="add")
    return m, m.predict(Xt) * test.n.values


out = []
for s in H.subject_id.unique():
    tr, te = H[H.subject_id != s], H[H.subject_id == s]
    rec = {"subject_id": s, "is2c": int(te.is2c.iloc[0]), "obs_ml": te.k.sum() * te.vox_ml.iloc[0]}
    for nm, terms in spec.items():
        m, pred = fitpred(tr, te, terms); rec[f"pred_{nm}"] = pred.sum() * te.vox_ml.iloc[0]
        if nm == "tissue + TICI":
            for g in [0, 1]:
                tg = te.copy(); tg["is2c"] = g; tg["ix_t"] = g * tg.l2tc; tg["ix_s"] = g * tg.sup
                rec[f"cf_{'2c' if g else '3'}_ml"] = (m.predict(sm.add_constant(tg[terms].astype(float), has_constant="add")) * tg.n.values).sum() * te.vox_ml.iloc[0]
    out.append(rec)
V = pd.DataFrame(out)
V["delta_ml"] = V.cf_2c_ml - V.cf_3_ml
err = {nm: np.abs(np.log1p(V[f"pred_{nm}"]) - np.log1p(V.obs_ml)) for nm in spec}
dif = (err["tissue only"] - err["tissue + TICI"]).values
bs = [rng.choice(dif, len(dif)).mean() for _ in range(5000)]
add("S5 LOPO: mean |log error| reduction from adding TICI terms (tissue-only minus tissue+TICI)", len(V), dif.mean(), *np.percentile(bs, [2.5, 97.5]),
    2 * min(np.mean(np.array(bs) <= 0), np.mean(np.array(bs) >= 0)), f"mean |log err| tissue-only {err['tissue only'].mean():.3f}, +TICI {err['tissue + TICI'].mean():.3f}")
for nm in spec:
    r_, p_ = stats.spearmanr(V[f"pred_{nm}"], V.obs_ml)
    add(f"S5 LOPO Spearman, predicted vs observed infarct-in-hypoperfusion ({nm})", len(V), r_, np.nan, np.nan, p_)
# counterfactual: mL attributable to 2c among the 2c patients, and its admission correlate
V2 = V[V.is2c == 1]
add("S5 mL of tissue attributable to eTICI 2c (vs counterfactual eTICI 3), median among 2c patients", len(V2), V2.delta_ml.median(),
    V2.delta_ml.quantile(.25), V2.delta_ml.quantile(.75), np.nan, f"> 5 mL in {int((V2.delta_ml > 5).sum())}, > 10 mL in {int((V2.delta_ml > 10).sum())} of {len(V2)}")
sev = cells[(cells.side == "ipsi") & (cells.in_hyp == 1) & (cells.dcore_bin > 0) & (cells.tmax_bin >= 4)].groupby("subject_id").n_vox.sum()
V["severe_pen_ml"] = V.subject_id.map(sev).fillna(0) * V.subject_id.map(P.set_index("subject_id").vox_ml)
V["pen_ml"] = V.subject_id.map(P.set_index("subject_id").pen_cov_ml)
for x in ["severe_pen_ml", "pen_ml"]:
    r_, p_ = stats.spearmanr(V[x], V.delta_ml)
    add(f"S5 exploratory: Spearman of counterfactual mL vs admission {x}", len(V), r_, np.nan, np.nan, p_)
# disability: proportional-odds mRS on log final infarct (ISLES, all with final infarct), then common OR implied by delta_ml
A = clin.dropna(subset=["mrs90", "l_final_cov_ml", "age", "nihss"])
mo = OrderedModel(A.mrs90.astype(int).values, A[["l_final_cov_ml", "age", "nihss"]].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=5000)
bF = mo.params["l_final_cov_ml"]
fin = V2.subject_id.map(P.set_index("subject_id").final_cov_ml)
impl = np.exp(bF * (np.log1p(fin) - np.log1p((fin - V2.delta_ml).clip(lower=0))))
add("S5 implied common OR for worse mRS (eTICI 2c vs counterfactual 3), median across 2c patients", len(V2), impl.median(), impl.quantile(.25), impl.quantile(.75), np.nan,
    f"mRS OR per log1p mL final infarct {np.exp(bF):.2f} (n = {len(A)})")
V.to_csv(os.path.join(PROJ, "results", "paper2_value_tici3.csv"), index=False)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(PROJ, "results", "paper2_fingerprint.csv"), index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 100)
print(res.round(4).to_string(index=False))
