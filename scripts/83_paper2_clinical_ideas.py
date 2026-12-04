"""Paper 2 addendum A (plan: results/paper2_fingerprint_plan.md, Addendum A, written 2026-12-02 before running). Exploratory.
A1 time-exchange rate of eTICI 3 vs 2c (HeadSOAR clinical; ISLES tissue analogue)
A2 symptomatic ICH after eTICI 2c (HeadSOAR)
A3 glucose x eTICI 2c (HeadSOAR mRS / 7-day NIHSS; ISLES penumbra lost)
A4 randomised head position x incomplete reperfusion on 7-day NIHSS, malignant edema, sICH (HeadSOAR)
Output: results/paper2_clinical_ideas.csv"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.miscmodels.ordinal_model import OrderedModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from po_fast import po_fit

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(83)
rows = []


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})


h = pd.read_excel(os.path.expanduser("~/Downloads/HeadSOAR/HeadSOAR_deidentified_participant_level_dataset.xlsx"))
h = h[h.ETICI.isin([1, 2, 3])].copy()
h["is2c"] = (h.ETICI == 2).astype(int); h["is2b"] = (h.ETICI == 1).astype(int); h["incomplete"] = (h.ETICI < 3).astype(int)
h["t_h"] = h.OTREPERF / 60; h["male"] = h.SEX.astype(str).str.upper().str[0].isin(["M", "1"]).astype(int)
h["occ_m1"] = (h.OCCLOCL == 1).astype(int); h["occ_m2"] = (h.OCCLOCL == 2).astype(int)
h["flat"] = (h.GROUP == 0).astype(int)
A = ["AGE", "male", "NIHSSBL", "ASPCTBL", "IVT", "occ_m1", "occ_m2", "ANESTH", "GROUP"]
K = h[h.ETICI.isin([2, 3])].dropna(subset=["MRS3M", "t_h"] + A).reset_index(drop=True)


def ord_m(D, cols):
    return OrderedModel(D.MRS3M.astype(int).values, D[cols].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=5000)


# ================================================================ A1 exchange rate
m = ord_m(K, ["is2c", "t_h"] + A)
b2c, bh = m.params["is2c"], m.params["t_h"]
X = K[["is2c", "t_h"] + A].astype(float).values; y = K.MRS3M.astype(int).values
b0, _, par, _ = po_fit(X, y, K=7)
mins, ors2c, orsh = [], [], []
for _ in range(2000):
    i = rng.integers(0, len(y), len(y)); bb, _, _, ok = po_fit(X[i], y[i], K=7, start=par)
    if ok:
        ors2c.append(bb[0]); orsh.append(bb[1])
        if bb[1] > 0:
            mins.append(60 * bb[0] / bb[1])
mins = np.array(mins)
add("A1", "HeadSOAR: common OR per hour onset-to-reperfusion (adjusted, 2c/3 set)", len(K), np.exp(bh), *np.exp(np.percentile(orsh, [2.5, 97.5])), m.pvalues["t_h"])
add("A1", "HeadSOAR: eTICI 2c vs 3 common OR (same model)", len(K), np.exp(b2c), *np.exp(np.percentile(ors2c, [2.5, 97.5])), m.pvalues["is2c"])
add("A1", "HeadSOAR: minutes of delay equivalent to ending at eTICI 2c instead of 3", len(K), 60 * b2c / bh, *np.percentile(mins, [2.5, 97.5]), np.nan,
    f"bootstrap draws with positive time slope: {len(mins)} of {len(orsh)}; percentile CI")
# 2b vs 3 for context (all grades)
K3 = h.dropna(subset=["MRS3M", "t_h"] + A).reset_index(drop=True)
m3 = ord_m(K3, ["is2b", "is2c", "t_h"] + A)
add("A1", "HeadSOAR: minutes of delay equivalent to eTICI 2b instead of 3 (point estimate)", len(K3), 60 * m3.params["is2b"] / m3.params["t_h"], np.nan, np.nan, np.nan,
    f"OR 2b {np.exp(m3.params['is2b']):.2f}, per hour {np.exp(m3.params['t_h']):.3f}")
# ISLES tissue analogue
d = pd.read_csv(os.path.join(PROJ, "local_only", "isles_v3_dataset.csv")); d["tici"] = d.tici.astype(str).str.replace(".0", "", regex=False)
I = d[d.tici.isin(["2c", "3"])].copy(); I["is2c"] = (I.tici == "2c").astype(int); I["t_h"] = I.onset_to_recan_min / 60
I = I.dropna(subset=["l_pen_lost_cov_ml", "l_core_ml", "l_hyp_ml", "age", "nihss", "t_h"]).reset_index(drop=True)
mi = smf.ols("l_pen_lost_cov_ml ~ is2c + t_h + l_core_ml + l_hyp_ml + age + nihss", data=I).fit(cov_type="HC1")
add("A1", "ISLES: log penumbra lost per hour onset-to-recanalisation (ratio of mL+1)", len(I), np.exp(mi.params["t_h"]), *np.exp(mi.conf_int().loc["t_h"]).values,
    mi.pvalues["t_h"], "minutes-equivalent reported only if > 1 (pre-specified rule)")
if mi.params["t_h"] > 0:
    bm = []
    for _ in range(2000):
        Ib = I.iloc[rng.integers(0, len(I), len(I))]
        if Ib.is2c.sum() < 3:
            continue
        pb = smf.ols("l_pen_lost_cov_ml ~ is2c + t_h + l_core_ml + l_hyp_ml + age + nihss", data=Ib).fit().params
        if pb["t_h"] > 0:
            bm.append(60 * pb["is2c"] / pb["t_h"])
    add("A1", "ISLES: minutes of delay equivalent to ending at eTICI 2c instead of 3 (tissue)", len(I), 60 * mi.params["is2c"] / mi.params["t_h"],
        *np.percentile(bm, [2.5, 97.5]), np.nan, f"bootstrap draws with positive time slope: {len(bm)} of 2000; percentile CI")

# ================================================================ A2 sICH after 2c
S = h.dropna(subset=["SICH"] + A + ["t_h"]).reset_index(drop=True)
adjs = " + ".join(A + ["t_h"])
for lab, extra, D in [("adjusted", "", S), ("+ admission SBP, glucose, AF", " + SBPBL + GLUCBL + MHAFIB", S.dropna(subset=["GLUCBL"]))]:
    ms = smf.logit(f"SICH ~ is2b + is2c + {adjs}{extra}", data=D).fit(disp=0)
    for v, g in [("is2c", "2c"), ("is2b", "2b")]:
        add("A2", f"sICH OR eTICI {g} vs 3 ({lab})", len(D), np.exp(ms.params[v]), *np.exp(ms.conf_int().loc[v]).values, ms.pvalues[v],
            f"sICH rate 2b {100 * D[D.ETICI == 1].SICH.mean():.1f}%, 2c {100 * D[D.ETICI == 2].SICH.mean():.1f}%, 3 {100 * D[D.ETICI == 3].SICH.mean():.1f}%")
for out in ["ANYICH", "MLCEREDE"]:
    D = h.dropna(subset=[out] + A + ["t_h"])
    mo = smf.logit(f"{out} ~ is2b + is2c + {adjs}", data=D).fit(disp=0)
    add("A2", f"{out} OR eTICI 2c vs 3 (adjusted)", len(D), np.exp(mo.params["is2c"]), *np.exp(mo.conf_int().loc["is2c"]).values, mo.pvalues["is2c"])
D = S[S.ETICI.isin([2, 3])]
m1 = smf.logit(f"SICH ~ is2c * IVT + {' + '.join(a for a in A + ['t_h'] if a != 'IVT')}", data=D).fit(disp=0)
add("A2", "sICH: 2c x IV thrombolysis interaction (ratio of ORs)", len(D), np.exp(m1.params["is2c:IVT"]), *np.exp(m1.conf_int().loc["is2c:IVT"]).values,
    m1.pvalues["is2c:IVT"], f"2c OR without IVT {np.exp(m1.params['is2c']):.2f}, with IVT {np.exp(m1.params['is2c'] + m1.params['is2c:IVT']):.2f}")
pA2 = m1.pvalues["is2c:IVT"]

# ================================================================ A3 glucose x 2c
G = K.dropna(subset=["GLUCBL"]).copy(); G["ix"] = G.is2c * G.GLUCBL
mg1 = ord_m(G, ["is2c", "GLUCBL", "ix", "t_h"] + A); mg0 = ord_m(G, ["is2c", "GLUCBL", "t_h"] + A)
pA3 = stats.chi2.sf(2 * (mg1.llf - mg0.llf), 1)
add("A3", "HeadSOAR mRS: 2c x glucose (ratio of common ORs per 1 mmol/L)", len(G), np.exp(mg1.params["ix"]), np.exp(mg1.params["ix"] - 1.96 * mg1.bse["ix"]),
    np.exp(mg1.params["ix"] + 1.96 * mg1.bse["ix"]), pA3, "LR test")
cv = mg1.cov_params()
for gl in [6, 8, 11]:
    e = mg1.params["is2c"] + gl * mg1.params["ix"]; v = cv.loc["is2c", "is2c"] + gl * gl * cv.loc["ix", "ix"] + 2 * gl * cv.loc["is2c", "ix"]
    add("A3", f"HeadSOAR mRS: eTICI 2c vs 3 common OR at glucose {gl} mmol/L", len(G), np.exp(e), np.exp(e - 1.96 * v ** .5), np.exp(e + 1.96 * v ** .5), 2 * stats.norm.sf(abs(e / v ** .5)))
mn = smf.ols(f"np.log1p(NIHSS7D) ~ is2c * GLUCBL + t_h + {' + '.join(A)}", data=G).fit(cov_type="HC1")
add("A3", "HeadSOAR 7-day NIHSS: 2c x glucose (ratio per 1 mmol/L)", len(G), np.exp(mn.params["is2c:GLUCBL"]), *np.exp(mn.conf_int().loc["is2c:GLUCBL"]).values, mn.pvalues["is2c:GLUCBL"])
gi = pd.read_csv(os.path.join(PROJ, "local_only", "isles_baseline_clinical.csv"))[["subject_id", "Glucose"]]
J = d[d.tici.isin(["2c", "3"])].merge(gi, on="subject_id", how="left"); J["is2c"] = (J.tici == "2c").astype(int)
J["glu_mmol"] = J.Glucose.where(J.Glucose > 20) / 18.0
J = J.dropna(subset=["l_pen_lost_cov_ml", "l_core_ml", "l_hyp_ml", "age", "nihss", "glu_mmol"])
mj = smf.ols("l_pen_lost_cov_ml ~ is2c * glu_mmol + l_core_ml + l_hyp_ml + age + nihss", data=J).fit(cov_type="HC1")
add("A3", "ISLES penumbra lost: 2c x glucose (ratio of mL+1 per 1 mmol/L)", len(J), np.exp(mj.params["is2c:glu_mmol"]), *np.exp(mj.conf_int().loc["is2c:glu_mmol"]).values,
    mj.pvalues["is2c:glu_mmol"], f"{int(J.is2c.sum())} eTICI 2c; glucose perturbed +/-5% in the public data")

# ================================================================ A4 randomised head position x incomplete reperfusion
Aa = [a for a in A if a != "GROUP"] + ["t_h"]
pA4 = []
for out, kind in [("NIHSS7D", "ols"), ("MLCEREDE", "logit"), ("SICH", "logit"), ("MRS3M", "ord")]:
    D = h.dropna(subset=[out] + Aa).reset_index(drop=True); D["ix"] = D.flat * D.incomplete
    if kind == "ols":
        mm = smf.ols(f"np.log1p({out}) ~ flat * incomplete + {' + '.join(Aa)}", data=D).fit(cov_type="HC1"); key = "flat:incomplete"
        b, lo, hi, p = mm.params[key], *mm.conf_int().loc[key].values, mm.pvalues[key]; bf, bfi = mm.params["flat"], mm.params["flat"] + mm.params[key]
    elif kind == "logit":
        mm = smf.logit(f"{out} ~ flat * incomplete + {' + '.join(Aa)}", data=D).fit(disp=0); key = "flat:incomplete"
        b, lo, hi, p = mm.params[key], *mm.conf_int().loc[key].values, mm.pvalues[key]; bf, bfi = mm.params["flat"], mm.params["flat"] + mm.params[key]
    else:
        D2 = D.copy(); m1_ = ord_m(D2.rename(columns={}), ["flat", "incomplete", "ix"] + Aa); m0_ = ord_m(D2, ["flat", "incomplete"] + Aa)
        b, se = m1_.params["ix"], m1_.bse["ix"]; lo, hi = b - 1.96 * se, b + 1.96 * se; p = stats.chi2.sf(2 * (m1_.llf - m0_.llf), 1)
        bf, bfi = m1_.params["flat"], m1_.params["flat"] + b
    if out != "MRS3M":
        pA4.append(p)
    add("A4", f"flat vs elevated x incomplete (2b-2c) reperfusion: {out} (ratio{' of ORs' if kind != 'ols' else ''})", len(D), np.exp(b), np.exp(lo), np.exp(hi), p,
        f"flat effect after eTICI 3 {np.exp(bf):.2f}; after 2b-2c {np.exp(bfi):.2f}" + ("; already published (mRS subgroup)" if out == "MRS3M" else ""))

# ================================================================ BH-FDR across A2-A4 interaction tests (A1 is an estimate)
fam = [("A2 sICH 2c x IVT", pA2), ("A3 glucose x 2c (mRS)", pA3)] + [(f"A4 head position x incomplete ({o})", p) for o, p in zip(["NIHSS7D", "MLCEREDE", "SICH"], pA4)]
pv = np.array([p for _, p in fam]); o = np.argsort(pv); q = np.empty(len(pv)); cm = 1.0
for r_, i in list(enumerate(o))[::-1]:
    cm = min(cm, pv[i] * len(pv) / (r_ + 1)); q[i] = cm
for (nm, p_), q_ in zip(fam, q):
    add("FDR", nm, np.nan, np.nan, np.nan, np.nan, p_, f"q {q_:.3f}")

res = pd.DataFrame(rows)
res.to_csv(os.path.join(PROJ, "results", "paper2_clinical_ideas.csv"), index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 95)
print(res.round(4).to_string(index=False))
