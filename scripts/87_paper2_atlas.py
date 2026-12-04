"""Paper 2 atlas-space analyses on all ISLES'24 patients (plan: results/paper2_fingerprint_plan.md, Addendum C, 2026-12-02).
C1 location vs volume for 3-month mRS (LOPO ridge proportional odds, ordinal concordance, paired bootstrap)
C2 'eloquent penumbra': admission penumbra weighted by nested C1 regional weights vs penumbra volume
C3 infarct severity: follow-up rADC; eTICI 2c vs 3 and -> mRS beyond infarct volume
C4 brain frailty: CSF fraction, contralateral WM-cortex HU difference -> penumbral infarction and mRS
Regional volumes: MNI regional share of each mask x native volume (MNI volumes are inflated by template size).
QC: MNI brain Dice >= 0.80 for MNI-based measures. Output: results/paper2_atlas.csv"""
import glob
import json
import os
import sys
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.optimize import minimize
from statsmodels.miscmodels.ordinal_model import OrderedModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from po_fast import po_nll, _cuts

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AT = os.path.join(PROJ, "kaggle", "isles_atlas", "full")
S = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(AT, "c*", "at_subject.csv")))], ignore_index=True).drop_duplicates("subject_id")
R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(AT, "c*", "at_regions.csv")))], ignore_index=True)
LAB = json.load(open(sorted(glob.glob(os.path.join(AT, "c*", "atlas_labels.json")))[0]))
D = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv"))
D = D.merge(S[["subject_id"] + [c for c in S.columns if c.startswith("at_")]], on="subject_id", how="left")
D["qc_mni"] = D.at_qc_brain_dice >= 0.80
D["is2c"] = np.where(D.tici == "2c", 1, np.where(D.tici == "3", 0, np.nan)); D["t_h"] = D.onset_to_recan_min / 60
rows = []
rng = np.random.default_rng(87)


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})


add("data", "patients with atlas extraction / MNI QC pass (Dice >= 0.80)", len(S), int(D.qc_mni.sum()), D.at_qc_brain_dice.median(), np.nan, np.nan, "lo = median Dice")

# ---------------------------------------------------------------- regional features (ipsilateral; native-scaled)
R["name"] = [LAB[a][l] for a, l in zip(R.atlas, R.label)]
R = R[~R.name.str.contains("Cerebral Cortex")]                     # duplicates the cortical atlas
Ri = R[R.hemi == "ipsi"].copy()
tot = R.groupby("subject_id")[["fin_ml", "pen_ml"]].sum()
for k, nat in [("fin_ml", "final_cov_ml"), ("pen_ml", "pen_cov_ml")]:
    Ri[k + "_nat"] = Ri[k] / Ri.subject_id.map(tot[k]).replace(0, np.nan) * Ri.subject_id.map(D.set_index("subject_id")[nat])
Ri["key"] = Ri.atlas + ":" + Ri.label.astype(str)
FIN = Ri.pivot_table(index="subject_id", columns="key", values="fin_ml_nat", aggfunc="sum").fillna(0)
PEN = Ri.pivot_table(index="subject_id", columns="key", values="pen_ml_nat", aggfunc="sum").fillna(0)
names = Ri.drop_duplicates("key").set_index("key").name

# ---------------------------------------------------------------- penalised proportional odds (ridge on regional terms only)
K = 7


def fit_pen(X, y, pen_idx, lam):
    P = X.shape[1]
    cum = np.clip(np.array([(y <= j).mean() for j in range(K - 1)]), 1e-3, 1 - 1e-3); t0 = np.log(cum / (1 - cum))
    start = np.r_[np.zeros(P), t0[0], np.log(np.clip(np.diff(t0), 1e-3, None))]
    msk = np.zeros(len(start)); msk[pen_idx] = 1

    def f(par):
        nll, g = po_nll(par, X, y, K)
        return nll + lam * np.sum((par * msk) ** 2), g + 2 * lam * par * msk
    r = minimize(f, start, jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    return r.x[:P], _cuts(r.x[P:])


def cindex(lp, y):
    num = den = 0.0
    for i in range(len(y)):
        d = y[i] - y[i + 1:]; m = d != 0
        if not m.any():
            continue
        s = np.sign(lp[i] - lp[i + 1:][m]) * np.sign(d[m])
        num += (s > 0).sum() + 0.5 * (s == 0).sum(); den += m.sum()
    return num / den


def zcols(A, tr):
    mu, sd = A[tr].mean(0), A[tr].std(0); sd[sd == 0] = 1
    return (A - mu) / sd


def lopo(Xb, Xr, y, lams=(1.0, 4.0, 16.0)):
    """LOPO linear predictors: base model (unpenalised) and base + regional (ridge, lambda by inner 5-fold CV on deviance)."""
    n = len(y); lp_b, lp_r = np.zeros(n), np.zeros(n)
    for i in range(n):
        tr = np.ones(n, bool); tr[i] = False
        Xb_ = zcols(Xb, tr); b, _ = fit_pen(Xb_[tr], y[tr], [], 0.0); lp_b[i] = Xb_[i] @ b
        if Xr is None:
            continue
        XX = np.c_[Xb, Xr]; XX = zcols(XX, tr); pidx = list(range(Xb.shape[1], XX.shape[1]))
        idx = np.where(tr)[0]; folds = np.array_split(rng.permutation(idx), 5); best = None
        for lam in lams:
            dev = 0.0
            for fo in folds:
                tr2 = np.setdiff1d(idx, fo); bb, cc = fit_pen(XX[tr2], y[tr2], pidx, lam)
                dev += po_nll(np.r_[bb, cc[0], np.log(np.clip(np.diff(cc), 1e-6, None))], XX[fo], y[fo], K)[0]
            if best is None or dev < best[0]:
                best = (dev, lam)
        bb, _ = fit_pen(XX[tr], y[tr], pidx, best[1]); lp_r[i] = XX[i] @ bb
    return lp_b, lp_r


def boot_diff(lp1, lp2, y, B=2000):
    d0 = cindex(lp2, y) - cindex(lp1, y); ds = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y)); ds.append(cindex(lp2[i], y[i]) - cindex(lp1[i], y[i]))
    ds = np.array(ds)
    return d0, np.percentile(ds, 2.5), np.percentile(ds, 97.5), 2 * min(np.mean(ds <= 0), np.mean(ds >= 0))


# ---------------------------------------------------------------- C1
E = D[D.qc_mni].dropna(subset=["mrs90", "age", "nihss", "final_cov_ml"]).set_index("subject_id")
E = E[E.index.isin(FIN.index)]
F = FIN.loc[E.index]; keep = [c for c in F.columns if (F[c] > 0.05).sum() >= 10]
y = E.mrs90.astype(int).values
Xb = np.c_[E.age, E.nihss, np.log1p(E.final_cov_ml)]; Xr = np.log1p(F[keep].values)
lp_b, lp_r = lopo(Xb, Xr, y)
d0, lo, hi, p = boot_diff(lp_b, lp_r, y)
add("C1", f"PRIMARY C1: LOPO ordinal C, base vs base + {len(keep)} regional infarct volumes (difference)", len(y), d0, lo, hi, p,
    f"C base {cindex(lp_b, y):.3f}; + location {cindex(lp_r, y):.3f}")
pC1 = p
# which regions carry weight (full-data ridge fit, descriptive)
XX = zcols(np.c_[Xb, Xr], np.ones(len(y), bool)); bb, _ = fit_pen(XX, y, list(range(3, XX.shape[1])), 4.0)
wt = pd.Series(bb[3:], index=[names[k] for k in keep]).sort_values()
for nm, w in pd.concat([wt.head(3), wt.tail(5)]).items():
    add("C1", f"descriptive ridge weight (per SD log volume), region: {nm}", len(y), w, np.nan, np.nan, np.nan)

# ---------------------------------------------------------------- C2 eloquent penumbra (nested)
E2 = D[D.qc_mni].dropna(subset=["mrs90", "age", "nihss", "pen_cov_ml", "final_cov_ml"]).set_index("subject_id")
E2 = E2[E2.index.isin(FIN.index) & E2.index.isin(PEN.index)]
y2 = E2.mrs90.astype(int).values; n2 = len(y2)
Fin2 = np.log1p(FIN.loc[E2.index, keep].values); Pen2 = np.log1p(PEN.reindex(index=E2.index, columns=keep).fillna(0).values)
base2 = np.c_[E2.age, E2.nihss, np.log1p(E2.pen_cov_ml)]
lpb2, lpe2 = np.zeros(n2), np.zeros(n2)
for i in range(n2):
    tr = np.ones(n2, bool); tr[i] = False
    Xf = zcols(np.c_[E2.age, E2.nihss, np.log1p(E2.final_cov_ml), Fin2], tr)
    bw, _ = fit_pen(Xf[tr], y2[tr], list(range(3, Xf.shape[1])), 4.0)
    sd = Fin2[tr].std(0); sd[sd == 0] = 1
    score = (Pen2 - Fin2[tr].mean(0)) / sd @ bw[3:]          # regional weights applied to admission penumbra
    Bz = zcols(base2, tr); b0, _ = fit_pen(Bz[tr], y2[tr], [], 0.0); lpb2[i] = Bz[i] @ b0
    Ez = zcols(np.c_[base2, score], tr); b1, _ = fit_pen(Ez[tr], y2[tr], [], 0.0); lpe2[i] = Ez[i] @ b1
d0, lo, hi, p = boot_diff(lpb2, lpe2, y2)
add("C2", "C2: LOPO ordinal C, admission base (age, NIHSS, log penumbra) vs + eloquent-penumbra score (difference)", n2, d0, lo, hi, p,
    f"C base {cindex(lpb2, y2):.3f}; + eloquent penumbra {cindex(lpe2, y2):.3f}")
pC2 = p

# ---------------------------------------------------------------- C3 rADC
D["radc"] = D.at_adc_infarct / D.at_adc_contra
D["radc10"] = D.radc * 10
G = D[(D.final_cov_ml > 1) & D.radc.between(0.2, 1.5)]
add("C3", "rADC in final infarct, median (IQR)", len(G), G.radc.median(), G.radc.quantile(.25), G.radc.quantile(.75), np.nan)
G2 = G.dropna(subset=["is2c", "l_core_ml", "l_hyp_ml", "age", "nihss"])
m = smf.ols("radc ~ is2c + l_core_ml + l_hyp_ml + age + nihss + np.log1p(final_cov_ml)", data=G2).fit(cov_type="HC1")
add("C3", "C3: rADC difference eTICI 2c vs 3 (adjusted incl. log final infarct)", len(G2), m.params["is2c"], *m.conf_int().loc["is2c"].values, m.pvalues["is2c"],
    "negative = more severe diffusion restriction after 2c")
pC3 = m.pvalues["is2c"]
G3 = G.dropna(subset=["mrs90", "age", "nihss"])
mo = OrderedModel(G3.mrs90.astype(int).values, G3[["radc10", "age", "nihss"]].assign(lf=np.log1p(G3.final_cov_ml)).astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=5000)
b, se = mo.params["radc10"], mo.bse["radc10"]
add("C3", "rADC (per 0.1) -> 3-month mRS common OR, adjusted for log final infarct, age, NIHSS", len(G3), np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), mo.pvalues["radc10"],
    "< 1 = higher rADC (less restriction) -> better")

# ---------------------------------------------------------------- C4 frailty
D["wm_cx"] = D.at_wm_hu_contra - D.at_cx_hu_contra; D["csf5"] = D.at_csf_frac * 20
D["pen_n"] = D.pen_cov_ml; D["pen_k"] = D.pen_lost_cov_ml
ADJ = ["age", "nihss", "l_hyp", "rp_other", "rp_unk"]
pC4 = None
for lab, x, df in [("CSF fraction (per 5%) [atrophy]", "csf5", D), ("contralateral WM minus cortex HU (per 1 HU) [WM rarefaction]", "wm_cx", D[D.qc_mni])]:
    q = df.dropna(subset=[x] + ADJ + ["pen_n", "pen_k"]); q = q[q.pen_n > 0.5]
    m = sm.GLM((q.pen_k / q.pen_n).clip(0, 1), sm.add_constant(q[[x] + ADJ].astype(float)), family=sm.families.Binomial(), var_weights=q.pen_n).fit(scale="X2")
    add("C4", f"penumbral infarction OR: {lab}", len(q), np.exp(m.params[x]), *np.exp(m.conf_int().loc[x]).values, m.pvalues[x])
    if pC4 is None:
        pC4 = m.pvalues[x]
    q2 = df.dropna(subset=[x] + ADJ + ["mrs90"])
    mo = OrderedModel(q2.mrs90.astype(int).values, q2[[x] + ADJ].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=5000)
    b, se = mo.params[x], mo.bse[x]
    add("C4", f"3-month mRS common OR: {lab}", len(q2), np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), mo.pvalues[x])

# ---------------------------------------------------------------- FDR (C1, C2, C3, C4 primary, I4 from script 86)
i4 = pd.read_csv(os.path.join(PROJ, "results", "paper2_nwu_ghostcore.csv"))
pI4 = i4[i4.analysis.str.startswith("PRIMARY I4")].p.iloc[0]
fam = [("C1 location", pC1), ("C2 eloquent penumbra", pC2), ("C3 rADC 2c vs 3", pC3), ("C4 atrophy -> penumbra", pC4), ("I4 ghost core", pI4)]
pv = np.array([p for _, p in fam]); o = np.argsort(pv); qv = np.empty(len(pv)); cm = 1.0
for r_, i in list(enumerate(o))[::-1]:
    cm = min(cm, pv[i] * len(pv) / (r_ + 1)); qv[i] = cm
for (nm, p_), q_ in zip(fam, qv):
    add("FDR", nm, np.nan, np.nan, np.nan, np.nan, p_, f"q {q_:.3f}")

res = pd.DataFrame(rows)
res.to_csv(os.path.join(PROJ, "results", "paper2_atlas.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 105)
print(res.round(4).to_string(index=False))
