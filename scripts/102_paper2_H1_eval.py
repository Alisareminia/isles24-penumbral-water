"""Paper 2 Addendum H, H1 evaluation (plan written before running). Reads the out-of-fold, seed-averaged U-Net predictions
(h1_pred_{A,B,C}.npz) and computes: pooled penumbral AUC (pixels weighted by mL, so each mL counts equally; exact AUC from
2,000-bin per-patient histograms), patient bootstrap of differences (1,000); per-patient Dice (p >= 0.5) within the
hypoperfused tissue; absolute error of predicted final volume (mL); LOPO ordinal C for 3-month mRS. Output:
results/paper2_expansion_H1.csv"""
import os, sys, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from po_fast import po_nll

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJ, "kaggle", "isles_h1", "full")
NB = 2000; rng = np.random.default_rng(2026); rows = []


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note}); print(rows[-1], flush=True)


def load(arm):
    d = np.load(os.path.join(DIR, f"h1_pred_{arm}.npz")); out = {}
    for k in d.files:
        sid, f = k.split("|"); out.setdefault(sid, {})[f] = d[k]
    return out


R = {a: load(a) for a in ["A", "B", "C"]}
subs = sorted(set.intersection(*[set(R[a]) for a in R]))
H = {a: np.zeros((len(subs), 2, NB)) for a in R}; pat = []
for j, s in enumerate(subs):
    for a in R:
        d = R[a][s]; pen = d["pen"].astype(bool); p = d["p"].astype(np.float32); y = d["y"].astype(bool); ml = float(d["ml"])
        b = np.clip((p[pen] * NB).astype(int), 0, NB - 1)
        H[a][j, 0] = np.bincount(b[~y[pen]], minlength=NB) * ml; H[a][j, 1] = np.bincount(b[y[pen]], minlength=NB) * ml
    row = {"subject_id": s}
    for a in R:
        d = R[a][s]; p = d["p"].astype(np.float32); y = d["y"].astype(bool); ml = float(d["ml"]); pr = p >= 0.5
        den = pr.sum() + y.sum(); row[f"dice_{a}"] = 2 * (pr & y).sum() / den if den else np.nan
        row[f"vol_{a}"] = p.sum() * ml; row["vol_true"] = y.sum() * ml
    pat.append(row)
pat = pd.DataFrame(pat)


def auc(h):
    neg, pos = h[0], h[1]; cn = np.cumsum(neg) - neg
    return (np.sum(pos * cn) + 0.5 * np.sum(pos * neg)) / (pos.sum() * neg.sum())


A_ = {a: auc(H[a].sum(0)) for a in R}
for a, lab in [("A", "perfusion only"), ("B", "perfusion + NCCT image"), ("C", "perfusion + NWU map")]:
    add("H1", f"penumbral AUC, U-Net {lab}", len(subs), A_[a], np.nan, np.nan, np.nan)
bs = []
for _ in range(1000):
    ii = rng.integers(0, len(subs), len(subs)); bs.append([auc(H[a][ii].sum(0)) for a in ["A", "B", "C"]])
bs = np.array(bs)
for (x, y_), lab, prim in [((1, 0), "B minus A (NCCT image adds to perfusion)", True), ((2, 0), "C minus A (NWU map adds to perfusion)", False), ((1, 2), "B minus C (network finds more than NWU)", False)]:
    dd = bs[:, x] - bs[:, y_]; ax, ay = "ABC"[x], "ABC"[y_]
    add("H1", ("PRIMARY H1: " if prim else "") + f"penumbral AUC difference, {lab}", len(subs), A_[ax] - A_[ay], *np.percentile(dd, [2.5, 97.5]), 2 * min(np.mean(dd <= 0), np.mean(dd >= 0)))
for a in ["B", "C"]:
    dd = (pat[f"dice_{a}"] - pat.dice_A).dropna()
    add("H1", f"per-patient Dice in hypoperfused tissue, arm {a} vs A (median of A, {a})", len(dd), pat[f"dice_{a}"].median(), pat.dice_A.median(), np.nan, wilcoxon(dd).pvalue,
        f"better in {(dd > 0).sum()}/{len(dd)}")
    ea, eb = (pat.vol_A - pat.vol_true).abs(), (pat[f"vol_{a}"] - pat.vol_true).abs()
    add("H1", f"absolute error of predicted final volume in hypoperfused tissue, mL: arm {a} vs A (medians)", len(pat), eb.median(), ea.median(), np.nan, wilcoxon(eb - ea).pvalue)
# mRS
D = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv"))[["subject_id", "age", "nihss", "mrs90"]]
M = pat.merge(D, on="subject_id").dropna(subset=["mrs90", "age", "nihss"]).reset_index(drop=True); y = M.mrs90.astype(int).values; K_ = 7


def fit_po(X, yy):
    P_ = X.shape[1]; cum = np.clip(np.array([(yy <= j).mean() for j in range(K_ - 1)]), 1e-3, 1 - 1e-3); t0 = np.log(cum / (1 - cum))
    st = np.r_[np.zeros(P_), t0[0], np.log(np.clip(np.diff(t0), 1e-3, None))]
    return minimize(lambda p: po_nll(p, X, yy, K_), st, jac=True, method="L-BFGS-B").x[:P_]


def cidx(lp, yy):
    num = den = 0.0
    for i in range(len(yy)):
        d_ = yy[i] - yy[i + 1:]; m_ = d_ != 0
        if m_.any():
            s_ = np.sign(lp[i] - lp[i + 1:][m_]) * np.sign(d_[m_]); num += (s_ > 0).sum() + 0.5 * (s_ == 0).sum(); den += m_.sum()
    return num / den


lp = {}
for a in ["A", "B"]:
    X = np.c_[M.age, M.nihss, np.log1p(M[f"vol_{a}"])]; o = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.ones(len(y), bool); tr[i] = False; mu, sd = X[tr].mean(0), X[tr].std(0); o[i] = ((X[i] - mu) / sd) @ fit_po((X[tr] - mu) / sd, y[tr])
    lp[a] = o
d0 = cidx(lp["B"], y) - cidx(lp["A"], y); ds = []
for _ in range(1000):
    i = rng.integers(0, len(y), len(y)); ds.append(cidx(lp["B"][i], y[i]) - cidx(lp["A"][i], y[i]))
ds = np.array(ds)
add("H1", "LOPO ordinal C for 3-month mRS from predicted final volume (+ age, NIHSS): arm B minus A", len(y), d0, *np.percentile(ds, [2.5, 97.5]), 2 * min(np.mean(ds <= 0), np.mean(ds >= 0)),
    f"C A {cidx(lp['A'], y):.3f}; B {cidx(lp['B'], y):.3f}")
pd.DataFrame(rows).to_csv(os.path.join(PROJ, "results", "paper2_expansion_H1.csv"), index=False); pat.to_csv(os.path.join(PROJ, "local_only", "h1_patient.csv"), index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
