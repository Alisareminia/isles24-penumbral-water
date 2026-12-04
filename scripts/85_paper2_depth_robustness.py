"""Paper 2: robustness of S1 (eTICI 2c x superficial depth on penumbral infarction). S1 was pre-specified
(results/paper2_fingerprint_plan.md); these checks were added on 2026-12-02 after seeing it, as robustness only:
  1 full depth gradient (2c OR per depth bin: 0-4, 4-8, 8-16, 16-30, >=30 mm)
  2 patient-level permutation of TICI labels for the interaction (5,000), with and without the time term
  3 leave-one-patient-out range
  4 surface artefact check: excluding the outermost 0-4 mm shell (superficial = 4-8 mm only vs >= 8 mm)
  5 superficial-vs-deep contrast within each grade at patient level (paired: each patient's superficial minus deep infarct %)
Output: results/paper2_depth_robustness.csv"""
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = pd.read_csv(os.path.join(PROJ, "kaggle", "isles_fp", "full", "fp_cells.csv"))
clin = pd.read_csv(os.path.join(PROJ, "local_only", "isles_v3_dataset.csv")); clin["tici"] = clin.tici.astype(str).str.replace(".0", "", regex=False)
P = clin[clin.tici.isin(["2c", "3"])].copy(); P["is2c"] = (P.tici == "2c").astype(int); P["t_h"] = P.onset_to_recan_min / 60
for c, src in [("agez", "age"), ("nihz", "nihss"), ("corez", "l_core_ml"), ("tz", "t_h")]:
    P[c] = (P[src] - P[src].mean()) / P[src].std()
TMID = {2: 7, 3: 9, 4: 12, 5: 17, 6: 24}
pen = cells[(cells.side == "ipsi") & (cells.in_hyp == 1) & (cells.dcore_bin > 0) & (cells.tmax_bin >= 2) & cells.subject_id.isin(P.subject_id)].copy()
rows = []; rng = np.random.default_rng(85)


def add(analysis, n, est, lo, hi, p, note=""):
    rows.append({"analysis": analysis, "n_patients": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})


def glm(df, terms):
    X = sm.add_constant(df[terms].astype(float)); y = np.column_stack([df.k.values, (df.n - df.k).values])
    return sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]})


def build(src, supfun):
    s = src.copy(); s["sup"] = supfun(s.depth_bin).astype(int)
    a = s.groupby(["subject_id", "tmax_bin", "sup"], as_index=False).agg(n=("n_vox", "sum"), k=("n_inf", "sum"))
    a = a.merge(P[["subject_id", "is2c", "agez", "nihz", "corez", "tz"]], on="subject_id")
    a["l2tc"] = np.log2(a.tmax_bin.map(TMID)) - np.log2(10); a["ix"] = a.is2c * a.sup
    return a


# 1 depth gradient
G = pen.groupby(["subject_id", "tmax_bin", "depth_bin"], as_index=False).agg(n=("n_vox", "sum"), k=("n_inf", "sum")).merge(P[["subject_id", "is2c", "agez", "nihz", "corez", "tz"]], on="subject_id")
G["l2tc"] = np.log2(G.tmax_bin.map(TMID)) - np.log2(10)
for db, lab in enumerate(["0-4 mm", "4-8 mm", "8-16 mm", "16-30 mm", ">=30 mm"]):
    g = G[G.depth_bin == db].dropna(subset=["agez", "nihz", "corez", "tz"])
    if g.subject_id.nunique() < 20:
        continue
    m = glm(g, ["is2c", "l2tc", "agez", "nihz", "corez", "tz"])
    add(f"depth gradient: eTICI 2c vs 3 OR, depth {lab}", g.subject_id.nunique(), np.exp(m.params["is2c"]), *np.exp(m.conf_int().loc["is2c"]).values, m.pvalues["is2c"],
        f"infarct % 3: {100 * g[g.is2c == 0].k.sum() / g[g.is2c == 0].n.sum():.1f}; 2c: {100 * g[g.is2c == 1].k.sum() / g[g.is2c == 1].n.sum():.1f}")

# 2 permutation, 3 LOO
for lab, adj in [("adjusted incl. time", ["agez", "nihz", "corez", "tz"]), ("no time term (all patients)", ["agez", "nihz", "corez"])]:
    S = build(pen, lambda d: d <= 1).dropna(subset=adj)
    terms = ["is2c", "sup", "ix", "l2tc"] + adj
    m = glm(S, terms); z0 = abs(m.params["ix"] / m.bse["ix"])
    lab_ = S.drop_duplicates("subject_id")[["subject_id", "is2c"]]; c = 0; B = 5000
    for _ in range(B):
        sh = dict(zip(lab_.subject_id, rng.permutation(lab_.is2c.values)))
        Sp = S.copy(); Sp["is2c"] = Sp.subject_id.map(sh); Sp["ix"] = Sp.is2c * Sp.sup
        mp = glm(Sp, terms); c += abs(mp.params["ix"] / mp.bse["ix"]) >= z0
    add(f"S1 {lab}: interaction ratio of ORs with permutation P", S.subject_id.nunique(), np.exp(m.params["ix"]), *np.exp(m.conf_int().loc["ix"]).values, (c + 1) / (B + 1),
        f"Wald P {m.pvalues['ix']:.4f}; {B} permutations")
    loo = [np.exp(glm(S[S.subject_id != s], terms).params["ix"]) for s in S.subject_id.unique()]
    add(f"S1 {lab}: leave-one-patient-out range", S.subject_id.nunique(), np.median(loo), min(loo), max(loo), np.nan, f"all > 1: {all(x > 1 for x in loo)}")

# 4 surface artefact: drop the 0-4 mm shell
S4 = build(pen[pen.depth_bin >= 1], lambda d: d == 1).dropna(subset=["agez", "nihz", "corez", "tz"])
m = glm(S4, ["is2c", "sup", "ix", "l2tc", "agez", "nihz", "corez", "tz"])
add("S1 excluding the outer 0-4 mm shell (4-8 mm vs >= 8 mm)", S4.subject_id.nunique(), np.exp(m.params["ix"]), *np.exp(m.conf_int().loc["ix"]).values, m.pvalues["ix"])
S4b = build(pen[pen.depth_bin >= 1], lambda d: d == 1).dropna(subset=["agez", "nihz", "corez"])
m = glm(S4b, ["is2c", "sup", "ix", "l2tc", "agez", "nihz", "corez"])
add("S1 excluding the outer 0-4 mm shell, no time term (all patients)", S4b.subject_id.nunique(), np.exp(m.params["ix"]), *np.exp(m.conf_int().loc["ix"]).values, m.pvalues["ix"])

# 5 patient-level paired contrast (superficial minus deep infarct %), compared between grades
pp = pen.assign(sup=(pen.depth_bin <= 1)).groupby(["subject_id", "sup"]).agg(n=("n_vox", "sum"), k=("n_inf", "sum")).reset_index()
pp["pct"] = 100 * pp.k / pp.n
w = pp.pivot(index="subject_id", columns="sup", values="pct").dropna().rename(columns={False: "deep", True: "sup"})
w = w.join(P.set_index("subject_id").is2c); w["diff"] = w.sup - w.deep
for g in [0, 1]:
    x = w[w.is2c == g]["diff"]
    add(f"patient-level superficial minus deep infarct % (median), eTICI {'2c' if g else '3'}", len(x), x.median(), x.quantile(.25), x.quantile(.75), stats.wilcoxon(x).pvalue,
        "Wilcoxon signed-rank vs 0")
add("patient-level: difference in (superficial - deep) between grades, Mann-Whitney", len(w), w[w.is2c == 1]["diff"].median() - w[w.is2c == 0]["diff"].median(), np.nan, np.nan,
    stats.mannwhitneyu(w[w.is2c == 1]["diff"], w[w.is2c == 0]["diff"]).pvalue)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(PROJ, "results", "paper2_depth_robustness.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 95)
print(res.round(4).to_string(index=False))
