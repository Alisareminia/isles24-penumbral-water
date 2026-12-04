"""Figure: ISLES'24 tissue fate (open imaging data, 149 thrombectomy patients). Style as deep-dive v4."""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *  # noqa

setup()
plt.rcParams.update({"font.size": 8, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "axes.labelsize": 7.6})
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LO, RES = os.path.join(PROJ, "local_only"), os.path.join(PROJ, "results")
OUT = os.path.join(RES, "deep_dive_v4")
d = pd.read_csv(os.path.join(LO, "isles_v3_dataset.csv"))   # v3 masks (QC'd pipeline, scripts/51)
d["tici"] = d.tici.astype(str).str.replace(".0", "", regex=False)
d["pen_lost_ml"] = d.pen_lost_cov_ml
m = pd.read_csv(os.path.join(RES, "isles_v3_models.csv"))
mi = pd.read_csv(os.path.join(RES, "isles_2c3_mi.csv")).iloc[0]   # multiple imputation, all 97 (scripts/52)
rng = np.random.default_rng(4)

fig = plt.figure(figsize=(7.4, 5.0))
fig.text(0.02, 0.975, "Tissue fate after thrombectomy determines 3-month outcome (ISLES'24 imaging)", fontsize=10.3, fontweight="bold",
         color=INK, va="top")
fig.text(0.02, 0.928, "Penumbra lost and final infarct, not admission core, predict 3-month mRS.\nEven near-complete (2c) reperfusion loses "
         "about twice as much penumbra as complete (3) reperfusion", fontsize=7.3, color=INK2, va="top",
         linespacing=1.35)


def ptitle(x, y, letter, text, sub=None):
    fig.text(x, y, letter, fontsize=11.5, fontweight="bold", color=INK, va="baseline")
    fig.text(x + 0.03, y, text, fontsize=8.6, color=INK, va="baseline")
    if sub:
        fig.text(x + 0.03, y - 0.035, sub, fontsize=6.6, color=INK3, va="baseline")


# A: penumbra lost, TICI 3 vs 2c
ax = fig.add_axes([0.08, 0.22, 0.24, 0.52])
g3, g2 = d[d.tici == "3"].pen_lost_ml, d[d.tici == "2c"].pen_lost_ml
raincloud(ax, [np.log10(g3 + 1), np.log10(g2 + 1)], [0, 1], [INDIGO, CORAL], rng=rng, width=0.35)
ax.set_xticks([0, 1]); ax.set_xticklabels([f"TICI 3\n(n = {len(g3)})", f"TICI 2c\n(n = {len(g2)})"])
ax.set_yticks(np.log10(np.array([0, 1, 10, 100]) + 1)); ax.set_yticklabels(["0", "1", "10", "100"])
ax.set_ylabel("Penumbra lost (mL, log scale)")
r = m[(m.analysis.str.startswith("D.")) & (m.x == "l_pen_lost_cov_ml")].iloc[0]
ax.text(0.5, 1.07, f"median {r.median_3:.0f} vs {r.median_2c:.0f} mL (unadjusted P = {r.p_mannwhitney:.3f})", transform=ax.transAxes,
        ha="center", fontsize=6.2, color=INK)
ax.text(0.5, 1.02, f"adjusted ratio {mi.ratio:.1f} ({mi.lo:.2f}–{mi.hi:.2f}), P = {mi.p:.3f}", transform=ax.transAxes,
        ha="center", fontsize=6.2, color=INK2)
ax.set_xlim(-0.55, 1.6); clean(ax, grid="y")
ptitle(0.02, 0.84, "A", "Penumbra lost by reperfusion grade")

# B: mRS distribution by tertile of penumbra lost
ax = fig.add_axes([0.42, 0.22, 0.2, 0.52])
x = d.dropna(subset=["mrs90"]).copy()
x["t"] = pd.qcut(x.pen_lost_ml.rank(method="first"), 3, labels=["Low", "Middle", "High"])
MRS_COL = ["#1f2b63", "#34468f", "#7d89c4", "#d9d4ca", "#efab9f", "#d1574a", "#7a2219"]
for i, tt in enumerate(["Low", "Middle", "High"]):
    s = x[x.t == tt].mrs90.astype(int); left = 0
    for lv in range(7):
        w = (s == lv).mean() * 100
        ax.barh(2 - i, w, left=left, height=0.62, color=MRS_COL[lv], edgecolor=PAPER, linewidth=0.6)
        if w >= 9:
            ax.text(left + w / 2, 2 - i, f"{lv}", ha="center", va="center", fontsize=6.3, color=PAPER if lv in (0, 1, 5, 6) else INK)
        left += w
    ax.text(-2, 2 - i, f"{tt}\n(n = {len(s)})", ha="right", va="center", fontsize=6.7, color=INK2, linespacing=1.15)
ax.set_xlim(0, 100); ax.set_yticks([]); ax.set_xlabel("% of patients (numbers = mRS)")
ax.spines[["top", "right", "left"]].set_visible(False)
ptitle(0.34, 0.84, "B", "3-month mRS by penumbra lost", "tertiles")

# C: ordinal ORs
ax = fig.add_axes([0.83, 0.22, 0.13, 0.52])
rows = [("Admission core", "l_core_ml", "#a7a093"),
        ("Penumbra lost", "l_pen_lost_cov_ml", CORAL),
        ("Final infarct", "l_final_cov_ml", CORAL_D),
        ("Infarct outside\ninitial hypoperfusion", "l_final_outside_hyp_cov_ml", INDIGO)]
for i, (lab, key, col) in enumerate(rows):
    r = m[(m.analysis.str[:2].isin(["B.", "C."])) & (m.x == key)].iloc[0]
    y = 3 - i
    half_eye(ax, y, r.OR, r.lo, r.hi, col, dark=darken(col, 0.8), height=0.62)
    ax.text(-0.06, y + 0.15, lab, ha="right", va="center", fontsize=6.6, color=INK, transform=ax.get_yaxis_transform(), linespacing=1.1)
    ax.text(1.05, y + 0.15, f"{r.OR:.2f}", ha="left", va="center", fontsize=6.6, color=INK, transform=ax.get_yaxis_transform())
ax.set_ylim(-0.4, 3.9); or_axis(ax, (0.6, 3.2), [1, 2, 3], "Common OR, worse mRS"); clean(ax, left=False)
ptitle(0.66, 0.84, "C", "Predictors of 3-month mRS", "per log(1 + mL), adjusted for age and NIHSS")

footer(fig, "ISLES'24 training set (open data; 149 thrombectomy patients, 127 with 3-month mRS and tissue measures), processed on "
       "Kaggle with a QC'd pipeline (brain and CSF masks from NCCT, affected side from occlusion site cross-checked with Tmax, "
       "3x3 median filter, small clusters removed, follow-up volumes restricted to MRI-covered slices). Core = relative CBF < 30% within "
       "Tmax > 6 s; penumbra = Tmax > 6 s minus core; final infarct = provided follow-up MRI mask; penumbra lost = final infarct within "
       "the admission penumbra. A: linear model on log volume adjusted for core, hypoperfused volume, age, NIHSS and "
       "onset-to-recanalisation time; missing covariates multiply imputed (50 imputations, n = 97; complete cases n = 67: P = 0.07). C: ordinal logistic, adjusted for age and NIHSS. Only one TICI 2b "
       "patient, so 2b could not be studied. No blood pressure data.")
save(fig, os.path.join(OUT, "DeepDive4_isles_tissue_fate"))
print("saved")
