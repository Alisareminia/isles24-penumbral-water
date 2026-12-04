"""Paper 2 Tier-1 figures (v7 visual vocabulary).
Figure P2-1  Penumbral water clock: example TICI 3 patients (high vs low penumbral NWU; NCCT, NWU map, follow-up DWI),
             within-patient dose-response, 3-month mRS by committed share (reperfused), summary of effects.
Figure P2-2  eTICI 2c vs 3: example patients (Tmax penumbra, follow-up infarct), penumbral infarction by Tmax, HeadSOAR
             clinical effects, tissue-predicted vs observed penalty.
Inputs: kaggle/isles_render2/out/*.npz (example slices), results/paper2_*.csv, local_only/paper2_imaging_patient.csv.
Example patients are illustrative; the statistics come from the cohort analyses. Output: results/paper2_figures/"""
import glob
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figv7 import *  # noqa

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PROJ, "results"); OUT = os.path.join(RES, "paper2_figures"); os.makedirs(OUT, exist_ok=True)
NPZ = os.path.join(PROJ, "kaggle", "isles_render2", "out")
setup()
WATER = LinearSegmentedColormap.from_list("water", ["#2a6478", "#8fb3c7", "#f2f0ec", "#e7a189", "#a1283a"])
MRS7 = ["#1f5a70", "#4f8aa3", "#9dc0cf", "#dcd8d0", "#ecb39b", "#d0705f", "#8e1f33"]
rd = lambda f: pd.read_csv(os.path.join(RES, f))


def g(df, start):
    return df[df.analysis.str.startswith(start)].iloc[0]


def crop_box(masks, pad=18):
    m = np.zeros_like(masks[0], bool)
    for x in masks:
        m |= x
    ii, jj = np.where(m)
    return max(ii.min() - pad, 0), ii.max() + pad, max(jj.min() - pad, 0), jj.max() + pad


def outline(ax, mask, color, lw=0.9, ls="solid"):
    if mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=ls)


def slice_pack(sid, j=None):
    z = np.load(os.path.join(NPZ, f"{sid}_v3.npz"))
    R = lambda a: np.rot90(a)
    if j is None:
        j = int(np.argmax([(z["pen"][:, :, k] & z["final"][:, :, k]).sum() + 0.25 * z["pen"][:, :, k].sum() for k in range(z["pen"].shape[2])]))
    d = {k: R(z[k][:, :, j]) for k in ["ncct", "tmax", "dwi", "final", "brain", "csf", "hyp", "core", "pen", "nwu"]}
    return d


def show_ct(ax, d, box):
    a, b, c, e = box
    ax.imshow(d["ncct"][a:b, c:e], cmap="gray", vmin=0, vmax=80, interpolation="bilinear"); ax.set_axis_off()


def show_nwu(ax, d, box):
    a, b, c, e = box
    ax.imshow(d["ncct"][a:b, c:e], cmap="gray", vmin=0, vmax=80, interpolation="bilinear")
    w = np.where(d["pen"] & np.isfinite(d["nwu"]), d["nwu"], np.nan)
    w = ndi.gaussian_filter(np.nan_to_num(w), 1.0) / np.maximum(ndi.gaussian_filter(np.isfinite(w).astype(float), 1.0), 1e-3)
    w = np.where(d["pen"] & np.isfinite(d["nwu"]), w, np.nan)
    im = ax.imshow(w[a:b, c:e], cmap=WATER, vmin=-8, vmax=12, alpha=0.92, interpolation="bilinear")
    outline(ax, d["pen"][a:b, c:e], INK2, 0.5)
    ax.set_axis_off()
    return im


def show_dwi(ax, d, box):
    a, b, c, e = box
    dw = d["dwi"][a:b, c:e]; lo, hi = np.percentile(dw[dw > 0], [1, 99.5]) if (dw > 0).any() else (0, 1)
    ax.imshow(dw, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
    outline(ax, d["pen"][a:b, c:e], "#8fb3c7", 0.8, "dashed")
    outline(ax, d["final"][a:b, c:e], FAIL, 1.1)
    ax.set_axis_off()


def show_tmax(ax, d, box):
    a, b, c, e = box
    ax.imshow(d["ncct"][a:b, c:e], cmap="gray", vmin=0, vmax=80, interpolation="bilinear")
    t = np.where(d["hyp"], d["tmax"], np.nan)
    im = ax.imshow(t[a:b, c:e], cmap=LinearSegmentedColormap.from_list("tm", ["#f6e3a8", "#e7a189", "#a1283a", "#4a0f1c"]), vmin=6, vmax=20, alpha=0.9, interpolation="bilinear")
    outline(ax, d["core"][a:b, c:e], INK, 0.9)
    ax.set_axis_off()
    return im


P = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv")).set_index("subject_id")
NW = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PROJ, "kaggle", "isles_im2", "full", "c*", "im2_nwu_cells.csv")))], ignore_index=True)
pen = NW[(NW.core == 0) & (NW.tmax_bin >= 2)].groupby(["subject_id", "nwu_bin"]).n_vox.sum().unstack(fill_value=0)
P["cs"] = pen[[4, 5]].sum(axis=1) / pen.sum(axis=1)

# =============================================================== FIGURE P2-1 water clock
fig = plt.figure(figsize=(W, 7.6))
EX = [("sub-stroke0078", "High penumbral water uptake"), ("sub-stroke0091", "Low penumbral water uptake")]
cols = [0.03, 0.235, 0.44]; wd = 0.195
for r, (sid, lab) in enumerate(EX):
    d = slice_pack(sid); box = crop_box([d["brain"]], pad=4)
    y0 = 0.735 - r * 0.215
    ax1 = fig.add_axes([cols[0], y0, wd, 0.2]); show_ct(ax1, d, box)
    ax2 = fig.add_axes([cols[1], y0, wd, 0.2]); im = show_nwu(ax2, d, box)
    ax3 = fig.add_axes([cols[2], y0, wd, 0.2]); show_dwi(ax3, d, box)
    pp = P.loc[sid]
    fig.text(0.66, y0 + 0.17, lab, fontsize=7.0, fontweight="bold", color=FAIL if r == 0 else COMP)
    fig.text(0.66, y0 + 0.155, f"eTICI {pp.tici}  ·  age {pp.age:.0f}  ·  NIHSS {pp.nihss:.0f}", fontsize=6.0, color=INK2)
    lines = [("Penumbra (CTP)", f"{pp.pen_cov_ml:.0f} mL"), ("Vulnerable share (NWU ≥ 4%)", f"{100 * pp.cs:.0f}%"),
             ("Median penumbral NWU", f"{pp.im2_nwu_pen_med:+.1f}%"), ("Penumbra lost at follow-up", f"{pp.pen_lost_cov_ml:.0f} mL ({100 * pp.pen_lost_cov_ml / pp.pen_cov_ml:.0f}%)"),
             ("3-month mRS", f"{pp.mrs90:.0f}")]
    for i, (k, v) in enumerate(lines):
        fig.text(0.66, y0 + 0.125 - i * 0.022, k, fontsize=6.0, color=INK3)
        fig.text(0.97, y0 + 0.125 - i * 0.022, v, fontsize=6.1, color=INK, ha="right", fontweight="bold")
    if r == 0:
        for x, t in zip(cols, ["Admission NCCT", "NWU in CTP penumbra", "Follow-up DWI"]):
            fig.text(x + wd / 2, 0.948, t, fontsize=6.4, color=INK2, ha="center")
cax = fig.add_axes([cols[1] + 0.02, 0.505, wd - 0.04, 0.008]); cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=5.6, length=1.5); cb.set_label("Net water uptake, %", fontsize=5.8, color=INK2, labelpad=1)
fig.text(cols[2] + 0.01, 0.512, "— final infarct    - - penumbra", fontsize=5.6, color=INK3)
fig.text(cols[2] + 0.01, 0.512, "—", fontsize=5.6, color=FAIL)
head(fig, 0.005, 0.995, "A", "Two patients with complete reperfusion (eTICI 3) and similar penumbra", "Illustrative cases; same reperfusion grade, different admission water uptake in the penumbra")

# B within-patient dose response
dr = rd("paper2_nwu_ghostcore.csv"); dr = dr[dr.analysis.str.startswith("within-patient dose-response")]
xs = [-4, -1, 1, 3, 6, 10]; est = []; lo = []; hi = []
for x in xs:
    if x == 1:
        est.append(1); lo.append(1); hi.append(1); continue
    rr = dr[dr.analysis.str.contains(f"bin {x}% vs")].iloc[0]; est.append(rr.estimate); lo.append(rr.lo); hi.append(rr.hi)
im_all = rd("paper2_imaging_all.csv"); pct = [im_all[im_all.analysis == f"descriptive: penumbral infarct %, NWU bin {x}%"].estimate.iloc[0] for x in xs]
axb = fig.add_axes([0.07, 0.11, 0.25, 0.29]); axes(axb)
for i in range(6):
    dot_ci_v(axb, i, est[i], lo[i], hi[i], FAIL if est[i] > 1.05 else (COMP if est[i] < 0.97 else GREY), filled=(i != 2))
    axb.text(i, 0.755, f"{pct[i]:.0f}%", ha="center", va="center", fontsize=5.6, color=INK3)
axb.plot(range(6), est, color=INK2, lw=0.7, zorder=2)
axb.axhline(1, color=INK3, lw=0.6, ls=(0, (2, 2))); axb.set_ylim(0.72, 1.68); axb.set_yticks([0.8, 1.0, 1.2, 1.4, 1.6])
axb.text(-0.55, 0.755, "infarcted:", ha="right", va="center", fontsize=5.4, color=INK3)
axb.set_xticks(range(6)); axb.set_xticklabels(["< −2", "−2–0", "0–2\n(ref)", "2–4", "4–8", "≥ 8"]); axb.set_xlabel("Penumbral net water uptake on admission CT, %")
axb.set_ylabel("Within-patient OR of infarction")
head(fig, 0.005, 0.46, "B", "Water uptake marks penumbra that dies", "Within-patient OR; bottom row: % infarcted")

# C mRS by committed-share tertile, reperfused
Q = P[(P.reperf == "2c3") & P.cs.notna() & P.mrs90.notna()].copy()
Q["t"] = pd.qcut(Q.cs, 3, labels=["Low", "Middle", "High"])
axc = fig.add_axes([0.47, 0.13, 0.2, 0.25]); axc.set_xlim(0, 100)
for i, (t, s) in enumerate(Q.groupby("t", observed=True)):
    yv = 2 - i; left = 0
    for m_ in range(7):
        w_ = 100 * (s.mrs90 == m_).mean()
        axc.barh(yv, w_, left=left, height=0.62, color=MRS7[m_], edgecolor="white", lw=0.6)
        if w_ >= 8:
            axc.text(left + w_ / 2, yv, f"{w_:.0f}", ha="center", va="center", fontsize=5.5, color="white" if m_ in (0, 1, 5, 6) else INK)
        left += w_
    axc.text(-2, yv, f"{t}\n{100 * s.cs.min():.0f}–{100 * s.cs.max():.0f}% (n={len(s)})", ha="right", va="center", fontsize=5.8, color=INK2)
axc.set_yticks([]); [axc.spines[k].set_visible(False) for k in ("top", "right", "left")]; axc.spines["bottom"].set_position(("outward", 3))
axc.set_xlabel("Patients, %")
for m_ in range(7):
    axc.add_patch(plt.Rectangle((m_ * 14.3, -1.05), 3.5, 0.22, color=MRS7[m_], clip_on=False)); axc.text(m_ * 14.3 + 4.5, -0.94, str(m_), fontsize=5.6, va="center", color=INK2)
axc.text(-2, -0.94, "mRS", fontsize=5.8, color=INK3, ha="right", va="center")
head(fig, 0.345, 0.46, "C", "Outcome by vulnerable share", "eTICI 2c–3 patients, tertiles of penumbra with NWU ≥ 4%")

# D robustness: same answer with five ways of measuring water uptake
rb = rd("paper2_nwu_e4_robust.csv")
DEF = [("a9", "Primary (9×9, mirrored)"), ("a9_noCSF", "Excluding tissue near CSF"), ("b5", "Smaller window (5×5)"), ("c15", "Larger window (15×15)"), ("d_ref", "No mirroring (depth-matched)")]
axd = fig.add_axes([0.85, 0.11, 0.09, 0.31]); axes(axd, grid="x", left=False); axd.set_xscale("log")
for i, (k, lab) in enumerate(DEF):
    rr = rb[rb.analysis == f"3-month mRS OR per 10% vulnerable share, eTICI 2c-3, definition {k}"].iloc[0]; yv = len(DEF) - 1 - i
    dot_ci(axd, yv, rr.estimate, rr.lo, rr.hi, FAIL, filled=(i == 0))
    axd.text(-0.06, yv, lab, ha="right", va="center", fontsize=5.6, color=INK if i == 0 else INK2, transform=axd.get_yaxis_transform())
    axd.text(1.05, yv, f"{rr.estimate:.2f}\nP {ptxt(rr.p)}", ha="left", va="center", fontsize=5.2, color=INK2, transform=axd.get_yaxis_transform(), linespacing=1.0)
axd.axvline(1, color=INK3, lw=0.6, ls=(0, (2, 2))); axd.set_xlim(0.9, 4.5); axd.set_xticks([1, 2, 4]); axd.set_xticklabels(["1", "2", "4"])
axd.set_ylim(-0.6, len(DEF) - 0.4); axd.set_yticks([]); axd.set_xlabel("mRS OR per 10%\nvulnerable share"); axd.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
head(fig, 0.70, 0.46, "D", "Robust to how water is measured", "eTICI 2c–3, adjusted")
save(fig, os.path.join(OUT, "Figure1_water_clock"))

# =============================================================== FIGURE P2-2 eTICI 2c vs 3
fig = plt.figure(figsize=(W, 7.2))
EX2 = [("sub-stroke0070", "eTICI 2c"), ("sub-stroke0045", "eTICI 3")]
for r, (sid, lab) in enumerate(EX2):
    d = slice_pack(sid); box = crop_box([d["brain"]], pad=4); y0 = 0.72 - r * 0.225
    a1 = fig.add_axes([0.03, y0, 0.2, 0.21]); imt = show_tmax(a1, d, box)
    a2 = fig.add_axes([0.24, y0, 0.2, 0.21]); show_dwi(a2, d, box)
    pp = P.loc[sid]; col = FAIL if r == 0 else COMP
    fig.text(0.47, y0 + 0.18, lab, fontsize=7.2, fontweight="bold", color=col)
    for i, (k, v) in enumerate([("Penumbra (CTP)", f"{pp.pen_cov_ml:.0f} mL"), ("Core (CTP)", f"{pp.core_ml:.0f} mL"),
                                ("Penumbra lost", f"{pp.pen_lost_cov_ml:.0f} mL ({100 * pp.pen_lost_cov_ml / pp.pen_cov_ml:.0f}%)"), ("3-month mRS", f"{pp.mrs90:.0f}")]):
        fig.text(0.47, y0 + 0.15 - i * 0.022, k, fontsize=6.0, color=INK3); fig.text(0.64, y0 + 0.15 - i * 0.022, v, fontsize=6.1, color=INK, ha="right", fontweight="bold")
    if r == 0:
        fig.text(0.13, 0.945, "Admission Tmax (penumbra) + core", fontsize=6.3, color=INK2, ha="center"); fig.text(0.34, 0.945, "Follow-up DWI", fontsize=6.3, color=INK2, ha="center")
cax = fig.add_axes([0.05, 0.488, 0.16, 0.008]); cb = fig.colorbar(imt, cax=cax, orientation="horizontal"); cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=5.6, length=1.5); cb.set_label("Tmax, s", fontsize=5.8, color=INK2, labelpad=1)
head(fig, 0.005, 0.995, "A", "Near-complete vs complete reperfusion", "Illustrative cases with comparable penumbra")

# B penumbral infarction by Tmax, 2c vs 3 (cohort)
fp = rd("paper2_fingerprint.csv"); tm = [7, 9, 12, 17, 24]
axb = fig.add_axes([0.73, 0.55, 0.24, 0.36]); axes(axb)
for grade, col, off in [("3", COMP, -0.12), ("2c", FAIL, 0.12)]:
    v = [fp[fp.analysis == f"descriptive: penumbral infarct %, eTICI {grade}, Tmax ~{t} s"].estimate.iloc[0] for t in tm]
    axb.plot(np.arange(5) + off, v, "-o", color=col, lw=1.2, ms=3.6)
    axb.text(2.0 + off, v[2] + (4.5 if grade == "2c" else -4.5), f"eTICI {grade}", color=col, fontsize=6.4, fontweight="bold", ha="right", va="center")
axb.set_xticks(range(5)); axb.set_xticklabels(["6–8", "8–10", "10–14", "14–20", "≥ 20"]); axb.set_xlabel("Admission Tmax, s"); axb.set_ylabel("Penumbral voxels infarcted, %"); axb.set_ylim(0, 45)
mi = rd("isles_2c3_mi.csv").iloc[0]
axb.text(0.02, 0.98, f"Penumbra lost, 2c vs 3: ×{mi.ratio:.1f} ({mi.lo:.1f}–{mi.hi:.1f}), P {ptxt(mi.p)}", transform=axb.transAxes, fontsize=5.8, color=INK2, va="top")
head(fig, 0.67, 0.995, "B", "More penumbra dies after 2c", "ISLES'24, n = 97 (22 eTICI 2c)")

# C HeadSOAR clinical effects
hs = rd("paper2_headsoar_2c3.csv"); ci_ = rd("paper2_clinical_ideas.csv")
rowsC = [("90-day mRS (common OR)", g(hs, "S6a eTICI 2c vs 3, 90-day mRS common OR (adjusted)")), ("7-day NIHSS (ratio)", g(hs, "S6b eTICI 2c vs 3, 7-day NIHSS")),
         ("Symptomatic ICH (OR)", ci_[ci_.analysis == "sICH OR eTICI 2c vs 3 (adjusted)"].iloc[0]), ("Malignant edema (OR)", ci_[ci_.analysis == "MLCEREDE OR eTICI 2c vs 3 (adjusted)"].iloc[0])]
axc = fig.add_axes([0.2, 0.08, 0.2, 0.3]); axes(axc, grid="x", left=False); axc.set_xscale("log")
for i, (lab, rr) in enumerate(rowsC):
    yv = 3 - i; dot_ci(axc, yv, rr.estimate, rr.lo, rr.hi, FAIL)
    axc.text(-0.05, yv, lab, ha="right", va="center", fontsize=6.0, color=INK, transform=axc.get_yaxis_transform())
    axc.text(1.04, yv, f"{rr.estimate:.2f} ({rr.lo:.2f}–{rr.hi:.2f})\nP {ptxt(rr.p)}", ha="left", va="center", fontsize=5.5, color=INK2, transform=axc.get_yaxis_transform(), linespacing=1.0)
axc.axvline(1, color=INK3, lw=0.6, ls=(0, (2, 2))); axc.set_xlim(0.8, 3.5); axc.set_xticks([1, 1.5, 2, 3]); axc.set_xticklabels(["1", "1.5", "2", "3"])
axc.set_ylim(-0.6, 3.6); axc.set_yticks([]); axc.set_xlabel("eTICI 2c vs 3 (95% CI)")
head(fig, 0.005, 0.45, "C", "Clinical consequences (HeadSOAR, n ≈ 1,160)", "Adjusted for age, sex, NIHSS, ASPECTS, IVT, occlusion, anaesthesia, time, group")

# D triangulation
s5 = g(fp, "S5 implied common OR"); hsr = g(hs, "S6a eTICI 2c vs 3, 90-day mRS common OR (adjusted)")
axd = fig.add_axes([0.74, 0.1, 0.22, 0.26]); axes(axd, grid="x", left=False); axd.set_xscale("log")
axd.plot([s5.lo, s5.hi], [1, 1], color=PART, lw=3, alpha=0.45, solid_capstyle="butt"); axd.plot(s5.estimate, 1, "D", ms=5, color=PART)
dot_ci(axd, 0, hsr.estimate, hsr.lo, hsr.hi, FAIL)
axd.text(-0.04, 1, "Predicted from tissue\n(ISLES'24; median, IQR)", ha="right", va="center", fontsize=5.9, transform=axd.get_yaxis_transform(), color=INK)
axd.text(-0.04, 0, "Observed in trial\n(HeadSOAR; 95% CI)", ha="right", va="center", fontsize=5.9, transform=axd.get_yaxis_transform(), color=INK)
for yv, rr in [(1, s5), (0, hsr)]:
    axd.text(1.03, yv, f"{rr.estimate:.2f}", ha="left", va="center", fontsize=6.2, fontweight="bold", transform=axd.get_yaxis_transform(), color=INK)
axd.axvline(1, color=INK3, lw=0.6, ls=(0, (2, 2))); axd.set_xlim(0.9, 2.6); axd.set_xticks([1, 1.5, 2, 2.5]); axd.set_xticklabels(["1", "1.5", "2", "2.5"])
axd.set_ylim(-0.6, 1.6); axd.set_yticks([]); axd.set_xlabel("90-day mRS common OR, eTICI 2c vs 3")
head(fig, 0.5, 0.45, "D", "Tissue predicts the clinical penalty", "Two independent datasets, two routes, one estimate")
save(fig, os.path.join(OUT, "Figure3_tici2c_vs_3"))

# =============================================================== FIGURE 2: vulnerable, not doomed; tissue clock vs wall clock
ex = rd("paper2_waterclock_expansion.csv")
fig = plt.figure(figsize=(W, 6.4))
# A: 2 x 2 infarct % of penumbra
axa = fig.add_axes([0.08, 0.57, 0.36, 0.33]); axes(axa)
vals = {(g_, w_): ex[ex.analysis == f"descriptive: penumbral infarct %, eTICI {g_}, {w_}"].estimate.iloc[0] for g_ in ["3", "2c"] for w_ in ["non-committed", "committed"]}
xs_ = {"non-committed": 0, "committed": 1}
for g_, col, off in [("3", COMP, -0.18), ("2c", FAIL, 0.18)]:
    for w_, x_ in xs_.items():
        v = vals[(g_, w_)]
        axa.bar(x_ + off, v, width=0.34, color=col, alpha=0.9 if w_ == "committed" else 0.55, edgecolor="white", lw=0.6)
        axa.text(x_ + off, v + 0.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.3, color=INK, fontweight="bold")
axa.set_xticks([0, 1]); axa.set_xticklabels(["Low water\n(NWU < 4%)", "Water-laden, 'vulnerable'\n(NWU ≥ 4%)"]); axa.set_ylim(0, 38)
axa.set_ylabel("Penumbra that infarcted, %")
axa.text(0.82, 34, "eTICI 3", color=COMP, fontsize=6.6, fontweight="bold", ha="right"); axa.text(1.18, 34, "eTICI 2c", color=FAIL, fontsize=6.6, fontweight="bold")
r_nc = ex[ex.analysis.str.startswith("eTICI 2c vs 3 OR for infarction, non-committed")].iloc[0]; r_c = ex[ex.analysis.str.startswith("eTICI 2c vs 3 OR for infarction, committed")].iloc[0]
axa.text(0, -0.21, f"2c vs 3: OR {r_nc.estimate:.1f}, P {ptxt(r_nc.p)}", transform=axa.get_xaxis_transform(), ha="center", fontsize=5.8, color=INK2)
axa.text(1, -0.21, f"2c vs 3: OR {r_c.estimate:.1f}, P {ptxt(r_c.p)}", transform=axa.get_xaxis_transform(), ha="center", fontsize=5.8, color=INK2)
head(fig, 0.005, 0.995, "A", "Vulnerable, not doomed", f"With complete reperfusion {100 - vals[('3', 'committed')]:.0f}% of water-laden penumbra survives; after 2c it is lost")

# B: tissue clock vs wall clock
rowsB = [("Penumbra infarction", "penumbral infarction OR, penumbral NWU", "penumbral infarction OR, onset-to-imaging time"),
         ("3-month mRS", "3-month mRS common OR, penumbral NWU", "3-month mRS common OR, onset-to-imaging time")]
axb = fig.add_axes([0.66, 0.57, 0.24, 0.33]); axes(axb, grid="x", left=False); axb.set_xscale("log")
y_ = 3.2
for lab, kn, kt in rowsB:
    rn = ex[ex.analysis.str.startswith(kn)].iloc[0]; rt = ex[ex.analysis.str.startswith(kt)].iloc[0]
    axb.text(-0.05, y_ + 0.15, lab, ha="right", va="center", fontsize=6.3, fontweight="bold", color=INK, transform=axb.get_yaxis_transform())
    for yy, rr, col, nm in [(y_ - 0.35, rn, FAIL, "Tissue water"), (y_ - 0.95, rt, GREY, "Time since onset")]:
        dot_ci(axb, yy, rr.estimate, rr.lo, rr.hi, col)
        axb.text(-0.05, yy, nm, ha="right", va="center", fontsize=6.0, color=col, transform=axb.get_yaxis_transform())
        axb.text(1.04, yy, f"{rr.estimate:.2f}  P {ptxt(rr.p)}", ha="left", va="center", fontsize=5.6, color=INK2, transform=axb.get_yaxis_transform())
    y_ -= 2.0
axb.axvline(1, color=INK3, lw=0.6, ls=(0, (2, 2))); axb.set_xlim(0.7, 6.5); axb.set_xticks([1, 2, 4]); axb.set_xticklabels(["1", "2", "4"])
axb.set_ylim(-0.4, 3.6); axb.set_yticks([]); axb.set_xlabel("OR per SD (mutually adjusted)"); axb.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
wk = ex[ex.analysis.str.startswith("wake-up strokes only")].iloc[0]
axb.text(-0.45, 1.06, f"Wake-up strokes (onset unknown): OR per 2% water uptake {wk.estimate:.2f}, P {ptxt(wk.p)}", transform=axb.transAxes, fontsize=5.8, color=FAIL, va="bottom")
head(fig, 0.5, 0.995, "B", "The tissue clock beats the wall clock", "Water and time since onset in the same model (n = 67 with known time)")

# C: water matters in moderate as well as severe hypoperfusion
axc = fig.add_axes([0.21, 0.09, 0.2, 0.3]); axes(axc, grid="x", left=False)
rowsC = [("Moderate (Tmax 6–10 s)", ex[ex.analysis.str.startswith("OR per 2% NWU, Tmax 6-10")].iloc[0]),
         ("Severe (Tmax ≥ 10 s)", ex[ex.analysis.str.startswith("OR per 2% NWU, Tmax >= 10")].iloc[0])]
im_all = rd("paper2_imaging_all.csv"); w_ = g(im_all, "within-patient")
rowsC.append(("Within the same patient", w_))
for i, (lab, rr) in enumerate(rowsC):
    yv = len(rowsC) - 1 - i; dot_ci(axc, yv, rr.estimate, rr.lo, rr.hi, FAIL, filled=(i < 2))
    axc.text(-0.05, yv, lab, ha="right", va="center", fontsize=6.0, color=INK, transform=axc.get_yaxis_transform())
    axc.text(1.04, yv, f"{rr.estimate:.2f}  P {ptxt(rr.p)}", ha="left", va="center", fontsize=5.6, color=INK2, transform=axc.get_yaxis_transform())
axc.axvline(1, color=INK3, lw=0.6, ls=(0, (2, 2))); axc.set_xlim(0.98, 1.16); axc.set_xticks([1.0, 1.05, 1.10, 1.15]); axc.set_ylim(-0.6, len(rowsC) - 0.4); axc.set_yticks([])
axc.set_xlabel("OR of penumbral infarction per 2% water uptake")
head(fig, 0.005, 0.47, "C", "A penumbra-wide signal", "Holds in moderate hypoperfusion, far from the core and within patients")

# D: poor collaterals -> more water
Pp = P.dropna(subset=["im2_rcbv_pen_med", "im2_nwu_pen_med"])
axd = fig.add_axes([0.62, 0.09, 0.32, 0.3]); axes(axd)
axd.scatter(Pp.im2_rcbv_pen_med, Pp.im2_nwu_pen_med, s=9, color=PART, alpha=0.55, lw=0)
bb = np.polyfit(Pp.im2_rcbv_pen_med, Pp.im2_nwu_pen_med, 1); xx = np.linspace(Pp.im2_rcbv_pen_med.quantile(.02), Pp.im2_rcbv_pen_med.quantile(.98), 50)
axd.plot(xx, np.polyval(bb, xx), color=INK, lw=1.0)
e5 = ex[ex.analysis == "predictor of median penumbral NWU (%): rcbv_z"].iloc[0]
axd.set_xlim(Pp.im2_rcbv_pen_med.quantile(.01), Pp.im2_rcbv_pen_med.quantile(.99)); axd.set_ylim(Pp.im2_nwu_pen_med.quantile(.01), Pp.im2_nwu_pen_med.quantile(.99))
axd.set_xlabel("Penumbral relative CBV (collateral blood volume)"); axd.set_ylabel("Median penumbral water uptake, %")
head(fig, 0.5, 0.47, "D", "Poor collaterals, more water", f"One dot per patient (n = {len(Pp)}); adjusted {e5.estimate:+.1f}% per SD rCBV, P {ptxt(e5.p)}")
save(fig, os.path.join(OUT, "Figure2_vulnerable_not_doomed"))
print("saved", OUT)
