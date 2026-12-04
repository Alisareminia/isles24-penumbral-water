"""Tier-1 figures, RENDER ONLY (no statistics). Inputs: the isles24-fig-data kernel output (example-case slices and
observed-rate curves) and the estimates below, copied from results/*.csv (file and row named on every entry).
Edit layout here and re-push: about a minute per run."""
import glob, os, urllib.request, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy import ndimage as ndi
warnings.filterwarnings("ignore")

OUT = "/kaggle/working"
DATA = os.path.dirname(sorted(glob.glob("/kaggle/input/**/fd_curve_nwu_tmax.csv", recursive=True))[0])
rd = lambda f: pd.read_csv(os.path.join(DATA, f))

# ------------------------------------------------------------------ fonts and house style (figv7 palette, OKLab-checked)
FONT = "DejaVu Sans"
try:
    for f in ["SourceSans3-Regular.ttf", "SourceSans3-Semibold.ttf", "SourceSans3-Bold.ttf", "SourceSans3-It.ttf"]:
        p = f"/tmp/{f}"; urllib.request.urlretrieve(f"https://github.com/adobe-fonts/source-sans/raw/release/TTF/{f}", p); fm.fontManager.addfont(p)
    FONT = "Source Sans 3"
except Exception as e:
    print("font fallback:", e)
INK, INK2, INK3, HAIR = "#15181d", "#4b515c", "#8a9099", "#c9cdd3"
WAT, LOW, SWL, GREY = "#a1283a", "#2a6478", "#d98c1f", "#8f949c"     # water/risk, low-water/reference, swelling, n.s.
WAT_L = "#d9808c"
CSFC, INFC = "#4fb3d9", "#35d0c4"
WATER = LinearSegmentedColormap.from_list("water", ["#24607a", "#8fb3c7", "#f2f0ec", "#e7a189", "#a1283a", "#5e0f1f"])
SWC = LinearSegmentedColormap.from_list("sw", ["#24607a", "#9cc3d3", "#f2f0ec", "#f0c27a", "#d98c1f", "#7a4a06"])
TMAXC = LinearSegmentedColormap.from_list("tm", ["#fbefc5", "#f0c27a", "#e07b4f", "#a1283a", "#4a0f1c"])
MRS7 = ["#1f5a70", "#4f8aa3", "#9dc0cf", "#dcd8d0", "#ecb39b", "#d0705f", "#8e1f33"]
W = 7.2
plt.rcParams.update({
    "font.family": FONT, "font.size": 7.4, "axes.linewidth": 0.55, "axes.edgecolor": INK2,
    "xtick.labelsize": 6.9, "ytick.labelsize": 6.9, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.55, "ytick.major.width": 0.55, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "axes.labelcolor": INK, "axes.labelsize": 7.3, "legend.fontsize": 6.6, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white", "lines.solid_capstyle": "round"})


def axes(ax, grid="y", left=True):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_position(("outward", 4))
    if not left:
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    if grid:
        ax.grid(axis=grid, color=HAIR, lw=0.5, ls=(0, (1, 2)), zorder=0)
    ax.set_axisbelow(True)


def head(fig, x, y, letter, title, sub=None):
    h = fig.get_size_inches()[1]
    fig.text(x, y, letter, fontsize=12.5, fontweight="bold", color=INK, va="top")
    fig.text(x + 0.027, y - 0.004, title, fontsize=8.6, fontweight="bold", color=INK, va="top")
    if sub:
        fig.text(x + 0.027, y - 0.165 / h, sub, fontsize=7.0, color=INK3, va="top")


def ptxt(p):
    return "P < 0.001" if p < 0.001 else f"P = {p:.3f}" if (p < 0.01 or 0.045 <= p < 0.055) else f"P = {p:.2f}"


def ci(e, l, h, d=2):
    return f"{e:.{d}f} ({l:.{d}f}–{h:.{d}f})"


def dot(ax, y, e, l, h, c, filled=True, ms=4.6, lw=1.25):
    ax.plot([l, h], [y, y], color=c, lw=lw, zorder=3, solid_capstyle="round")
    ax.plot(e, y, "o", ms=ms, mfc=c if filled else "white", mec=c, mew=1.2, zorder=4)


def forest(ax, rows, lim, ticks, xlabel, colx=1.04, pcol=1.42, fs=7.0):
    """rows: dicts with label (+est, lo, hi, p, color) or section rows (label only)."""
    n = len(rows); tr = ax.get_yaxis_transform()
    for i, r in enumerate(rows):
        y = n - 1 - i
        if r.get("est") is None:
            ax.text(-0.02, y - 0.05, r["label"], transform=tr, ha="right", va="center", fontsize=fs, fontweight="bold", color=INK)
            ax.plot([-0.9, (pcol or colx + 0.6) + 0.18], [y - 0.5, y - 0.5], transform=tr, color=HAIR, lw=0.4, clip_on=False)
            continue
        sig = r.get("p", 0) < 0.05; c = r.get("color", WAT) if sig else GREY
        dot(ax, y, r["est"], r["lo"], r["hi"], c, filled=sig)
        ax.text(-0.02, y, r["label"], transform=tr, ha="right", va="center", fontsize=fs, color=INK if sig else INK2)
        ax.text(colx, y, ci(r["est"], r["lo"], r["hi"], r.get("d", 2)), transform=tr, ha="left", va="center", fontsize=fs - 0.3, color=INK if sig else INK2)
        if pcol:
            ax.text(pcol, y, ptxt(r["p"]).replace("P = ", "").replace("P < ", "<"), transform=tr, ha="left", va="center", fontsize=fs - 0.3, color=INK if sig else INK2)
    ax.text(colx, n - 0.25, "OR (95% CI)", transform=tr, ha="left", va="bottom", fontsize=fs - 0.4, fontweight="bold", color=INK2)
    if pcol:
        ax.text(pcol, n - 0.25, "P", transform=tr, ha="left", va="bottom", fontsize=fs - 0.4, fontweight="bold", color=INK2)
    ax.set_ylim(-0.6, n - 0.3); ax.set_yticks([]); ax.set_xscale("log"); ax.minorticks_off()
    ax.set_xlim(*lim); ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.axvline(1, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=1); ax.set_xlabel(xlabel)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_position(("outward", 3)); ax.tick_params(axis="y", length=0)


def save(fig, name):
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{e}"), dpi=400 if e == "png" else None)
    plt.close(fig); print("saved", name, flush=True)


# ------------------------------------------------------------------ image helpers
def case(sid):
    z = np.load(sorted(glob.glob(f"/kaggle/input/**/case_{sid}.npz", recursive=True))[0]); return {k: z[k] for k in z.files}


def box(d, pad=6):
    ii, jj = np.where(d["brain"]); a, b, c, e = ii.min() - pad, ii.max() + pad, jj.min() - pad, jj.max() + pad
    h, w = b - a, e - c; s = max(h, w)
    a, c = a - (s - h) // 2, c - (s - w) // 2
    return max(a, 0), a + s, max(c, 0), c + s


def ct(ax, d, b, lo=0, hi=80):
    a, b_, c, e = b; ax.imshow(np.where(d["brain"], d["ncct"], -50)[a:b_, c:e], cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
    ax.set_axis_off()


def outline(ax, m, b, color, lw=0.9, ls="solid"):
    a, b_, c, e = b; m = m[a:b_, c:e]
    if m.any():
        ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=lw, linestyles=ls)


def smooth_in(v, m, s=1.0):
    w = np.where(m & np.isfinite(v), v, 0.0); k = (m & np.isfinite(v)).astype(float)
    return np.where(m, ndi.gaussian_filter(w, s) / np.maximum(ndi.gaussian_filter(k, s), 1e-3), np.nan)


def tmax_map(ax, d, b):
    a, b_, c, e = b; ct(ax, d, b)
    im = ax.imshow(np.where(d["hyp"], d["tmax"], np.nan)[a:b_, c:e], cmap=TMAXC, vmin=6, vmax=20, alpha=0.9, interpolation="bilinear")
    outline(ax, d["core"], b, INK, 1.0); return im


def nwu_map(ax, d, b):
    a, b_, c, e = b; ct(ax, d, b)
    im = ax.imshow(smooth_in(d["nwu"], d["pen"])[a:b_, c:e], cmap=WATER, norm=TwoSlopeNorm(0, -6, 12), alpha=0.95, interpolation="bilinear")
    outline(ax, d["pen"], b, INK2, 0.45); return im


def dwi(ax, d, b):
    a, b_, c, e = b; x = d["dwi"][a:b_, c:e]; lo, hi = np.percentile(x[x > 0], [1, 99.6]) if (x > 0).any() else (0, 1)
    ax.imshow(x, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear"); ax.set_axis_off()
    outline(ax, d["pen"], b, SWL, 0.8, "dashed"); outline(ax, d["final"], b, INFC, 1.15)


def scalebar(ax, d, b, mm=20):
    px = mm / float(d["zooms"][0]); s = b[1] - b[0]
    ax.plot([s * 0.06, s * 0.06 + px], [s * 0.94, s * 0.94], color="white", lw=1.4, solid_capstyle="butt")
    ax.text(s * 0.06 + px / 2, s * 0.905, f"{mm} mm", color="white", fontsize=5.6, ha="center", va="bottom")


def cbar(fig, im, rect, label, ticks=None):
    cax = fig.add_axes(rect); cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.0, length=1.6, pad=1.2); cb.set_label(label, fontsize=6.3, color=INK2, labelpad=1.5)


CASES = rd("fd_cases.csv").set_index("subject_id")
HIGH, LOWC = "sub-stroke0078", "sub-stroke0091"
PTALL = rd("fd_patients.csv").set_index("subject_id")
SWCASE = "sub-stroke0095" if glob.glob("/kaggle/input/**/case_sub-stroke0095.npz", recursive=True) else "sub-stroke0145"   # illustrative: swelling with little hypodensity

# ================================================================== FIGURE 1: design and measurement
fig = plt.figure(figsize=(W, 7.0))
head(fig, 0.012, 0.992, "A", "Study design", "ISLES'24 public cohort: admission non-contrast CT and CT perfusion, follow-up MRI, 3-month outcome")
ax = fig.add_axes([0.01, 0.735, 0.98, 0.19]); ax.set_xlim(0, 100); ax.set_ylim(0, 30); ax.set_axis_off()
steps = [("1  Admission imaging", ["Non-contrast CT + CT perfusion", "149 patients · 2 centres", "Munich 100 · Zurich 49"], INK2),
         ("2  CT-perfusion penumbra", ["Tmax > 6 s, outside the core", "core = rCBF < 30%", "143 patients · 32.3 M voxels"], SWL),
         ("3  Water on the same CT", ["Net water uptake per voxel", "NWU = 1 − HU / HU mirror", "9 × 9-voxel tissue mean"], WAT),
         ("4  Fate and outcome", ["Follow-up MRI (day 2–9):", "which penumbra infarcted", "3-month mRS (n = 124)"], LOW)]
for i, (t, lines, c) in enumerate(steps):
    x0 = 1 + i * 25
    ax.add_patch(FancyBboxPatch((x0, 2), 21.5, 25, boxstyle="round,pad=0,rounding_size=1.6", fc="#fbfaf8", ec=HAIR, lw=0.7))
    ax.add_patch(FancyBboxPatch((x0, 24.2), 21.5, 2.8, boxstyle="round,pad=0,rounding_size=1.2", fc=c, ec="none"))
    ax.text(x0 + 1.4, 20.8, t, fontsize=7.9, fontweight="bold", color=INK, va="center")
    for k, l in enumerate(lines):
        ax.text(x0 + 1.4, 15.4 - k * 4.6, l, fontsize=7.0, color=INK2 if k else INK, va="center")
    if i < 3:
        ax.add_patch(FancyArrowPatch((x0 + 22.1, 14.5), (x0 + 24.4, 14.5), arrowstyle="-|>", mutation_scale=8, color=INK3, lw=0.9))

head(fig, 0.012, 0.715, "B", "How water marks the penumbra that dies: two patients, both completely reperfused (eTICI 3)",
     "Same reperfusion, similar penumbra volume, different water on the admission CT")
colx = [0.155, 0.36, 0.565, 0.77]; wd = 0.2; colt = ["Admission NCCT", "CT perfusion: Tmax (core outlined)", "Water uptake in the penumbra", "Follow-up DWI"]
for x, t in zip(colx, colt):
    fig.text(x + wd / 2, 0.645, t, fontsize=7.0, color=INK2, ha="center", va="bottom")
for r, (sid, lab, c) in enumerate([(HIGH, "High water", WAT), (LOWC, "Low water", LOW)]):
    d = case(sid); b = box(d); y0 = 0.43 - r * 0.225; p = CASES.loc[sid]
    a0 = fig.add_axes([colx[0], y0, wd, 0.205]); ct(a0, d, b); scalebar(a0, d, b)
    im_t = tmax_map(fig.add_axes([colx[1], y0, wd, 0.205]), d, b)
    im_w = nwu_map(fig.add_axes([colx[2], y0, wd, 0.205]), d, b)
    dwi(fig.add_axes([colx[3], y0, wd, 0.205]), d, b)
    fig.text(0.012, y0 + 0.19, lab, fontsize=8.6, fontweight="bold", color=c, va="top")
    lost = 100 * p.pen_lost_cov_ml / p.pen_cov_ml
    for k, (kk, vv) in enumerate([("median water", f"{p.im2_nwu_pen_med:+.1f}%"), ("penumbra", f"{p.pen_cov_ml:.0f} mL"),
                                  ("infarcted", f"{p.pen_lost_cov_ml:.0f} mL ({lost:.0f}%)" if lost >= 1 else "< 1%"), ("3-month mRS", f"{p.mrs90:.0f}")]):
        fig.text(0.012, y0 + 0.15 - k * 0.034, kk, fontsize=6.6, color=INK3, va="top")
        fig.text(0.012, y0 + 0.135 - k * 0.034, vv, fontsize=7.4, color=INK, fontweight="bold", va="top")
cbar(fig, im_t, [colx[1] + 0.03, 0.16, wd - 0.06, 0.009], "Tmax, s", [6, 10, 15, 20])
cbar(fig, im_w, [colx[2] + 0.03, 0.16, wd - 0.06, 0.009], "Net water uptake, %", [-6, 0, 6, 12])
lx = colx[3] + 0.01
fig.lines += [plt.Line2D([lx, lx + 0.025], [0.172, 0.172], color=INFC, lw=1.4, transform=fig.transFigure),
              plt.Line2D([lx, lx + 0.025], [0.148, 0.148], color=SWL, lw=1.0, ls=(0, (2.5, 1.5)), transform=fig.transFigure)]
fig.text(lx + 0.032, 0.172, "final infarct", fontsize=6.4, color=INK2, va="center"); fig.text(lx + 0.032, 0.148, "CT-perfusion penumbra", fontsize=6.4, color=INK2, va="center")
fig.text(0.012, 0.06, "Illustrative cases. Images are one axial slice at the level of the largest penumbra; water map smoothed for display only. "
         "All statistics are voxel-level models across 143 patients (Figures 2–6).", fontsize=6.3, color=INK3)
save(fig, "Figure1_design_and_cases")

# ================================================================== FIGURE 2: water marks the penumbra that dies
fig = plt.figure(figsize=(W, 6.9))
C1 = rd("fd_curve_nwu_tmax.csv"); WP = rd("fd_within_patient.csv")
head(fig, 0.012, 0.99, "A", "More water, more infarction, at the same perfusion", "Observed % of penumbra that infarcted, by water band")
ax = fig.add_axes([0.085, 0.585, 0.38, 0.30]); axes(ax)
for st, c, lab in [("Tmax 6-10 s", WAT_L, "Tmax 6–10 s"), ("Tmax >= 10 s", WAT, "Tmax ≥ 10 s")]:
    s = C1[C1.stratum == st].sort_values("bin"); x = s.bin.values
    ax.fill_between(x, s.lo, s.hi, color=c, alpha=0.11, lw=0); ax.plot(x, s.pct, color=c, lw=1.8)
    ax.plot(x, s.pct, "o", ms=4.2, color=c, mec="white", mew=0.9, zorder=4)
    ax.text(x[-1] + 0.15, s.pct.values[-1], lab, color=c, fontsize=7.0, fontweight="bold", va="center")
lab7 = C1[C1.stratum == "Tmax 6-10 s"].sort_values("bin").label.str.replace("-", "−").str.replace(">=", "≥").str.replace(" to ", "–").values
ax.set_xticks(range(7)); ax.set_xticklabels(lab7, fontsize=6.6); ax.set_xlim(-0.4, 7.4)
ax.set_xlabel("Net water uptake in the voxel, %"); ax.set_ylabel("Penumbra that infarcted, %"); ax.set_ylim(0, None)

head(fig, 0.53, 0.99, "B", "Same pattern inside each patient", "Quintiles of water within each patient's own penumbra")
ax = fig.add_axes([0.6, 0.585, 0.36, 0.30]); axes(ax)
cols = [LOW, "#7e9fae", GREY, WAT_L, WAT]
for i, r in WP.iterrows():
    ax.bar(i, r.pct, width=0.62, color=cols[i], alpha=0.9, zorder=3, edgecolor="white", lw=0.6)
    ax.plot([i, i], [r.lo, r.hi], color=INK, lw=0.9, zorder=4)
    ax.text(i, r.hi + 0.5, f"{r.pct:.1f}%", ha="center", va="bottom", fontsize=6.7, color=INK)
ax.set_xticks(range(5)); ax.set_xticklabels(["Q1\nlowest", "Q2", "Q3", "Q4", "Q5\nhighest"], fontsize=6.7)
ax.set_xlabel("Water quintile within the patient's own penumbra"); ax.set_ylabel("Penumbra that infarcted, %")
rr = WP.pct.iloc[-1] / WP.pct.iloc[0]
ax.text(0, max(WP.hi) + 3.6, f"× {rr:.1f} from lowest to highest quintile · n = {int(WP.n_pat.iloc[0])} patients", ha="left", fontsize=6.9, color=INK, fontweight="bold")
ax.set_ylim(0, max(WP.hi) + 6.5)

head(fig, 0.012, 0.47, "C", "Odds of penumbral infarction per +2% water: robust to adjustment, setting and definition",
     "Voxel-level binomial models, patient-clustered 95% CIs")
rows = [{"label": "Adjustment"},
        {"label": "Tmax and rCBF (primary)", "est": 1.0844, "lo": 1.0534, "hi": 1.1164, "p": 4.5e-8},            # paper2_imaging_all.csv I2 PRIMARY
        {"label": "Within the same patient", "est": 1.0572, "lo": 1.0288, "hi": 1.0864, "p": 6.3e-5},            # I2 within-patient
        {"label": "All four perfusion maps + depth + distance to core", "est": 1.0223, "lo": 1.0120, "hi": 1.0328, "p": 2.2e-5},  # paper2_expansion_K1.csv K1a
        {"label": "   … and within the same patient", "est": 1.0129, "lo": 1.0049, "hi": 1.0210, "p": 0.0015},        # K1a within-patient
        {"label": "Setting"},
        {"label": "Moderate hypoperfusion (Tmax 6–10 s)", "est": 1.0769, "lo": 1.0375, "hi": 1.1178, "p": 9.8e-5},   # paper2_waterclock_expansion.csv E2
        {"label": "Severe hypoperfusion (Tmax ≥ 10 s)", "est": 1.0946, "lo": 1.0665, "hi": 1.1235, "p": 1e-11},     # E2
        {"label": "Reperfused (eTICI 2c–3)", "est": 1.0841, "lo": 1.0466, "hi": 1.1228, "p": 6.7e-6},              # I2 2c3 only
        {"label": "Wake-up stroke (onset unknown)", "est": 1.0897, "lo": 1.0274, "hi": 1.1557, "p": 0.0042},       # E3
        {"label": "Water definition"},
        {"label": "Without voxels next to CSF", "est": 1.0965, "lo": 1.0611, "hi": 1.1330, "p": 3.7e-8},           # paper2_nwu_e4_robust.csv R
        {"label": "Smaller window (5 × 5)", "est": 1.0686, "lo": 1.0429, "hi": 1.0949, "p": 9.2e-8},
        {"label": "Larger window (15 × 15)", "est": 1.1069, "lo": 1.0684, "hi": 1.1469, "p": 1.9e-8},
        {"label": "No mirroring (depth-matched reference)", "est": 1.0428, "lo": 1.0053, "hi": 1.0817, "p": 0.025}]
ax = fig.add_axes([0.42, 0.075, 0.33, 0.33]); forest(ax, rows, (0.98, 1.17), [1, 1.05, 1.1, 1.15], "Odds ratio per +2% net water uptake", colx=1.05, pcol=1.5, fs=6.9)
save(fig, "Figure2_water_marks_dying_penumbra")

# ================================================================== FIGURE 3: disability
fig = plt.figure(figsize=(W, 4.5))
T = pd.DataFrame({"tertile": ["Low", "Middle", "High"], "n": [29, 28, 29],             # paper2_figure_data/fig1C_mrs_by_tertile.csv
                  "m": [[41.38, 20.69, 6.90, 10.34, 10.34, 3.45, 6.90], [14.29, 28.57, 7.14, 14.29, 21.43, 3.57, 10.71], [0.0, 27.59, 17.24, 10.34, 13.79, 3.45, 27.59]],
                  "rng": ["18–38%", "39–49%", "50–73%"]})
head(fig, 0.012, 0.985, "A", "3-month mRS by water-laden share of the penumbra", "Reperfused patients (eTICI 2c–3), tertiles of penumbra with NWU ≥ 4%")
ax = fig.add_axes([0.2, 0.555, 0.74, 0.29])
for i, r in T.iterrows():
    y = 2 - i; left = 0
    for k, w in enumerate(r.m):
        ax.barh(y, w, left=left, height=0.62, color=MRS7[k], edgecolor="white", lw=0.8)
        if w >= 6:
            ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=6.6, color="white" if k in (0, 1, 5, 6) else INK)
        left += w
    ax.text(-1.5, y + 0.08, f"{r.tertile} water", ha="right", va="center", fontsize=7.3, fontweight="bold", color=[LOW, GREY, WAT][i])
    ax.text(-1.5, y - 0.2, f"{r.rng} · n = {r.n}", ha="right", va="center", fontsize=6.4, color=INK3)
for k in range(7):
    ax.text((k + 0.5) * 100 / 7, 2.62, f"mRS {k}", ha="center", va="center", fontsize=6.4, color=INK2)
    ax.add_patch(plt.Rectangle((k * 100 / 7 + 1.5, 2.43), 100 / 7 - 3, 0.07, color=MRS7[k], clip_on=False))
ax.set_xlim(0, 100); ax.set_ylim(-0.45, 2.75); ax.set_yticks([]); ax.set_xlabel("Patients, %")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)

head(fig, 0.012, 0.42, "B", "Water and worse outcome", "Common OR for a worse 3-month mRS (ordinal)")
rows = [{"label": "Per +2% water (+ core, penumbra)", "est": 1.3285, "lo": 1.0823, "hi": 1.6307, "p": 0.0066},      # paper2_imaging_all.csv I2-rob
        {"label": "Per +2% water, eTICI 2c–3", "est": 1.6562, "lo": 1.3019, "hi": 2.1068, "p": 4.0e-5},           # I2-rob 2c-3
        {"label": "Water ≥ 4% vs < 4%", "est": 2.2458, "lo": 1.0369, "hi": 4.8640, "p": 0.040},                    # I2-rob
        {"label": "Per +10% water-laden share, eTICI 2c–3", "est": 2.3738, "lo": 1.5583, "hi": 3.6161, "p": 5.7e-5}]  # N1
ax = fig.add_axes([0.33, 0.1, 0.12, 0.2]); forest(ax, rows, (0.8, 5.5), [1, 2, 4], "Common odds ratio", colx=1.1, pcol=1.95, fs=6.8)

head(fig, 0.6, 0.42, "C", "About 40% runs through tissue that dies", "Mediation (n = 124), bootstrap CIs")
ax = fig.add_axes([0.6, 0.02, 0.39, 0.32]); ax.set_xlim(0, 100); ax.set_ylim(0, 70); ax.set_axis_off()
nodes = {"w": (13, 30, "Water-laden\npenumbra", WAT), "i": (50, 57, "Penumbra\nthat infarcts", SWL), "m": (87, 30, "3-month\nmRS", LOW)}
for k, (x, y, t, c) in nodes.items():
    ax.add_patch(FancyBboxPatch((x - 11.5, y - 7), 23, 14, boxstyle="round,pad=0,rounding_size=2.5", fc="white", ec=c, lw=1.3))
    ax.text(x, y, t, ha="center", va="center", fontsize=6.9, fontweight="bold", color=INK, linespacing=1.15)
for (a, b_) in [("w", "i"), ("i", "m"), ("w", "m")]:
    (x0, y0, *_), (x1, y1, *_) = nodes[a], nodes[b_]
    dx, dy = (x1 - x0), (y1 - y0); L = np.hypot(dx, dy); sx, sy = 12.5 * dx / L * (1 if dy == 0 else 0.95), 8 * dy / L
    ax.add_patch(FancyArrowPatch((x0 + (12 if dy == 0 else sx * 0.7), y0 + (0 if dy == 0 else sy)), (x1 - (12 if dy == 0 else sx * 0.7), y1 - (0 if dy == 0 else sy)),
                                 arrowstyle="-|>", mutation_scale=9, color=INK2 if dy else GREY, lw=1.1, ls="-" if dy else (0, (3, 2))))
ax.text(50, 33.5, "direct", ha="center", fontsize=6.4, color=INK3)
ax.text(50, 14, "Total OR 1.55 (1.05–2.64) · direct OR 1.31 (0.89–2.15), per +10% share", ha="center", fontsize=6.4, color=INK2)
ax.text(50, 3, "39% mediated (95% CI 10% to > 100%), P = 0.002", ha="center", fontsize=7.0, fontweight="bold", color=INK)   # H5
save(fig, "Figure3_water_and_disability")

# ================================================================== FIGURE 4: tissue clock vs wall clock
fig = plt.figure(figsize=(W, 3.7))
head(fig, 0.012, 0.975, "A", "Water explains far more than time", "Likelihood-ratio χ² added to the model (n = 67 with known onset)")
ax = fig.add_axes([0.12, 0.2, 0.25, 0.56]); axes(ax, grid="x")
bars = [("Penumbral\ninfarction", 25.76, 2.97), ("3-month\nmRS", 14.17, 1.87)]                  # paper2_novelty_F.csv F4
for i, (lab, w_, t_) in enumerate(bars):
    y = 1 - i
    ax.barh(y + 0.18, w_, height=0.32, color=WAT, zorder=3); ax.barh(y - 0.18, t_, height=0.32, color=GREY, zorder=3)
    ax.text(w_ + 0.6, y + 0.18, f"water  {w_:.1f}", va="center", fontsize=6.8, color=WAT, fontweight="bold")
    ax.text(t_ + 0.6, y - 0.18, f"time since onset  {t_:.1f}", va="center", fontsize=6.8, color=INK2)
ax.axvline(3.84, color=INK3, lw=0.6, ls=(0, (2, 2))); ax.text(4.3, 1.55, "P = 0.05", fontsize=5.9, color=INK3, ha="left")
ax.set_yticks([1, 0]); ax.set_yticklabels([b[0] for b in bars], fontsize=7.0); ax.set_xlim(0, 33); ax.set_ylim(-0.55, 1.65); ax.set_xlabel("LR χ² (1 df)")

head(fig, 0.42, 0.975, "B", "Mutually adjusted", "OR per SD, water and time in one model")
rows = [{"label": "Penumbral infarction"},
        {"label": "Water", "est": 3.013, "lo": 1.907, "hi": 4.760, "p": 2.3e-6},            # figure_numbers fig2 B (E3)
        {"label": "Time since onset", "est": 1.293, "lo": 1.029, "hi": 1.625, "p": 0.027, "color": INK2},
        {"label": "3-month mRS"},
        {"label": "Water", "est": 3.074, "lo": 1.644, "hi": 5.750, "p": 0.00044},
        {"label": "Time since onset", "est": 1.268, "lo": 0.817, "hi": 1.970, "p": 0.29}]
ax = fig.add_axes([0.53, 0.2, 0.12, 0.56]); forest(ax, rows, (0.7, 6.5), [1, 2, 4], "OR per SD", colx=1.08, pcol=None, fs=6.8)

head(fig, 0.8, 0.975, "C", "Water vs the clock", "One dot per patient")
PTS = rd("fd_patients.csv").dropna(subset=["onset_to_imaging_min", "im2_nwu_pen_med"])
ax = fig.add_axes([0.855, 0.2, 0.13, 0.56]); axes(ax, grid="both")
x = PTS.onset_to_imaging_min / 60; yv = PTS.im2_nwu_pen_med
ax.scatter(x, yv, s=11, c=np.where(yv >= 4, WAT, LOW), alpha=0.8, edgecolors="white", linewidths=0.4, zorder=3)
rho = pd.Series(x.values).rank().corr(pd.Series(yv.values).rank())
ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16"]); ax.minorticks_off()
ax.set_xlabel("Onset to CT, h"); ax.set_ylabel("Median penumbral water, %", labelpad=1)
ax.text(0.98, 0.03, f"ρ = {rho:.2f}, n = {len(PTS)}", transform=ax.transAxes, fontsize=6.4, color=INK2, va="bottom", ha="right", bbox=dict(fc="white", ec="none", pad=1))
fig.text(0.012, 0.03, "Wake-up strokes (onset unknown, n = 40): OR 1.09 per +2% water for penumbral infarction (1.03–1.16), P = 0.004.",
         fontsize=6.6, color=INK2)
save(fig, "Figure4_tissue_clock")

# ================================================================== FIGURE 5: not a write-off
fig = plt.figure(figsize=(W, 3.6))
head(fig, 0.012, 0.975, "A", "No point of no return", "Fast, complete reperfusion (eTICI 3; n = 39)")
G4 = pd.DataFrame({"lab": ["< −2", "−2–0", "0–2", "2–4", "4–8", "≥ 8"],          # paper2_expansion_G.csv G4
                   "pct": [5.54, 6.25, 6.81, 7.38, 8.46, 10.45], "lo": [2.89, 3.39, 3.84, 3.94, 4.52, 5.43], "hi": [9.19, 10.21, 11.17, 12.11, 13.23, 16.04]})
ax = fig.add_axes([0.08, 0.2, 0.25, 0.56]); axes(ax)
for i, r in G4.iterrows():
    c = WAT if i >= 4 else (WAT_L if i >= 2 else LOW)
    ax.bar(i, 100, width=0.66, color="#eef3f5", zorder=1); ax.bar(i, r.pct, width=0.66, color=c, zorder=3)
    ax.plot([i, i], [r.lo, r.hi], color=INK, lw=0.9, zorder=4); ax.text(i, r.hi + 1.3, f"{r.pct:.0f}%", ha="center", fontsize=6.6, color=INK)
ax.set_ylim(0, 30); ax.set_xticks(range(6)); ax.set_xticklabels(G4.lab, fontsize=6.4); ax.set_xlabel("Net water uptake, %"); ax.set_ylabel("Penumbra that infarcted, %")
ax.text(5, 25.5, "≈ 90% survives\neven at ≥ 8%", ha="center", fontsize=6.8, fontweight="bold", color=LOW)

head(fig, 0.37, 0.975, "B", "Delay costs tissue at every water level", "Observed, reperfused (eTICI 2c–3)")
DL = rd("fd_curve_delay.csv")
ax = fig.add_axes([0.43, 0.2, 0.22, 0.56]); axes(ax)
for wv, c, lab in [("NWU < 4%", LOW, "water < 4%"), ("NWU >= 4%", WAT, "water ≥ 4%")]:
    s = DL[DL.water == wv].sort_values("bin")
    ax.fill_between(s.bin, s.lo, s.hi, color=c, alpha=0.15, lw=0); ax.plot(s.bin, s.pct, color=c, lw=1.8)
    ax.plot(s.bin, s.pct, "o", ms=4.2, color=c, mec="white", mew=0.9, zorder=4)
    ax.text(s.bin.values[-1] + 0.12, s.pct.values[-1], lab, color=c, fontsize=6.8, fontweight="bold", va="center")
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["< 1.5", "1.5–2.5", "≥ 2.5"]); ax.set_xlim(-0.3, 2.9)
ax.set_xlabel("CT to reperfusion, h"); ax.set_ylabel("Penumbra that infarcted, %"); ax.set_ylim(0, None)

head(fig, 0.69, 0.975, "C", "Same time sensitivity", "Adjusted OR per hour of delay (n = 86)")
rows = [{"label": "Low-water penumbra", "est": 1.5367, "lo": 1.1710, "hi": 2.0165, "p": 0.0019, "color": LOW},     # G1
        {"label": "Water-laden penumbra", "est": 1.4428, "lo": 1.1713, "hi": 1.7773, "p": 0.0006},
        {"label": "Ratio (water × time), P = 0.42", "est": 0.9886, "lo": 0.9612, "hi": 1.0168, "p": 0.42}]
ax = fig.add_axes([0.83, 0.44, 0.08, 0.3]); forest(ax, rows, (0.85, 2.3), [1, 1.5, 2], "OR per hour", colx=1.08, pcol=None, fs=6.6)
fig.text(0.70, 0.22, "Penumbra lost per extra 30 min:\n1.9 mL per 100 mL (low water)\n2.3 mL per 100 mL (water-laden)",
         fontsize=6.6, color=INK2, va="top", linespacing=1.35)
save(fig, "Figure5_not_a_write_off")

# ================================================================== FIGURE 6: swelling and regional water
fig = plt.figure(figsize=(W, 6.3))
d = case(SWCASE); b = box(d); p = PTALL.loc[SWCASE]
head(fig, 0.012, 0.99, "A", "Focal swelling: CSF squeezed out on the stroke side", f"Illustrative case; median penumbral water {p.im2_nwu_pen_med:+.1f}%")
a1 = fig.add_axes([0.03, 0.6, 0.22, 0.235]); ct(a1, d, b, 0, 70)
aa, bb, cc, ee = b; csf = np.where(d["csf"], 1.0, np.nan)[aa:bb, cc:ee]
a1.imshow(csf, cmap=LinearSegmentedColormap.from_list("c", [CSFC, CSFC]), alpha=0.75, interpolation="nearest")
outline(a1, d["pen"], b, SWL, 0.9); a1.axvline(float(d["midx"]) - cc, color="white", lw=0.6, ls=(0, (3, 3)))
fig.patches.append(plt.Rectangle((0.03, 0.567), 0.012, 0.009, color=CSFC, transform=fig.transFigure)); fig.text(0.046, 0.571, "CSF (< 15 HU)", fontsize=6.4, color=INK2, va="center")
fig.lines.append(plt.Line2D([0.13, 0.145], [0.571, 0.571], color=SWL, lw=1.1, transform=fig.transFigure)); fig.text(0.149, 0.571, "penumbra", fontsize=6.4, color=INK2, va="center")
a2 = fig.add_axes([0.27, 0.6, 0.22, 0.235]); ct(a2, d, b, 0, 70)
im = a2.imshow(smooth_in(d["sw15"], d["pen"])[aa:bb, cc:ee], cmap=SWC, norm=TwoSlopeNorm(0, -20, 30), alpha=0.95, interpolation="bilinear")
outline(a2, d["final"], b, INFC, 1.1)
cbar(fig, im, [0.29, 0.575, 0.18, 0.009], "Swelling score (CSF %, mirror − own)", [-20, 0, 15, 30])
fig.text(0.14, 0.845, "NCCT, CSF highlighted", fontsize=6.7, color=INK2, ha="center"); fig.text(0.38, 0.845, "Swelling score; final infarct outlined", fontsize=6.7, color=INK2, ha="center")

head(fig, 0.53, 0.99, "B", "More swelling, more infarction, at any water level", "Observed % of penumbra that infarcted")
SW = rd("fd_curve_swelling.csv")
ax = fig.add_axes([0.6, 0.6, 0.34, 0.26]); axes(ax)
for wv, c, lab in [("NWU < 2%", LOW, "water < 2%"), ("NWU >= 2%", WAT, "water ≥ 2%")]:
    s = SW[SW.water == wv].sort_values("bin")
    ax.fill_between(s.bin, s.lo, s.hi, color=c, alpha=0.15, lw=0); ax.plot(s.bin, s.pct, color=c, lw=1.8)
    ax.plot(s.bin, s.pct, "o", ms=4.2, color=c, mec="white", mew=0.9, zorder=4)
    ax.text(s.bin.values[-1] + 0.12, s.pct.values[-1], lab, color=c, fontsize=6.8, fontweight="bold", va="center")
labs = SW[SW.water == "NWU < 2%"].sort_values("bin").label.str.replace("-", "−").str.replace(" to ", "–").str.replace("<=", "≤").values
ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, fontsize=6.4); ax.set_xlim(-0.3, len(labs) - 0.2)
ax.set_xlabel("Swelling score (less CSF than the mirror side →)"); ax.set_ylabel("Penumbra that infarcted, %"); ax.set_ylim(0, None)

head(fig, 0.012, 0.455, "C", "Swelling: OR per +10 points, with every robustness check", "Adjusted for water and all four perfusion maps; open = not significant")
rows = [{"label": "Primary (15 mm, CSF < 15 HU)", "est": 1.196, "lo": 1.104, "hi": 1.296, "p": 1.2e-5, "color": SWL},   # K_swelling ref
        {"label": "Window 10 mm", "est": 1.197, "lo": 1.122, "hi": 1.276, "p": 4.7e-8, "color": SWL},
        {"label": "Window 20 mm", "est": 1.212, "lo": 1.098, "hi": 1.338, "p": 0.00014, "color": SWL},
        {"label": "Good midline symmetry only", "est": 1.224, "lo": 1.119, "hi": 1.338, "p": 8.9e-6, "color": SWL},
        {"label": "Adjusted for atrophy asymmetry", "est": 1.195, "lo": 1.107, "hi": 1.289, "p": 4.3e-6, "color": SWL},
        {"label": "Swelling without hypodensity (NWU < 2%)", "est": 1.131, "lo": 1.021, "hi": 1.253, "p": 0.019, "color": SWL},
        {"label": "High blood volume (rCBV ≥ 1)", "est": 1.177, "lo": 1.074, "hi": 1.290, "p": 0.0005, "color": SWL},
        {"label": "Stricter CSF (< 10 HU)", "est": 1.350, "lo": 1.187, "hi": 1.534, "p": 4e-6, "color": SWL},           # L
        {"label": "Looser CSF (< 20 HU)", "est": 1.056, "lo": 0.991, "hi": 1.125, "p": 0.095},
        {"label": "Sulcal-only, cortical voxels", "est": 1.137, "lo": 0.975, "hi": 1.325, "p": 0.10}]
ax = fig.add_axes([0.3, 0.07, 0.17, 0.30]); forest(ax, rows, (0.93, 1.6), [1, 1.2, 1.4], "OR per +10 points", colx=1.07, pcol=1.62, fs=6.7)

head(fig, 0.71, 0.455, "D", "Regional water", "Same model, both terms; both P ≤ 0.001")
rows = [{"label": "Own spot (9 × 9)", "est": 1.0138, "lo": 1.0067, "hi": 1.0210, "p": 0.0001},         # H_voxel H3
        {"label": "10–20 mm around it", "est": 1.0946, "lo": 1.0401, "hi": 1.1521, "p": 0.0005}]
ax = fig.add_axes([0.8, 0.24, 0.07, 0.11]); forest(ax, rows, (0.98, 1.18), [1, 1.1], "OR per +2%", colx=1.1, pcol=None, fs=6.6)
fig.text(0.72, 0.13, "Water in the surrounding tissue predicts a spot's\nfate beyond its own water and all perfusion maps.",
         fontsize=6.4, color=INK3, va="top")
save(fig, "Figure6_swelling_and_regional_water")
print("done")
