"""Figure: two ISLES'24 patients with the actual imaging and the masks used for every volume in the tissue-fate analysis.
Row = patient; columns = NCCT, Tmax, relative CBF, admission masks (core / penumbra), follow-up DWI with final infarct,
tissue fate (penumbra saved vs lost)."""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *  # noqa

setup()
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(PROJ, "kaggle", "isles_v3", "cases")   # v3 masks
OUT = os.path.join(PROJ, "results", "deep_dive_v4")
d = pd.read_csv(os.path.join(PROJ, "local_only", "isles_v3_dataset.csv")).set_index("subject_id")

CASES = [("sub-stroke0091", "Complete\nreperfusion\n(TICI 3)"), ("sub-stroke0187", "Near-complete\nreperfusion\n(TICI 2c)")]
TMAX_CMAP = LinearSegmentedColormap.from_list("tmax", ["#0b1030", "#1f2b63", "#3c6bb0", "#7fc3c9", "#f3d27a", "#e8743b", "#a3201b"])
RCBF_CMAP = LinearSegmentedColormap.from_list("rcbf", ["#5a0d0a", "#b8443a", "#efab9f", "#f4f1ec", "#9ca6d4", "#34468f"])
CORE_C, PEN_C, SAVED_C, LOST_C, OUTSIDE_C = "#8c1f16", "#f0a35e", "#5b8fd1", "#d1574a", "#9b59b6"


def prep(a):
    return np.rot90(a)


def crop_box(brain, pad=12):
    ys, xs = np.where(brain)
    return slice(max(0, ys.min() - pad), ys.max() + pad), slice(max(0, xs.min() - pad), xs.max() + pad)


def overlay(ax, base, masks, alpha=0.75):
    ax.imshow(base, cmap="gray", vmin=0, vmax=80, interpolation="nearest")
    for m, col in masks:
        rgba = np.zeros(m.shape + (4,)); rgba[m] = list(plt.matplotlib.colors.to_rgba(col, alpha))
        ax.imshow(rgba, interpolation="nearest")


fig = plt.figure(figsize=(7.4, 4.35))
fig.text(0.02, 0.975, "ISLES'24: the imaging and masks behind each tissue measure", fontsize=10.2, fontweight="bold", color=INK, va="top")
fig.text(0.02, 0.928, "Similar core and penumbra on admission: after complete reperfusion the penumbra survives; after near-complete "
         "reperfusion part of it becomes infarct", fontsize=7.1, color=INK2, va="top")
COLS = ["Non-contrast CT", "Tmax (s)", "Relative CBF", "Admission masks", "Follow-up DWI (2–9 d)", "Tissue fate"]
W, H, X0, Y0 = 0.14, 0.275, 0.155, [0.545, 0.225]
for j, ttl in enumerate(COLS):
    fig.text(X0 + j * (W + 0.0) + W / 2, 0.84, ttl, ha="center", fontsize=7.2, color=INK, fontweight="medium")

for r, (sid, lab) in enumerate(CASES):
    z = np.load(os.path.join(SRC, f"{sid}_v3.npz"))
    k = 1  # central slice (max penumbra + final infarct area)
    g = {n: prep(z[n][:, :, k]) for n in ["ncct", "tmax", "rcbf", "dwi", "core", "pen", "final", "brain"]}
    br = g["brain"].astype(bool)
    sy, sx = crop_box(br | (g["ncct"] > 0))
    g = {n: v[sy, sx] for n, v in g.items()}; br = br[sy, sx]
    core, pen, fin = g["core"].astype(bool), g["pen"].astype(bool), g["final"].astype(bool)
    row = d.loc[sid]
    axs = [fig.add_axes([X0 + j * W, Y0[r], W - 0.004, H]) for j in range(6)]
    for a in axs:
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
    axs[0].imshow(g["ncct"], cmap="gray", vmin=0, vmax=80)
    t = np.ma.masked_where(~br, np.clip(g["tmax"], 0, 14))
    axs[1].imshow(g["ncct"], cmap="gray", vmin=0, vmax=80); im1 = axs[1].imshow(t, cmap=TMAX_CMAP, vmin=0, vmax=12, alpha=0.95)
    c_ = np.ma.masked_where(~br, np.clip(g["rcbf"], 0, 1.6))
    axs[2].imshow(g["ncct"], cmap="gray", vmin=0, vmax=80); im2 = axs[2].imshow(c_, cmap=RCBF_CMAP, vmin=0, vmax=1.5, alpha=0.95)
    overlay(axs[3], g["ncct"], [(pen, PEN_C), (core, CORE_C)])
    dv = g["dwi"]; lo_, hi_ = np.percentile(dv[dv > 0], [1, 99.5]) if (dv > 0).any() else (0, 1)
    axs[4].imshow(dv, cmap="gray", vmin=lo_, vmax=hi_)
    if fin.any():
        axs[4].contour(fin, levels=[0.5], colors=[LOST_C], linewidths=0.9)
    overlay(axs[5], g["ncct"], [(pen & ~fin, SAVED_C), (pen & fin, LOST_C), (core, CORE_C), (fin & ~pen & ~core, OUTSIDE_C)])
    fig.text(0.012, Y0[r] + H / 2 + 0.06, lab, fontsize=7.2, color=INDIGO_D if r == 0 else CORAL_D,
             fontweight="bold", va="center", linespacing=1.2)
    fig.text(0.012, Y0[r] + H / 2 - 0.06,
             f"NIHSS {int(row.nihss)}\ncore {row.core_ml:.0f} mL\npenumbra {row.pen_ml:.0f} mL\nfinal {row.final_cov_ml:.0f} mL\n"
             f"lost {row.pen_lost_cov_ml:.0f} mL\nmRS 90 d: {int(row.mrs90)}", fontsize=6.0, color=INK2, va="center", linespacing=1.25)
    if r == 1:
        for a, im, lbl in [(axs[1], im1, "s"), (axs[2], im2, "ratio")]:
            cax = fig.add_axes([a.get_position().x0 + 0.02, 0.165, W - 0.04, 0.011])
            cb = plt.colorbar(im, cax=cax, orientation="horizontal"); cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1)
            cb.set_label(("Tmax, s" if lbl == "s" else "rCBF (vs contralateral)"), fontsize=5.8, color=INK2, labelpad=1)

leg = [Patch(color=CORE_C, label="infarct core (rCBF < 0.30 within Tmax > 6 s)"), Patch(color=PEN_C, label="penumbra (Tmax > 6 s − core)"),
       Patch(color=SAVED_C, label="penumbra saved"), Patch(color=LOST_C, label="penumbra lost / final infarct"),
       Patch(color=OUTSIDE_C, label="infarct outside initial hypoperfusion")]
fig.legend(handles=leg, loc="lower left", bbox_to_anchor=(0.6, 0.045), ncol=1, frameon=False, fontsize=5.8, handlelength=1.1,
           columnspacing=0.8)
fig.text(0.02, 0.008, "ISLES'24 (open data; Riedel et al. 2024). All maps co-registered to NCCT space; one axial slice per patient (the slice "
         "with the most penumbra plus final infarct).\nMasks exclude CSF and the unaffected hemisphere; follow-up volumes are limited to "
         "MRI-covered slices.", fontsize=5.6, color=INK3, va="bottom", linespacing=1.3)
save(fig, os.path.join(OUT, "DeepDive5_isles_cases"))
print("saved")
