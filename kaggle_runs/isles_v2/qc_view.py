"""Local QC viewer for v2 smoke/full outputs: for each subject npz, a row per slice showing
NCCT + brain contour + CSF + midline | v1 masks | v2 masks | DWI + final infarct contour + v2 hypoperfusion contour."""
import sys, glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = sys.argv[1]; out = sys.argv[2]
files = sorted(glob.glob(os.path.join(src, "*_v2.npz")))
fig, axes = plt.subplots(len(files) * 3, 4, figsize=(12, 3.1 * len(files) * 3), facecolor="k")
row = 0
for f in files:
    z = np.load(f); sid = os.path.basename(f).replace("_v2.npz", "")
    for j in range(len(z["slices"])):
        R = lambda a: np.rot90(a[:, :, j])
        nc, dw = R(z["ncct"]), R(z["dwi"])
        ax = axes[row]
        for a in ax:
            a.axis("off")
        ax[0].imshow(nc, cmap="gray", vmin=0, vmax=80)
        ax[0].contour(R(z["brain"]), [0.5], colors="lime", linewidths=0.5)
        cs = np.ma.masked_where(~R(z["csf"]), R(z["csf"])); ax[0].imshow(cs, cmap="cool", alpha=0.6)
        mid = z["midx"][j]; ax[0].axvline(mid, color="yellow", lw=0.6)  # x becomes columns after rot90
        ax[0].set_title(f"{sid} sl {z['slices'][j]}  brain(green) CSF(magenta) midline", color="w", fontsize=7)
        for a, h, c, t in [(ax[1], R(z["v1_hyp"]), R(z["v1_core"]), "v1 hyp(orange) core(red)"),
                           (ax[2], R(z["hyp"]), R(z["core"]), "v2 hyp(orange) core(red)")]:
            a.imshow(nc, cmap="gray", vmin=0, vmax=80)
            a.imshow(np.ma.masked_where(~h, h), cmap="autumn_r", alpha=0.45)
            a.imshow(np.ma.masked_where(~c, c), cmap="Reds", vmin=0, vmax=1, alpha=0.9)
            a.set_title(t, color="w", fontsize=7)
        lo, hi = np.percentile(dw[dw > 0], [1, 99.5]) if (dw > 0).any() else (0, 1)
        ax[3].imshow(dw, cmap="gray", vmin=lo, vmax=hi)
        if R(z["final"]).any():
            ax[3].contour(R(z["final"]), [0.5], colors="red", linewidths=0.7)
        if R(z["hyp"]).any():
            ax[3].contour(R(z["hyp"]), [0.5], colors="orange", linewidths=0.5)
        ax[3].contour(R(z["brain"]), [0.5], colors="lime", linewidths=0.4)
        ax[3].set_title("DWI: final(red) v2 hyp(orange) NCCT brain(green)", color="w", fontsize=7)
        row += 1
plt.tight_layout(); plt.savefig(out, dpi=110, facecolor="k")
print("saved", out)
