"""Tier-1 figures v2, RENDER ONLY (no statistics). Image-rich, journal styling.
Inputs: isles24-fig-data (observed-rate curves), isles24-fig-cases2 (rule-chosen illustrative cases, 1-3 slices each),
isles24-fig-case (swelling case). Every estimate below is copied from results/*.csv (file and row named)."""
import glob, os, urllib.request, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, ListedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from scipy import ndimage as ndi
warnings.filterwarnings("ignore")
OUT = "/kaggle/working"
find = lambda pat: sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
rd = lambda f: pd.read_csv(find(f)[0])

# ------------------------------------------------------------------ type
FONT = None
for cand in ["Liberation Sans", "Arial", "Helvetica"]:
    try:
        fm.findfont(cand, fallback_to_default=False); FONT = cand; break
    except Exception:
        pass
if FONT is None:
    try:
        for f in ["SourceSans3-Regular.ttf", "SourceSans3-Semibold.ttf", "SourceSans3-Bold.ttf"]:
            p = f"/tmp/{f}"; urllib.request.urlretrieve(f"https://github.com/adobe-fonts/source-sans/raw/release/TTF/{f}", p); fm.fontManager.addfont(p)
        FONT = "Source Sans 3"
    except Exception:
        FONT = "DejaVu Sans"
print("font", FONT, flush=True)

# ------------------------------------------------------------------ palette (OKLab/CVD-checked: min pairwise dE >= 14.8 under protan/deutan/tritan)
NAVY, VERM, AMB, GREY, SKY = "#2F4B7C", "#D9412B", "#E8A33D", "#9AA0A8", "#56B4E9"
INK, INK2, INK3, HAIR, BAND = "#1A1A1A", "#4D4D4D", "#8C8C8C", "#D6D6D6", "#F4F5F7"
VERM_L, NAVY_L = "#F1A99C", "#9FB0CC"
CORE = "#3B1030"
NWUC = LinearSegmentedColormap.from_list("nwu", ["#16305a", "#3d6a9e", "#a9c4de", "#f5f5f2", "#f2b29d", "#d9412b", "#6e170c"])
SWC = LinearSegmentedColormap.from_list("sw", ["#16305a", "#7d9cc2", "#f5f5f2", "#f2cf8d", "#e8a33d", "#8a5207"])
TMAXC = LinearSegmentedColormap.from_list("tm", plt.cm.inferno(np.linspace(0.22, 0.97, 256)))
CBFC = LinearSegmentedColormap.from_list("cbf", plt.cm.viridis(np.linspace(0.0, 1.0, 256)))
MRS7 = ["#1d3f6e", "#3f6fa6", "#9db8d6", "#dcdcdc", "#f0b9a6", "#d9644a", "#8c1d12"]
W = 7.2   # 183 mm, double column
plt.rcParams.update({
    "font.family": FONT, "font.size": 6.6, "axes.linewidth": 0.5, "axes.edgecolor": INK,
    "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.pad": 1.8, "ytick.major.pad": 1.8,
    "axes.labelcolor": INK, "axes.labelsize": 6.6, "axes.labelpad": 2.5, "legend.fontsize": 6.0, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white", "lines.solid_capstyle": "round"})


def ax_style(ax, grid=False):
    ax.spines[["top", "right"]].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_position(("outward", 3))
    if grid:
        ax.grid(axis="y", color=HAIR, lw=0.4, zorder=0)
    ax.set_axisbelow(True)


def panel(fig, x, y, letter, title=None):
    fig.text(x, y, letter, fontsize=9.5, fontweight="bold", color=INK, va="top", ha="left")
    if title:
        fig.text(x + 0.022, y - 0.003, title, fontsize=7.0, fontweight="bold", color=INK, va="top")


def ptxt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}" if (p < 0.01 or 0.045 <= p < 0.055) else f"{p:.2f}"


def save(fig, name):
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{e}"), dpi=450 if e == "png" else None)
    plt.close(fig); print("saved", name, flush=True)


# ------------------------------------------------------------------ images
def case(sid):
    fs_ = find(f"case_{sid}.npz"); z = None
    for f_ in fs_[::-1]:                                     # prefer the multi-slice (cases2) file
        zz = np.load(f_)
        if "slices" in zz.files:
            z = zz; break
    z = z if z is not None else np.load(fs_[-1]); d = {k: z[k] for k in z.files}
    if d["ncct"].ndim == 2:                                   # v1 single-slice files
        for k in list(d):
            if isinstance(d[k], np.ndarray) and d[k].ndim == 2:
                d[k] = d[k][None]
        d["midx"] = np.atleast_1d(d["midx"])
    return d


def sl(d, s):
    return {k: (v[s] if isinstance(v, np.ndarray) and v.ndim == 3 else v) for k, v in d.items()}


def box(e, pad=5):
    ii, jj = np.where(e["brain"]); a, b, c, f = ii.min() - pad, ii.max() + pad, jj.min() - pad, jj.max() + pad
    h, w = b - a, f - c; s = max(h, w); a, c = a - (s - h) // 2, c - (s - w) // 2
    return a, a + s, c, c + s


def crop(v, b):
    a, b_, c, f = b; H, Wd = v.shape; out = np.full((b_ - a, f - c), np.nan, float)
    ia, ib, ja, jb = max(a, 0), min(b_, H), max(c, 0), min(f, Wd)
    out[ia - a:ib - a, ja - c:jb - c] = v[ia:ib, ja:jb]; return out


def under(ax, e, b, lo=0, hi=80):
    ax.imshow(crop(np.where(e["brain"], e["ncct"], -100), b), cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_facecolor("black")


def contour(ax, m, b, color, lw=0.7, ls="solid"):
    m = np.nan_to_num(crop(m.astype(float), b))
    if m.max() > 0.5:
        ax.contour(m, levels=[0.5], colors=[color], linewidths=lw, linestyles=ls)


def smooth_in(v, m, s=1.0):
    w = np.where(m & np.isfinite(v), v, 0.0); k = (m & np.isfinite(v)).astype(float)
    return np.where(m, ndi.gaussian_filter(w, s) / np.maximum(ndi.gaussian_filter(k, s), 1e-3), np.nan)


def overlay(ax, v, b, cmap, norm=None, vmin=None, vmax=None, alpha=0.95):
    return ax.imshow(crop(v, b), cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, alpha=alpha, interpolation="bilinear")


def show(ax, e, b, kind, pen_line=True):
    under(ax, e, b)
    if kind == "ct":
        return None
    if kind == "tmax":
        return overlay(ax, np.where(e["hyp"] | (e["tmax"] > 4) & e["brain"] & ~e["csf"], e["tmax"], np.nan), b, TMAXC, vmin=4, vmax=20, alpha=0.9)
    if kind == "rcbf":
        return overlay(ax, np.where(e["brain"] & ~e["csf"], np.clip(e["rcbf"], 0, 1.4), np.nan), b, CBFC, vmin=0, vmax=1.2, alpha=0.85)
    if kind == "masks":
        overlay(ax, np.where(e["pen"], 1.0, np.nan), b, ListedColormap([AMB]), vmin=0, vmax=1, alpha=0.7)
        overlay(ax, np.where(e["core"], 1.0, np.nan), b, ListedColormap([CORE]), vmin=0, vmax=1, alpha=0.85)
        contour(ax, e["pen"], b, "white", 0.4); return None
    if kind == "nwu":
        im = overlay(ax, smooth_in(e["nwu"], e["pen"]), b, NWUC, norm=TwoSlopeNorm(0, -8, 12))
        if pen_line:
            contour(ax, e["pen"], b, "white", 0.35)
        return im
    if kind == "dwi":
        x = crop(e["dwi"], b); pos = x[np.isfinite(x) & (x > 0)]; lo, hi = np.percentile(pos, [1, 99.6]) if pos.size else (0, 1)
        ax.imshow(x, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear"); contour(ax, e["final"], b, VERM, 0.9); return None
    if kind == "fate":
        overlay(ax, np.where(e["pen"] & ~e["final"], 1.0, np.nan), b, ListedColormap([SKY]), vmin=0, vmax=1, alpha=0.72)
        overlay(ax, np.where(e["pen"] & e["final"], 1.0, np.nan), b, ListedColormap([VERM]), vmin=0, vmax=1, alpha=0.9)
        overlay(ax, np.where(e["core"], 1.0, np.nan), b, ListedColormap([CORE]), vmin=0, vmax=1, alpha=0.8); return None
    if kind == "sw":
        im = overlay(ax, smooth_in(e["sw15"], e["pen"]), b, SWC, norm=TwoSlopeNorm(0, -20, 30)); contour(ax, e["final"], b, VERM, 0.8); return im


def scalebar(ax, e, b, mm=20, color="white"):
    px = mm / float(e["zooms"][0]); s = b[1] - b[0]
    ax.plot([s * 0.07, s * 0.07 + px], [s * 0.93, s * 0.93], color=color, lw=1.2, solid_capstyle="butt")
    ax.text(s * 0.07 + px / 2, s * 0.895, f"{mm} mm", color=color, fontsize=5.2, ha="center", va="bottom")


def tag(ax, text, color="white", loc="tl", fs=5.6, bold=False):
    x, ha = (0.04, "left") if loc[1] == "l" else (0.96, "right"); y, va = (0.96, "top") if loc[0] == "t" else (0.04, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, color=color, fontsize=fs, ha=ha, va=va, fontweight="bold" if bold else None,
            path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])


def cbar(fig, im, rect, label, ticks=None):
    cax = fig.add_axes(rect); cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks)
    cb.outline.set_linewidth(0.3); cb.ax.tick_params(labelsize=5.5, length=1.5, pad=1, width=0.4); cb.set_label(label, fontsize=5.8, labelpad=1.5)


def chip_legend(fig, x, y, items, dx=0.105, fs=5.9):
    for i, (c, t) in enumerate(items):
        fig.patches.append(Rectangle((x + i * dx, y - 0.004), 0.012, 0.009, color=c, transform=fig.transFigure, ec="none"))
        fig.text(x + i * dx + 0.016, y, t, fontsize=fs, color=INK2, va="center")


FATE_ITEMS = [(SKY, "penumbra saved"), (VERM, "penumbra infarcted"), (CORE, "ischaemic core")]


# ------------------------------------------------------------------ forest (journal style: zebra rows, square markers)
def forest(ax, rows, lim, ticks, xlabel, colx=1.05, fs=6.2, log=True, zebra=True, ci_col=True, pcol=None, sq=True, zx0=-1.0, zx1=None, ref=1):
    n = len(rows); tr = ax.get_yaxis_transform(); k = 0
    zx1 = zx1 if zx1 is not None else (pcol or colx) + 0.3
    for i, r in enumerate(rows):
        y = n - 1 - i
        if r.get("est") is None:
            ax.text(-0.02, y - 0.08, r["label"].upper(), transform=tr, ha="right", va="center", fontsize=fs - 0.9, color=INK3, fontweight="bold")
            k = 0; continue
        if zebra and k % 2 == 0:
            ax.add_patch(Rectangle((zx0, y - 0.5), zx1 - zx0, 1, transform=tr, color=BAND, zorder=0, clip_on=False, lw=0))
        k += 1
        sig = r.get("p", 0) < 0.05; c = r.get("color", VERM) if sig else GREY
        ax.plot([r["lo"], r["hi"]], [y, y], color=c, lw=1.0, zorder=3, solid_capstyle="butt")
        ax.plot(r["est"], y, "s" if sq else "o", ms=r.get("ms", 4.0), mfc=c if sig else "white", mec=c, mew=1.0, zorder=4)
        ax.text(-0.02, y, r["label"], transform=tr, ha="right", va="center", fontsize=fs, color=INK if sig else INK2)
        if ci_col:
            d = r.get("d", 2)
            ax.text(colx, y, f"{r['est']:.{d}f} ({r['lo']:.{d}f}–{r['hi']:.{d}f})", transform=tr, ha="left", va="center", fontsize=fs - 0.2, color=INK if sig else INK2)
        if pcol:
            ax.text(pcol, y, ptxt(r["p"]), transform=tr, ha="left", va="center", fontsize=fs - 0.2, color=INK if sig else INK2)
    if ci_col:
        ax.text(colx, n - 0.35, "OR (95% CI)", transform=tr, ha="left", va="bottom", fontsize=fs - 0.4, color=INK3, fontweight="bold")
    if pcol:
        ax.text(pcol, n - 0.35, "P", transform=tr, ha="left", va="bottom", fontsize=fs - 0.4, color=INK3, fontweight="bold")
    ax.set_ylim(-0.6, n - 0.35); ax.set_yticks([])
    if log:
        ax.set_xscale("log"); ax.minorticks_off()
    ax.set_xlim(*lim); ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
    if ref is not None:
        ax.axvline(ref, color=INK, lw=0.5, zorder=1)
    ax.set_xlabel(xlabel)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_position(("outward", 2)); ax.tick_params(axis="y", length=0)


def band_curve(ax, x, s, c, lab, dx=0.12, ms=3.6, lw=1.4, alpha=0.13):
    ax.fill_between(x, s.lo, s.hi, color=c, alpha=alpha, lw=0, zorder=1)
    ax.plot(x, s.lo, color=c, lw=0.35, alpha=0.6); ax.plot(x, s.hi, color=c, lw=0.35, alpha=0.6)
    ax.plot(x, s.pct, color=c, lw=lw, zorder=3); ax.plot(x, s.pct, "o", ms=ms, color=c, mec="white", mew=0.7, zorder=4)
    ax.text(x[-1] + dx, s.pct.values[-1], lab, color=c, fontsize=6.2, fontweight="bold", va="center")


CS = rd("fd2_cases.csv"); ROLE = lambda r: list(CS[CS.role == r].subject_id)
PTS = rd("fd_patients.csv").set_index("subject_id")


def info(sid):
    r = CS[CS.subject_id == sid]
    if len(r):
        return r.iloc[0]
    p = PTS.loc[sid]; return pd.Series({"im2_nwu_pen_med": p.im2_nwu_pen_med, "pen_cov_ml": p.pen_cov_ml, "lost": p.pen_lost_cov_ml / p.pen_cov_ml,
                                        "mrs90": p.mrs90, "tici": p.tici, "onset_to_imaging_min": p.onset_to_imaging_min, "share": np.nan})


def stat_block(fig, xt, ytop, items, dx=0.078, dy=0.05):
    """2-column key/value block: small grey key over a bold value."""
    for j, (kk, vv) in enumerate(items):
        x, y = xt + (j % 2) * dx, ytop - (j // 2) * dy
        fig.text(x, y, kk, fontsize=5.6, color=INK3, va="top")
        fig.text(x, y - 0.017, vv, fontsize=7.0, color=INK, fontweight="bold", va="top")


def mrs_badge(fig, x, y, m, w=0.088, h=0.03):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.006", fc=MRS7[m], ec="none", transform=fig.transFigure))
    fig.text(x + w / 2, y + h / 2, f"mRS {m} at 3 months", fontsize=5.9, color="white" if m in (0, 1, 5, 6) else INK, ha="center", va="center", fontweight="bold")


def grid_tiles(fig, x0, y0, tw, th, gap, n):
    return [fig.add_axes([x0 + i * (tw + gap), y0, tw, th]) for i in range(n)]


# ================================================================== FIGURE 1
fig = plt.figure(figsize=(W, 6.2)); H = 6.2
sid = ROLE("fig1")[0]; d = case(sid); e = sl(d, 0); b = box(e); I = info(sid)
panel(fig, 0.01, 0.985, "a", "Multimodal admission imaging, follow-up MRI and voxel-wise tissue fate (one patient, eTICI 3)")
kinds = [("ct", "Admission NCCT"), ("tmax", "CTP Tmax"), ("rcbf", "CTP relative CBF"), ("masks", "Core and penumbra"), ("nwu", "Net water uptake"),
         ("dwi", "Follow-up DWI"), ("fate", "Penumbral fate")]
tw = 0.136; gap = 0.004; th = tw * W / H; y0 = 0.955 - 0.03 - th
axs = grid_tiles(fig, 0.012, y0, tw, th, gap, 7); ims = {}
for ax, (k, t) in zip(axs, kinds):
    ims[k] = show(ax, e, b, k); fig.text(ax.get_position().x0 + tw / 2, y0 + th + 0.008, t, ha="center", fontsize=6.2, color=INK)
scalebar(axs[0], e, b)
cbar(fig, ims["tmax"], [axs[1].get_position().x0 + 0.015, y0 - 0.03, tw - 0.03, 0.007], "Tmax (s)", [4, 10, 20])
cbar(fig, ims["rcbf"], [axs[2].get_position().x0 + 0.015, y0 - 0.03, tw - 0.03, 0.007], "rCBF", [0, 0.3, 0.6, 1.2])
cbar(fig, ims["nwu"], [axs[4].get_position().x0 + 0.015, y0 - 0.03, tw - 0.03, 0.007], "NWU (%)", [-8, 0, 6, 12])
chip_legend(fig, axs[3].get_position().x0 + 0.005, y0 - 0.022, [(AMB, "penumbra")], fs=5.6); chip_legend(fig, axs[3].get_position().x0 + 0.005, y0 - 0.042, [(CORE, "core (rCBF < 30%)")], fs=5.6)
fig.lines.append(plt.Line2D([axs[5].get_position().x0 + 0.01, axs[5].get_position().x0 + 0.03], [y0 - 0.022] * 2, color=VERM, lw=1.0, transform=fig.transFigure))
fig.text(axs[5].get_position().x0 + 0.034, y0 - 0.022, "final infarct", fontsize=5.6, color=INK2, va="center")
for i, (c, t) in enumerate(FATE_ITEMS):
    fig.patches.append(Rectangle((axs[6].get_position().x0 + 0.008, y0 - 0.026 - i * 0.017), 0.01, 0.008, color=c, transform=fig.transFigure))
    fig.text(axs[6].get_position().x0 + 0.022, y0 - 0.022 - i * 0.017, t, fontsize=5.6, color=INK2, va="center")

# b: how NWU is measured (zoom with mirrored 9x9 patches)
panel(fig, 0.01, 0.6, "b", "Measuring water: each voxel against its mirror")
ok = e["pen"] & np.isfinite(e["nwu"]); sm = smooth_in(e["nwu"], e["pen"], 2.0); sm[~ok] = -99
iy, ix = np.unravel_index(np.nanargmax(sm), sm.shape); mx = int(round(2 * float(e["midx"][0]) - ix))
zb = (iy - 34, iy + 34, min(ix, mx) - 18, max(ix, mx) + 18); zw = zb[3] - zb[2]; zh = zb[1] - zb[0]
axz = fig.add_axes([0.03, 0.27, 0.34, 0.34 * zh / zw * W / H]); under(axz, e, zb, 0, 70)
for (cx, c, t) in [(ix, VERM, "ischaemic side"), (mx, NAVY, "mirror")]:
    axz.add_patch(Rectangle((cx - zb[2] - 4.5, iy - zb[0] - 4.5), 9, 9, fill=False, ec=c, lw=1.3))
    hu = np.nanmean(np.where(e["brain"] & ~e["csf"], e["ncct"], np.nan)[iy - 4:iy + 5, cx - 4:cx + 5])
    axz.text(cx - zb[2], iy - zb[0] - 7, f"{t}\n{hu:.1f} HU", color="white", fontsize=5.8, ha="center", va="bottom", path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])
    if c == VERM:
        hu_i = hu
    else:
        hu_m = hu
axz.axvline(float(e["midx"][0]) - zb[2], color="white", lw=0.6, ls=(0, (3, 2)))
tag(axz, "midline", loc="bl", fs=5.4)
fig.text(0.03, 0.245, f"NWU = 1 − HU(ischaemic) / HU(mirror) = 1 − {hu_i:.1f} / {hu_m:.1f} = {100 * (1 - hu_i / hu_m):.1f}%", fontsize=6.4, color=INK)
fig.text(0.03, 0.222, "Tissue mean over 9 × 9 voxels (15–60 HU, CSF excluded), mirrored across the fitted midline.", fontsize=5.9, color=INK3)

# c: fate across slices
panel(fig, 0.41, 0.6, "c", "Penumbral fate across slices")
ns = d["ncct"].shape[0]; order = sorted(range(ns), key=lambda j: int(d["slices"][j]) if "slices" in d else j)
tw2 = 0.19; th2 = tw2 * W / H
for i, j in enumerate(order[:3]):
    ej = sl(d, j); ax = fig.add_axes([0.41 + i * (tw2 + 0.004), 0.27, tw2, th2]); show(ax, ej, box(ej), "fate")
    tag(ax, f"slice {int(d['slices'][j]) if 'slices' in d else j}", fs=5.4)
chip_legend(fig, 0.41, 0.245, FATE_ITEMS, dx=0.11)

# d: cohort
panel(fig, 0.01, 0.17, "d", "Cohort")
stats = [("149", "patients, 2 centres\n(Munich 100, Zurich 49)"), ("143", "with penumbra and\nwater measured"), ("32.3 M", "penumbral voxels\nanalysed"),
         ("124", "with 3-month mRS"), ("97", "with eTICI 2c–3")]
for i, (n_, t) in enumerate(stats):
    x = 0.035 + i * 0.193
    fig.text(x, 0.12, n_, fontsize=12, fontweight="bold", color=[INK, INK, VERM, NAVY, NAVY][i], va="center")
    fig.text(x, 0.065, t, fontsize=5.9, color=INK2, va="center", linespacing=1.25)
    if i:
        fig.lines.append(plt.Line2D([x - 0.012, x - 0.012], [0.04, 0.14], color=HAIR, lw=0.5, transform=fig.transFigure))
save(fig, "Figure1_imaging_pipeline")

# ================================================================== FIGURE 2
fig = plt.figure(figsize=(W, 7.4)); H = 7.4
panel(fig, 0.01, 0.988, "a", "Where the penumbra holds water, it infarcts: water map with the final infarct outlined (illustrative)")
tw = 0.15; gap = 0.006; th = tw * W / H
yA, yB = 0.955 - th - 0.015, 0.955 - 2 * th - 0.025
for r_, (s_, c_) in enumerate([("sub-stroke0078", VERM), ("sub-stroke0027", VERM)]):
    dd = case(s_); I = info(s_); y_ = [yA, yB][r_]; ns = dd["ncct"].shape[0]
    order = sorted(range(ns), key=lambda j: int(dd["slices"][j])) if "slices" in dd else [0]
    j0 = 0; jj = [j for j in order if j != 0][:1]
    for k_, (j, kind) in enumerate([(j0, "nwu"), (jj[0] if jj else j0, "nwu"), (j0, "fate")]):
        e = sl(dd, j); b = box(e); ax = fig.add_axes([0.2 + k_ * (tw + gap), y_, tw, th]); im = show(ax, e, b, kind)
        if kind == "nwu":
            contour(ax, e["final"], b, "#111111", 1.6); contour(ax, e["final"], b, "#7CFC00" if False else "white", 0.7)
        tag(ax, ["water · slice A", "water · slice B", "fate · slice A"][k_], fs=5.4)
    t1 = "eTICI 3" if str(I.tici) == "3" else f"eTICI {I.tici}"
    fig.text(0.03, y_ + th - 0.005, f"Patient {r_ + 1}", fontsize=6.8, fontweight="bold", color=INK, va="top")
    for q, (kk, vv) in enumerate([("reperfusion", t1), ("median water", f"{I.im2_nwu_pen_med:+.1f}%"), ("penumbra", f"{I.pen_cov_ml:.0f} mL"), ("infarcted", f"{100 * I.lost:.0f}%")]):
        fig.text(0.03, y_ + th - 0.035 - q * 0.027, kk, fontsize=5.7, color=INK3, va="top")
        fig.text(0.03, y_ + th - 0.048 - q * 0.027, vv, fontsize=6.5, color=INK, fontweight="bold", va="top")
cbar(fig, im, [0.2 + 0.01, yB - 0.028, tw - 0.02, 0.006], "NWU (%)", [-8, 0, 6, 12])
fig.lines.append(plt.Line2D([0.2 + tw + gap + 0.01, 0.2 + tw + gap + 0.03], [yB - 0.02] * 2, color="white", lw=0.7, transform=fig.transFigure,
                            path_effects=[pe.withStroke(linewidth=1.8, foreground="#111111")]))
fig.text(0.2 + tw + gap + 0.034, yB - 0.02, "final infarct (follow-up DWI)", fontsize=5.6, color=INK2, va="center")
chip_legend(fig, 0.2 + 2 * (tw + gap) + 0.005, yB - 0.02, FATE_ITEMS[:2], dx=0.085, fs=5.4)
# right column: what the maps mean
fig.text(0.7, yA + th - 0.005, "Reading the maps", fontsize=6.6, fontweight="bold", color=INK, va="top")
fig.text(0.7, yA + th - 0.03, "Red = tissue that has taken up water on the\nadmission CT (NWU > 0); blue = no water\nexcess. Outlined = tissue infarcted on the\nfollow-up MRI. In both patients the infarct\nfalls on the water-laden parts of the penumbra,\nwhile low-water penumbra next to it survives.",
         fontsize=5.9, color=INK2, va="top", linespacing=1.35)
C1 = rd("fd_curve_nwu_tmax.csv"); WP = rd("fd_within_patient.csv")
yb = 0.33
panel(fig, 0.01, yB - 0.06, "b", "Infarction rises with water at the same perfusion")
ax = fig.add_axes([0.075, yb, 0.36, yB - 0.12 - yb]); ax_style(ax, grid=True)
for st, c, lab in [("Tmax 6-10 s", VERM_L, "Tmax 6–10 s"), ("Tmax >= 10 s", VERM, "Tmax ≥ 10 s")]:
    s = C1[C1.stratum == st].sort_values("bin"); band_curve(ax, s.bin.values, s, c, lab)
labs = ["<−2", "−2–0", "0–2", "2–4", "4–6", "6–8", "≥8"]
ax.set_xticks(range(7)); ax.set_xticklabels(labs); ax.set_xlim(-0.3, 7.6); ax.set_ylim(0, 28)
ax.set_xlabel("Voxel net water uptake (%)"); ax.set_ylabel("Penumbra infarcted (%)")
panel(fig, 0.5, yB - 0.06, "c", "Within each patient's own penumbra")
ax = fig.add_axes([0.565, yb, 0.4, yB - 0.12 - yb]); ax_style(ax, grid=True)
cq = [NAVY, "#6f86ad", GREY, "#e88b78", VERM]
ax.plot(WP.quintile, WP.pct, color=INK3, lw=0.8, zorder=2)
for i, r in WP.iterrows():
    ax.plot([r.quintile] * 2, [r.lo, r.hi], color=cq[i], lw=1.4, zorder=3, solid_capstyle="butt")
    ax.plot(r.quintile, r.pct, "o", ms=6.5, color=cq[i], mec="white", mew=0.8, zorder=4)
    ax.text(r.quintile + 0.13, r.pct, f"{r.pct:.1f}", fontsize=6.0, va="center", color=INK2)
ax.set_xticks(WP.quintile); ax.set_xticklabels(["Q1\nlowest", "Q2", "Q3", "Q4", "Q5\nhighest"]); ax.set_xlim(0.6, 5.6); ax.set_ylim(0, 24)
ax.set_xlabel("Water quintile inside the patient's penumbra"); ax.set_ylabel("Penumbra infarcted (%)")
rr = WP.pct.iloc[-1] / WP.pct.iloc[0]
ax.annotate("", xy=(5, 21.3), xytext=(1, 21.3), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6))
ax.text(3, 21.8, f"×{rr:.1f}  (n = {int(WP.n_pat.iloc[0])} patients)", ha="center", va="bottom", fontsize=6.2, color=INK, fontweight="bold")

panel(fig, 0.01, 0.275, "d", "Odds of penumbral infarction per +2% water")
rows = [{"label": "Adjustment"},
        {"label": "Tmax and rCBF (primary)", "est": 1.0844, "lo": 1.0534, "hi": 1.1164, "p": 4.5e-8},             # paper2_imaging_all.csv I2 PRIMARY
        {"label": "Within the same patient", "est": 1.0572, "lo": 1.0288, "hi": 1.0864, "p": 6.3e-5},             # I2 within-patient
        {"label": "All four perfusion maps, depth, distance to core", "est": 1.0223, "lo": 1.0120, "hi": 1.0328, "p": 2.2e-5},  # K1a
        {"label": "Setting"},
        {"label": "Moderate hypoperfusion (Tmax 6–10 s)", "est": 1.0769, "lo": 1.0375, "hi": 1.1178, "p": 9.8e-5},   # E2
        {"label": "Severe hypoperfusion (Tmax ≥ 10 s)", "est": 1.0946, "lo": 1.0665, "hi": 1.1235, "p": 1e-11},
        {"label": "Wake-up stroke", "est": 1.0897, "lo": 1.0274, "hi": 1.1557, "p": 0.0042},                       # E3
        {"label": "Water definition"},
        {"label": "Without voxels next to CSF", "est": 1.0965, "lo": 1.0611, "hi": 1.1330, "p": 3.7e-8},            # R
        {"label": "5 × 5 window", "est": 1.0686, "lo": 1.0429, "hi": 1.0949, "p": 9.2e-8},
        {"label": "15 × 15 window", "est": 1.1069, "lo": 1.0684, "hi": 1.1469, "p": 1.9e-8},
        {"label": "Depth-matched reference (no mirror)", "est": 1.0428, "lo": 1.0053, "hi": 1.0817, "p": 0.025}]
ax = fig.add_axes([0.36, 0.035, 0.3, 0.215]); forest(ax, rows, (0.98, 1.17), [1, 1.05, 1.1, 1.15], "Odds ratio per +2% NWU", colx=1.04, pcol=1.5, fs=6.0)
save(fig, "Figure2_water_marks_dying_penumbra")

# ================================================================== FIGURE 3
fig = plt.figure(figsize=(W, 6.4)); H = 6.4
panel(fig, 0.01, 0.985, "a", "Two reperfused patients: water-laden share, tissue fate and 3-month outcome")
tw = 0.15; th = tw * W / H; yA = 0.955 - th - 0.012
for k, (role, x0, c) in enumerate([("fig3_low", 0.03, NAVY), ("fig3_high", 0.52, VERM)]):
    s = ROLE(role)[0]; dd = case(s); e = sl(dd, 0); b = box(e); I = info(s)
    a1 = fig.add_axes([x0, yA, tw, th]); im = show(a1, e, b, "nwu"); a2 = fig.add_axes([x0 + tw + 0.005, yA, tw, th]); show(a2, e, b, "fate")
    tag(a1, "water", fs=5.6); tag(a2, "fate", fs=5.6)
    xt = x0 + 2 * tw + 0.018; m = int(I.mrs90)
    fig.text(xt, yA + th - 0.005, "Low water-laden share" if k == 0 else "High water-laden share", fontsize=6.6, fontweight="bold", color=c, va="top")
    for j, (kk, vv) in enumerate([("water-laden share", f"{100 * I.share:.0f}%"), ("median water", f"{I.im2_nwu_pen_med:+.1f}%"),
                                  ("penumbra", f"{I.pen_cov_ml:.0f} mL"), ("infarcted", f"{100 * I.lost:.0f}%")]):
        fig.text(xt, yA + th - 0.04 - j * 0.03, kk, fontsize=5.7, color=INK3, va="top")
        fig.text(xt, yA + th - 0.054 - j * 0.03, vv, fontsize=6.6, color=INK, fontweight="bold", va="top")
    fig.patches.append(FancyBboxPatch((xt, yA + 0.003), 0.085, 0.032, boxstyle="round,pad=0,rounding_size=0.006", fc=MRS7[m], ec="none", transform=fig.transFigure))
    fig.text(xt + 0.0425, yA + 0.019, f"mRS {m} at 3 months", fontsize=6.0, color="white" if m in (0, 1, 5, 6) else INK, ha="center", va="center", fontweight="bold")
chip_legend(fig, 0.03, yA - 0.018, FATE_ITEMS, dx=0.12)

panel(fig, 0.01, yA - 0.05, "b", "3-month mRS by tertile of water-laden penumbra (eTICI 2c–3, n = 86)")
T = [("Low", "18–38%", 29, [41.38, 20.69, 6.90, 10.34, 10.34, 3.45, 6.90]), ("Middle", "39–49%", 28, [14.29, 28.57, 7.14, 14.29, 21.43, 3.57, 10.71]),
     ("High", "50–73%", 29, [0.0, 27.59, 17.24, 10.34, 13.79, 3.45, 27.59])]        # paper2_figure_data/fig1C_mrs_by_tertile.csv
ax = fig.add_axes([0.16, yA - 0.29, 0.8, 0.19]); cum = []
for i, (lab, rng, n_, m) in enumerate(T):
    y = 2 - i; left = 0; cc = [0]
    for kk, w in enumerate(m):
        ax.barh(y, w, left=left, height=0.5, color=MRS7[kk], edgecolor="white", lw=0.6)
        if w >= 6:
            ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=5.9, color="white" if kk in (0, 1, 5, 6) else INK)
        left += w; cc.append(left)
    cum.append((y, cc))
    ax.text(-1.2, y + 0.07, f"{lab} water", ha="right", va="center", fontsize=6.4, fontweight="bold", color=[NAVY, INK2, VERM][i])
    ax.text(-1.2, y - 0.17, f"{rng} · n = {n_}", ha="right", va="center", fontsize=5.6, color=INK3)
for (y0_, c0), (y1_, c1) in zip(cum[:-1], cum[1:]):
    for kk in range(1, 7):
        ax.plot([c0[kk], c1[kk]], [y0_ - 0.25, y1_ + 0.25], color=INK3, lw=0.35, zorder=0)
for kk in range(7):
    ax.add_patch(Rectangle((kk * 100 / 7 + 0.8, 2.47), 100 / 7 - 1.6, 0.09, color=MRS7[kk], clip_on=False))
    ax.text((kk + 0.5) * 100 / 7, 2.66, str(kk), ha="center", va="center", fontsize=6.0, color=INK)
ax.text(-1.2, 2.66, "mRS", ha="right", va="center", fontsize=6.0, color=INK, fontweight="bold")
ax.set_xlim(0, 100); ax.set_ylim(-0.4, 2.75); ax.set_yticks([]); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Patients (%)")
for s_ in ("top", "right", "left"):
    ax.spines[s_].set_visible(False)

panel(fig, 0.01, 0.3, "c", "Water and a worse 3-month mRS")
rows = [{"label": "Per +2% water (+ core, penumbra)", "est": 1.3285, "lo": 1.0823, "hi": 1.6307, "p": 0.0066},       # I2-rob
        {"label": "Per +2% water, eTICI 2c–3", "est": 1.6562, "lo": 1.3019, "hi": 2.1068, "p": 4.0e-5},
        {"label": "Water ≥ 4% vs < 4%", "est": 2.2458, "lo": 1.0369, "hi": 4.8640, "p": 0.040},
        {"label": "Per +10% water-laden share, eTICI 2c–3", "est": 2.3738, "lo": 1.5583, "hi": 3.6161, "p": 5.7e-5}]   # N1
ax = fig.add_axes([0.25, 0.07, 0.12, 0.17]); forest(ax, rows, (0.8, 5.5), [1, 2, 4], "Common OR (ordinal mRS)", colx=1.06, pcol=1.85, fs=6.0)

panel(fig, 0.6, 0.3, "d", "About 40% runs through tissue that dies")
ax = fig.add_axes([0.6, 0.03, 0.39, 0.24]); ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.set_axis_off()
nodes = {"w": (14, 22, "Water-laden\npenumbra", VERM), "i": (50, 50, "Penumbral\ninfarction", AMB), "m": (86, 22, "3-month\nmRS", NAVY)}
for k_, (x, y, t, c) in nodes.items():
    ax.add_patch(FancyBboxPatch((x - 12, y - 7.5), 24, 15, boxstyle="round,pad=0,rounding_size=2.2", fc="white", ec=HAIR, lw=0.6))
    ax.add_patch(Rectangle((x - 12, y - 7.5), 1.6, 15, color=c, lw=0))
    ax.text(x + 0.8, y, t, ha="center", va="center", fontsize=6.3, fontweight="bold", color=INK, linespacing=1.1)
ax.add_patch(FancyArrowPatch((22, 30), (40, 44), arrowstyle="-|>", mutation_scale=8, color=INK, lw=0.8))
ax.add_patch(FancyArrowPatch((60, 44), (78, 30), arrowstyle="-|>", mutation_scale=8, color=INK, lw=0.8))
ax.add_patch(FancyArrowPatch((26.5, 22), (73.5, 22), arrowstyle="-|>", mutation_scale=8, color=GREY, lw=0.8, ls=(0, (3, 2))))
ax.text(50, 24.5, "direct  OR 1.31 (0.89–2.15)", ha="center", fontsize=5.7, color=INK3)
ax.text(50, 9, "total  OR 1.55 (1.05–2.64) per +10% share", ha="center", fontsize=5.8, color=INK2)
ax.text(50, 1.5, "39% mediated (95% CI 10% to >100%), P = 0.002", ha="center", fontsize=6.4, fontweight="bold", color=INK)  # H5
save(fig, "Figure3_water_and_disability")

# ================================================================== FIGURE 4
fig = plt.figure(figsize=(W, 5.6)); H = 5.6
panel(fig, 0.01, 0.985, "a", "Same clock, different tissue: two patients imaged 1–3 h after onset")
tw = 0.15; th = tw * W / H; yA = 0.955 - th - 0.015
for k, (role, x0, c) in enumerate([("fig4_low", 0.03, NAVY), ("fig4_high", 0.52, VERM)]):
    s = ROLE(role)[0]; dd = case(s); e = sl(dd, 0); b = box(e); I = info(s)
    a0 = fig.add_axes([x0, yA, tw, th]); show(a0, e, b, "nwu"); a1 = fig.add_axes([x0 + tw + 0.005, yA, tw, th]); show(a1, e, b, "fate")
    tag(a0, f"{I.onset_to_imaging_min / 60:.1f} h from onset", fs=5.8, bold=True); tag(a0, f"water {I.im2_nwu_pen_med:+.1f}%", loc="bl", fs=5.8, bold=True)
    tag(a1, f"{100 * I.lost:.0f}% infarcted", loc="bl", fs=5.8, bold=True)
    fig.text(x0 + 2 * tw + 0.015, yA + th - 0.005, ["Low water", "High water"][k], fontsize=6.8, fontweight="bold", color=c, va="top", rotation=0)
chip_legend(fig, 0.03, yA - 0.02, FATE_ITEMS, dx=0.12)

panel(fig, 0.01, yA - 0.06, "b", "Information added (LR χ², n = 67)")
ax = fig.add_axes([0.1, 0.1, 0.24, yA - 0.17]); ax_style(ax)
for i, (lab, w_, t_) in enumerate([("Penumbral\ninfarction", 25.76, 2.97), ("3-month\nmRS", 14.17, 1.87)]):   # F4
    y = 1 - i
    for yy, v, c, nm in [(y + 0.16, w_, VERM, "water"), (y - 0.16, t_, GREY, "time")]:
        ax.plot([0, v], [yy, yy], color=c, lw=1.6, solid_capstyle="butt"); ax.plot(v, yy, "o", ms=5, color=c, mec="white", mew=0.6)
        ax.text(v + 0.9, yy, f"{nm} {v:.1f}", va="center", fontsize=6.0, color=c if c == VERM else INK2, fontweight="bold" if c == VERM else None)
ax.axvline(3.84, color=INK3, lw=0.5, ls=(0, (2, 2))); ax.text(4.3, 1.52, "P = 0.05", fontsize=5.4, color=INK3)
ax.set_yticks([1, 0]); ax.set_yticklabels(["Penumbral\ninfarction", "3-month\nmRS"]); ax.set_xlim(0, 33); ax.set_ylim(-0.5, 1.6); ax.set_xlabel("LR χ² (1 df)")
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)

panel(fig, 0.4, yA - 0.06, "c", "Mutually adjusted (OR per SD)")
rows = [{"label": "Penumbral infarction"},
        {"label": "Water", "est": 3.013, "lo": 1.907, "hi": 4.760, "p": 2.3e-6},
        {"label": "Time since onset", "est": 1.293, "lo": 1.029, "hi": 1.625, "p": 0.027, "color": INK2},
        {"label": "3-month mRS"},
        {"label": "Water", "est": 3.074, "lo": 1.644, "hi": 5.750, "p": 0.00044},
        {"label": "Time since onset", "est": 1.268, "lo": 0.817, "hi": 1.970, "p": 0.29}]
ax = fig.add_axes([0.52, 0.1, 0.11, yA - 0.17]); forest(ax, rows, (0.7, 6.5), [1, 2, 4], "OR per SD", colx=1.08, fs=6.0)

panel(fig, 0.79, yA - 0.06, "d", "Water vs clock")
P4 = rd("fd_patients.csv").dropna(subset=["onset_to_imaging_min", "im2_nwu_pen_med"]); P4 = P4[P4.im2_nwu_pen_med.between(-12, 15)]
ax = fig.add_axes([0.835, 0.1, 0.15, yA - 0.17]); ax_style(ax)
x = P4.onset_to_imaging_min / 60; yv = P4.im2_nwu_pen_med
ax.axhline(4, color=INK3, lw=0.4, ls=(0, (2, 2)))
ax.scatter(x, yv, s=9, c=np.where(yv >= 4, VERM, NAVY), alpha=0.85, edgecolors="white", linewidths=0.3, zorder=3)
rho = pd.Series(x.values).rank().corr(pd.Series(yv.values).rank())
ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16"]); ax.minorticks_off()
ax.set_xlabel("Onset to CT (h)"); ax.set_ylabel("Median penumbral NWU (%)")
ax.text(0.97, 0.03, f"ρ = {rho:.2f}", transform=ax.transAxes, fontsize=6.0, ha="right", va="bottom", color=INK2)
fig.text(0.1, 0.015, "Wake-up stroke (onset unknown, n = 40): OR 1.09 per +2% water for penumbral infarction (1.03–1.16), P = 0.004.", fontsize=5.9, color=INK3)
save(fig, "Figure4_tissue_clock")

# ================================================================== FIGURE 5
fig = plt.figure(figsize=(W, 6.0)); H = 6.0
panel(fig, 0.01, 0.985, "a", "Water-laden penumbra survives fast complete reperfusion (eTICI 3, CT-to-reperfusion ≤ 2 h; rule-based selection)")
tw = 0.152; th = tw * W / H; yA = 0.955 - th - 0.012; x0 = 0.03
for i, s in enumerate(ROLE("fig5")):
    dd = case(s); e = sl(dd, 0); b = box(e); I = info(s)
    a1 = fig.add_axes([x0 + i * 2 * (tw + 0.004) + i * 0.012, yA, tw, th]); im = show(a1, e, b, "nwu")
    a2 = fig.add_axes([x0 + i * 2 * (tw + 0.004) + i * 0.012 + tw + 0.004, yA, tw, th]); show(a2, e, b, "fate")
    tag(a1, f"water {I.im2_nwu_pen_med:+.1f}%", fs=5.8, bold=True); tag(a2, f"{100 * I.lost:.0f}% infarcted", loc="bl", fs=5.8, bold=True)
    tag(a1, f"{I.delay_h:.1f} h to reperfusion", loc="bl", fs=5.4)
cbar(fig, im, [0.03, yA - 0.03, 0.13, 0.006], "NWU (%)", [-8, 0, 6, 12]); chip_legend(fig, 0.22, yA - 0.024, FATE_ITEMS, dx=0.12)

yb = 0.09; hb = yA - 0.17 - yb
panel(fig, 0.01, yA - 0.075, "b", "No point of no return (eTICI 3 + fast, n = 39)")
G4 = pd.DataFrame({"lab": ["<−2", "−2–0", "0–2", "2–4", "4–8", "≥8"],            # paper2_expansion_G.csv G4
                   "pct": [5.54, 6.25, 6.81, 7.38, 8.46, 10.45], "lo": [2.89, 3.39, 3.84, 3.94, 4.52, 5.43], "hi": [9.19, 10.21, 11.17, 12.11, 13.23, 16.04]})
ax = fig.add_axes([0.075, yb, 0.36, hb]); ax_style(ax)
for i, r in G4.iterrows():
    ax.bar(i, 100, width=0.72, color="#dceefa", zorder=1, lw=0); ax.bar(i, r.pct, width=0.72, color=VERM, zorder=2, lw=0)
    ax.plot([i, i], [r.lo, r.hi], color=INK, lw=0.7, zorder=3)
    ax.text(i, 100 - 2.5, f"{100 - r.pct:.0f}%", ha="center", va="top", fontsize=6.0, color=NAVY, fontweight="bold")
    ax.text(i, r.hi + 2, f"{r.pct:.0f}%", ha="center", va="bottom", fontsize=5.8, color=VERM)
ax.set_xticks(range(6)); ax.set_xticklabels(G4.lab); ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_xlabel("Voxel net water uptake (%)"); ax.set_ylabel("Penumbra (%)")
ax.text(5.55, 60, "saved", color=NAVY, fontsize=6.2, fontweight="bold", rotation=90, va="center"); ax.text(5.55, 6, "infarcted", color=VERM, fontsize=6.0, fontweight="bold", rotation=90, va="bottom")

panel(fig, 0.5, yA - 0.075, "c", "Every hour of delay costs tissue, at any water level")
DL = rd("fd_curve_delay.csv")
ax = fig.add_axes([0.565, yb, 0.27, hb]); ax_style(ax, grid=True)
for wv, c, lab, orr in [("NWU < 4%", NAVY, "water < 4%", "OR 1.54 per h (1.17–2.02)"), ("NWU >= 4%", VERM, "water ≥ 4%", "OR 1.44 per h (1.17–1.78)")]:   # G1
    s = DL[DL.water == wv].sort_values("bin"); band_curve(ax, s.bin.values.astype(float), s, c, lab, dx=0.1)
    ax.text(s.bin.values[-1] + 0.1, s.pct.values[-1] - (2.4 if c == NAVY else -2.4), orr, color=c, fontsize=5.5, va="center")
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["< 1.5", "1.5–2.5", "≥ 2.5"]); ax.set_xlim(-0.25, 2.2); ax.set_ylim(0, 33)
ax.set_xlabel("CT to reperfusion (h)"); ax.set_ylabel("Penumbra infarcted (%)")
ax.text(0.02, 0.97, "observed, eTICI 2c–3 (n = 65)\nadjusted water × time P = 0.42", transform=ax.transAxes, fontsize=5.6, color=INK3, va="top")
# loss per 30 min (g-computation, G1)
ax2 = fig.add_axes([0.89, yb + 0.02, 0.09, hb - 0.06]); ax_style(ax2)
for i, (lab, e_, lo_, hi_, c) in enumerate([("low", 1.89, 0.43, 4.48, NAVY), ("water-\nladen", 2.29, 0.59, 4.43, VERM)]):
    ax2.bar(i, e_, width=0.6, color=c, alpha=0.9, lw=0); ax2.plot([i, i], [lo_, hi_], color=INK, lw=0.7)
ax2.set_xticks([0, 1]); ax2.set_xticklabels(["low", "water-\nladen"], fontsize=5.6); ax2.set_ylim(0, 5); ax2.set_ylabel("mL lost per 100 mL\nper extra 30 min", fontsize=5.8)
save(fig, "Figure5_not_a_write_off")

# ================================================================== FIGURE 6
fig = plt.figure(figsize=(W, 6.6)); H = 6.6
sid = ROLE("fig6")[0]; dd = case(sid); e = sl(dd, 0); b = box(e); I = info(sid)
panel(fig, 0.01, 0.985, "a", "Focal swelling: CSF squeezed out of the ischaemic penumbra")
tw = 0.2; th = tw * W / H; yA = 0.955 - th - 0.02
a1 = fig.add_axes([0.03, yA, tw, th]); under(a1, e, b, 0, 70)
overlay(a1, np.where(e["csf"], 1.0, np.nan), b, ListedColormap([SKY]), vmin=0, vmax=1, alpha=0.85); contour(a1, e["pen"], b, AMB, 0.8)
mxl = float(e["midx"][0]); a1.axvline(mxl - b[2], color="white", lw=0.5, ls=(0, (3, 2))); tag(a1, "NCCT · CSF < 15 HU", fs=5.6)
# zoom: ischaemic vs mirror patch (mirror flipped so sulci line up)
pm = e["pen"].copy(); iy, ix = [int(v) for v in ndi.center_of_mass(pm)]; mx = int(round(2 * mxl - ix)); hz = 22
zi = (iy - hz, iy + hz, ix - hz, ix + hz); zm = (iy - hz, iy + hz, mx - hz, mx + hz)
for (rect_x, zz, t, c, flip) in [(0.25, zi, "ischaemic side", AMB, False), (0.25 + tw * 0.5 + 0.004, zm, "mirror side", NAVY, True)]:
    az = fig.add_axes([rect_x, yA + th / 2 + 0.002, tw * 0.5, th / 2 - 0.002])
    base = crop(np.where(e["brain"], e["ncct"], -100), zz); cs_ = crop(np.where(e["csf"], 1.0, np.nan), zz)
    if flip:
        base, cs_ = base[:, ::-1], cs_[:, ::-1]
    az.imshow(base, cmap="gray", vmin=0, vmax=70, interpolation="bilinear"); az.imshow(cs_, cmap=ListedColormap([SKY]), alpha=0.85, interpolation="nearest")
    az.set_xticks([]); az.set_yticks([]); [s_.set_edgecolor(c) or s_.set_linewidth(1.2) for s_ in az.spines.values()]
    csf_pct = 100 * np.nanmean(np.nan_to_num(cs_)[np.isfinite(base) & (base > -50)]); tag(az, f"{t}\nCSF {csf_pct:.0f}%", fs=5.2)
    a1.add_patch(Rectangle((zz[2] - b[2], zz[0] - b[0]), 2 * hz, 2 * hz, fill=False, ec=c, lw=0.8))
a3 = fig.add_axes([0.25, yA, tw, th / 2 - 0.004]); a3.set_axis_off()
a4 = fig.add_axes([0.455, yA, tw, th]); im = show(a4, e, b, "sw"); tag(a4, "swelling score · final infarct", fs=5.6)
cbar(fig, im, [0.47, yA - 0.028, tw - 0.03, 0.006], "Swelling score (CSF %, mirror − own)", [-20, 0, 15, 30])
a3.text(0.02, 0.85, "Swelling score = local CSF % on the mirror side\nminus local CSF % on the ischaemic side\n(15 mm window). Positive = CSF effaced.",
        fontsize=5.6, color=INK2, va="top", transform=a3.transAxes, linespacing=1.3)
a3.text(0.02, 0.18, f"Illustrative case · median water {I.im2_nwu_pen_med:+.1f}%\n{100 * I.lost:.0f}% of penumbra infarcted", fontsize=5.6, color=INK3,
        va="bottom", transform=a3.transAxes)

panel(fig, 0.68, 0.985, "b", "More swelling, more infarction")
SW = rd("fd_curve_swelling.csv")
ax = fig.add_axes([0.73, yA, 0.2, th - 0.01]); ax_style(ax, grid=True)
for wv, c, lab in [("NWU < 2%", NAVY, "water < 2%"), ("NWU >= 2%", VERM, "water ≥ 2%")]:
    s = SW[SW.water == wv].sort_values("bin"); band_curve(ax, s.bin.values.astype(float), s, c, lab, dx=0.15)
ax.set_xticks(range(6)); ax.set_xticklabels(["≤−10", "", "−3–3", "", "10–20", ">20"]); ax.set_xlim(-0.3, 5.3); ax.set_ylim(0, 37)
ax.set_xlabel("Swelling score"); ax.set_ylabel("Penumbra infarcted (%)")

panel(fig, 0.01, yA - 0.08, "c", "Swelling: OR per +10 points and every robustness check")
rows = [{"label": "Main analysis"},
        {"label": "15 mm window, CSF < 15 HU", "est": 1.196, "lo": 1.104, "hi": 1.296, "p": 1.2e-5, "color": AMB},     # K_swelling ref
        {"label": "Geometry"},
        {"label": "10 mm window", "est": 1.197, "lo": 1.122, "hi": 1.276, "p": 4.7e-8, "color": AMB},
        {"label": "20 mm window", "est": 1.212, "lo": 1.098, "hi": 1.338, "p": 0.00014, "color": AMB},
        {"label": "Good midline symmetry only", "est": 1.224, "lo": 1.119, "hi": 1.338, "p": 8.9e-6, "color": AMB},
        {"label": "Adjusted for atrophy asymmetry", "est": 1.195, "lo": 1.107, "hi": 1.289, "p": 4.3e-6, "color": AMB},
        {"label": "Tissue"},
        {"label": "Without hypodensity (NWU < 2%)", "est": 1.131, "lo": 1.021, "hi": 1.253, "p": 0.019, "color": AMB},
        {"label": "High blood volume (rCBV ≥ 1)", "est": 1.177, "lo": 1.074, "hi": 1.290, "p": 0.0005, "color": AMB},
        {"label": "Sulcal-only, cortical voxels", "est": 1.137, "lo": 0.975, "hi": 1.325, "p": 0.10},
        {"label": "CSF threshold"},
        {"label": "< 10 HU (stricter)", "est": 1.350, "lo": 1.187, "hi": 1.534, "p": 4e-6, "color": AMB},             # L
        {"label": "< 20 HU (looser)", "est": 1.056, "lo": 0.991, "hi": 1.125, "p": 0.095}]
ax = fig.add_axes([0.3, 0.06, 0.2, yA - 0.18]); forest(ax, rows, (0.93, 1.6), [1, 1.2, 1.4], "OR per +10 points", colx=1.05, pcol=1.62, fs=6.0)

panel(fig, 0.72, yA - 0.08, "d", "Regional water")
ax = fig.add_axes([0.72, yA - 0.36, 0.13, 0.13 * W / H]); under(ax, e, b)
sm = smooth_in(e["nwu"], e["pen"]); ax.imshow(crop(sm, b), cmap=NWUC, norm=TwoSlopeNorm(0, -8, 12), alpha=0.9, interpolation="bilinear")
cy, cx = [int(v) for v in ndi.center_of_mass(e["pen"])]; mm = float(e["zooms"][0])
for rr_, ls in [(10, (0, (2, 1.5))), (20, (0, (2, 1.5)))]:
    ax.add_patch(Circle((cx - b[2], cy - b[0]), rr_ / mm, fill=False, ec="white", lw=0.7, ls=ls))
ax.plot(cx - b[2], cy - b[0], "s", ms=3, color="white", mec=INK, mew=0.4)
tag(ax, "spot · 10–20 mm ring", fs=5.2)
rows = [{"label": "Own spot (9 × 9)", "est": 1.0138, "lo": 1.0067, "hi": 1.0210, "p": 0.0001},     # H_voxel H3
        {"label": "10–20 mm ring", "est": 1.0946, "lo": 1.0401, "hi": 1.1521, "p": 0.0005}]
ax = fig.add_axes([0.82, 0.08, 0.06, 0.1]); forest(ax, rows, (0.98, 1.18), [1, 1.1], "OR per +2%", colx=1.12, fs=5.8, zebra=False)
save(fig, "Figure6_swelling_and_regional_water")
print("done")
