"""Tier-1 figures, design v4 (built from scratch). RENDER ONLY: no statistics are computed here.
Inputs: isles24-fig-data (curves), isles24-fig-data3 (surfaces, per-patient summaries), isles24-fig-cases2 / isles24-fig-case (image slices).
Every model estimate is typed in from results/*.csv (file and row named next to it). Descriptive displays are labelled 'observed'."""
import glob, os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize, to_rgb
from matplotlib.cm import ScalarMappable
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Wedge, Polygon, PathPatch
from matplotlib.path import Path
from matplotlib.transforms import Affine2D
from scipy import ndimage as ndi
from scipy.stats import gaussian_kde
warnings.filterwarnings("ignore")
OUT = "/kaggle/working"
find = lambda pat: sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
rd = lambda f: pd.read_csv(find(f)[0])
FONT = "DejaVu Sans"
for cand in ["Liberation Sans", "Arial", "Helvetica"]:
    try:
        fm.findfont(cand, fallback_to_default=False); FONT = cand; break
    except Exception:
        pass

# ------------------------------------------------------------------ design system
# semantic colour roles (OKLab/Machado CVD check: min pairwise dE 9.9 deutan, 11.7 tritan, 12.3 protan)
WATER, INF, SAVED, CORE, SWELL, TIME = "#2B63A6", "#C42847", "#7FCDBB", "#2A1030", "#D9822B", "#7A808C"
INK, INK2, INK3, HAIR, PAPER = "#16181D", "#4A4F59", "#8A909B", "#DADDE2", "#F5F6F8"
CSF = "#56C1E8"
WATER_SEQ = LinearSegmentedColormap.from_list("w", ["#F3F7FC", "#D5E4F3", "#A6C6E6", "#6A9ED2", "#3A72B5", "#1E4E8C", "#0D2C5A"])
NWU_DIV = LinearSegmentedColormap.from_list("nwu", ["#6B4A2E", "#B89A72", "#EFE7DA", "#F7F7F5", "#A9C8E8", "#3A72B5", "#0D2C5A"])
RISK = LinearSegmentedColormap.from_list("risk", ["#FFF9F2", "#FCE0C8", "#F6B094", "#E6766E", "#C94056", "#94204A", "#561236"])
SW_DIV = LinearSegmentedColormap.from_list("sw", ["#46566E", "#9AA6B8", "#F4F1EC", "#F3C79A", "#D9822B", "#8A4A10"])
TMAXC = LinearSegmentedColormap.from_list("tm", ["#2B0F3A", "#6A1F6B", "#B23A63", "#E9694B", "#F8A65A", "#FCE6A6"])
CBFC = plt.cm.cividis
MRS7 = ["#0F6B63", "#3E9C8F", "#9ED2C6", "#E9E5DC", "#EFB6A8", "#D2576A", "#7E1838"]
NWU_NORM, SW_NORM = TwoSlopeNorm(0, -8, 12), TwoSlopeNorm(0, -20, 30)
W = 7.2
plt.rcParams.update({
    "font.family": FONT, "font.size": 6.2, "axes.linewidth": 0.45, "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.labelsize": 6.2,
    "xtick.labelsize": 5.7, "ytick.labelsize": 5.7, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.45, "ytick.major.width": 0.45,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.major.pad": 1.6, "ytick.major.pad": 1.6, "axes.labelpad": 2.2,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white", "lines.solid_capstyle": "round"})
rs = np.random.default_rng(5)
STROKE = [pe.withStroke(linewidth=1.5, foreground="black")]


def spine(ax, left=True, bottom=True, grid=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_visible(left); ax.spines["bottom"].set_visible(bottom)
    for s in ("left", "bottom"):
        ax.spines[s].set_position(("outward", 2.5))
    if grid:
        ax.grid(axis=grid, color=HAIR, lw=0.35, ls=(0, (1, 1.5)), zorder=0)
    ax.set_axisbelow(True)


def ptxt(p):
    return "P < 0.001" if p < 0.001 else f"P = {p:.3f}" if p < 0.01 else f"P = {p:.2f}"


class Fig:
    def __init__(self, h):
        self.h = h; self.f = plt.figure(figsize=(W, h)); self.oy = 0.0

    def ax(self, x, y, w, h, **k):
        return self.f.add_axes([x / W, 1 - (y + self.oy + h) / self.h, w / W, h / self.h], **k)

    def t(self, x, y, s, **k):
        k.setdefault("fontsize", 6.0); k.setdefault("color", INK); k.setdefault("va", "top")
        return self.f.text(x / W, 1 - (y + self.oy) / self.h, s, **k)

    def head(self, x, y, letter, kicker, title, color=INK3):
        self.t(x, y, letter, fontsize=8.5, fontweight="bold")
        self.t(x + 0.17, y + 0.03, title, fontsize=6.6, color=INK)

    def line(self, xs, ys, **k):
        self.f.lines.append(plt.Line2D([x / W for x in xs], [1 - (y + self.oy) / self.h for y in ys], transform=self.f.transFigure, **k))

    def box(self, x, y, w, h, **k):
        self.f.patches.append(FancyBboxPatch((x / W, 1 - (y + self.oy + h) / self.h), w / W, h / self.h, transform=self.f.transFigure, **k))

    def key(self, x, y, items, dx=1.0, fs=5.6, kind="sq"):
        for i, (c, t) in enumerate(items):
            xx = x + i * dx
            if kind == "sq":
                self.box(xx, y - 0.035, 0.08, 0.07, boxstyle="round,pad=0,rounding_size=0.002", fc=c, ec="none")
            else:
                self.line([xx, xx + 0.12], [y, y], color=c, lw=1.2)
            self.t(xx + (0.11 if kind == "sq" else 0.16), y, t, fontsize=fs, color=INK2, va="center")

    def cbar(self, cmap, norm, x, y, w, h, label, ticks, orient="horizontal", fs=5.3):
        cax = self.ax(x, y, w, h); cb = self.f.colorbar(ScalarMappable(norm, cmap), cax=cax, orientation=orient, ticks=ticks)
        cb.outline.set_visible(False); cb.ax.tick_params(labelsize=fs, length=1.4, pad=1, width=0.35, color=INK3)
        cb.set_label(label, fontsize=fs + 0.2, labelpad=1.5, color=INK2); return cb

    def save(self, name):
        for e in ("png", "pdf"):
            self.f.savefig(os.path.join(OUT, f"{name}.{e}"), dpi=450 if e == "png" else None)
        plt.close(self.f); print("saved", name, flush=True)


# ------------------------------------------------------------------ images: composited RGB (crisp, no stacked alpha)
def case(sid):
    fs_ = find(f"case_{sid}.npz"); z = None
    for f_ in fs_[::-1]:
        zz = np.load(f_)
        if "slices" in zz.files:
            z = zz; break
    z = z if z is not None else np.load(fs_[-1]); d = {k: z[k] for k in z.files}
    if d["ncct"].ndim == 2:
        for k in list(d):
            if isinstance(d[k], np.ndarray) and d[k].ndim == 2:
                d[k] = d[k][None]
    return d


def sl(d, s):
    return {k: (v[s] if isinstance(v, np.ndarray) and v.ndim == 3 else v) for k, v in d.items()}


def main_slice(d):
    return int(np.argmax([(d["pen"][j] | d["final"][j]).sum() for j in range(d["ncct"].shape[0])]))


def slice_order(d):
    n = d["ncct"].shape[0]; return sorted(range(n), key=lambda j: int(d["slices"][j])) if "slices" in d else list(range(n))


def bbox(m, pad=6, minsz=0):
    ii, jj = np.where(m); a, b, c, f = ii.min() - pad, ii.max() + pad, jj.min() - pad, jj.max() + pad
    s = max(b - a, f - c, minsz); a, c = a - (s - (b - a)) // 2, c - (s - (f - c)) // 2
    return a, a + s, c, c + s


def brainbox(e):
    return bbox(e["brain"], 4)


def lesionbox(e, pad=14, minsz=110):
    return bbox(e["pen"] | e["final"] | e["core"], pad, minsz)


def crop(v, b, fill=np.nan):
    a, b_, c, f = b; H, Wd = v.shape; out = np.full((b_ - a, f - c), fill, float)
    ia, ib, ja, jb = max(a, 0), min(b_, H), max(c, 0), min(f, Wd)
    out[ia - a:ib - a, ja - c:jb - c] = v[ia:ib, ja:jb]; return out


def smooth_in(v, m, s=1.0):
    w = np.where(m & np.isfinite(v), v, 0.0); k = (m & np.isfinite(v)).astype(float)
    return np.where(m, ndi.gaussian_filter(w, s) / np.maximum(ndi.gaussian_filter(k, s), 1e-3), np.nan)


def ct_rgb(e, b, lo=0, hi=80, sm=0.0):
    g = crop(np.where(e["brain"], smooth_in(e["ncct"], e["brain"], sm) if sm else e["ncct"], np.nan), b); v = np.clip((g - lo) / (hi - lo), 0, 1); v[np.isnan(g)] = 0
    return np.dstack([v, v, v]), np.isfinite(g)


def paint(rgb, mask, color, alpha):
    c = np.array(to_rgb(color)); rgb[mask] = rgb[mask] * (1 - alpha) + c * alpha


def paint_map(rgb, val, cmap, norm, alpha):
    m = np.isfinite(val)
    if m.any():
        rgb[m] = rgb[m] * (1 - alpha) + cmap(norm(val[m]))[:, :3] * alpha


def comp(e, b, kind):
    rgb, br = ct_rgb(e, b, 12, 58, sm=0.8) if kind == "ctn" else ct_rgb(e, b); C = lambda k: crop(e[k].astype(float), b, 0) > 0.5
    if kind == "tmax":
        paint_map(rgb, np.where(C("hyp") | (crop(e["tmax"], b) > 4) & br & ~C("csf"), crop(e["tmax"], b), np.nan), TMAXC, Normalize(4, 20), 0.9)
    elif kind == "rcbf":
        paint_map(rgb, np.where(br & ~C("csf"), np.clip(crop(e["rcbf"], b), 0, 1.3), np.nan), CBFC, Normalize(0, 1.2), 0.85)
    elif kind == "masks":
        paint(rgb, C("pen"), "#F1E3C6", 0.7); paint(rgb, C("core"), CORE, 0.9)
    elif kind == "nwu":
        paint_map(rgb, crop(smooth_in(e["nwu"], e["pen"]), b), NWU_DIV, NWU_NORM, 0.95)
    elif kind == "fate":
        pen, fin = C("pen"), C("final"); paint(rgb, pen & ~fin, SAVED, 0.82); paint(rgb, pen & fin, INF, 0.9); paint(rgb, C("core"), CORE, 0.9)
    elif kind == "dwi":
        x = crop(e["dwi"], b); pos = x[np.isfinite(x) & (x > 0)]; lo, hi = np.percentile(pos, [1, 99.6]) if pos.size else (0, 1)
        v = np.nan_to_num(np.clip((x - lo) / (hi - lo), 0, 1)); rgb = np.dstack([v, v, v])
    elif kind == "sw":
        paint_map(rgb, crop(smooth_in(e["sw15"], e["pen"], 1.5), b), SW_DIV, SW_NORM, 0.92)
    elif kind == "csf":
        paint(rgb, C("csf"), CSF, 0.85)
    return np.clip(rgb, 0, 1)


def tile(ax, e, b, kind, outline=None, pen_line=False):
    ax.imshow(comp(e, b, kind), interpolation="bilinear"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if pen_line:
        cont(ax, e["pen"], b, "white", 0.35)
    if outline:
        cont(ax, e["final"], b, "black", 1.7); cont(ax, e["final"], b, outline, 0.75)


def cont(ax, m, b, color, lw, ls="solid"):
    mm = crop(m.astype(float), b, 0)
    if mm.max() > 0.5:
        ax.contour(ndi.gaussian_filter(mm, 0.6), levels=[0.5], colors=[color], linewidths=lw, linestyles=ls)


def lab(ax, text, loc="tl", fs=5.4, bold=False, color="white"):
    x, ha = (0.045, "left") if loc[1] == "l" else (0.955, "right"); y, va = (0.955, "top") if loc[0] == "t" else (0.045, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, color=color, fontsize=fs, ha=ha, va=va, path_effects=STROKE)


def scalebar(ax, e, b, mm=20):
    px = mm / float(np.atleast_1d(e["zooms"])[0]); s = b[1] - b[0]
    ax.plot([s * 0.94 - px, s * 0.94], [s * 0.93] * 2, color="white", lw=1.1, solid_capstyle="butt")
    ax.text(s * 0.94 - px / 2, s * 0.905, f"{mm} mm", color="white", fontsize=4.8, ha="center", va="bottom")


# ------------------------------------------------------------------ statistical marks
def capsule(ax, y, est, lo, hi, color, sig=True, h=0.32, ms=4.2, horizontal=True):
    """Estimate as a rounded capsule (CI) with a ringed dot (point); hollow when the CI crosses 1 (or 0)."""
    if horizontal:
        ax.plot([lo, hi], [y, y], color=color, lw=3.4, alpha=0.22 if sig else 0.12, solid_capstyle="round", zorder=2)
        ax.plot([lo, hi], [y, y], color=color, lw=0.7, alpha=0.9 if sig else 0.6, zorder=3)
        ax.plot(est, y, "o", ms=ms, mfc=color if sig else "white", mec="white" if sig else color, mew=0.8 if sig else 0.9, zorder=4)
    else:
        ax.plot([y, y], [lo, hi], color=color, lw=3.4, alpha=0.22 if sig else 0.12, solid_capstyle="round", zorder=2)
        ax.plot([y, y], [lo, hi], color=color, lw=0.7, alpha=0.9 if sig else 0.6, zorder=3)
        ax.plot(y, est, "o", ms=ms, mfc=color if sig else "white", mec="white" if sig else color, mew=0.8 if sig else 0.9, zorder=4)


def eye(ax, pos, est, lo, hi, color, log=True, horizontal=True, h=0.42, ms=3.6, sig=True, z=3):
    """Confidence 'eye': the normal sampling distribution implied by the 95% CI (split-normal when asymmetric), darker inside the CI."""
    f, g = (np.log, np.exp) if log else ((lambda v: np.asarray(v, float)), (lambda v: v))
    m = float(f(est)); sl = max(float(f(est) - f(lo)) / 1.959964, 1e-9); sr = max(float(f(hi) - f(est)) / 1.959964, 1e-9)
    t = np.r_[np.linspace(m - 3.0 * sl, m, 90), np.linspace(m, m + 3.0 * sr, 90)[1:]]
    a = np.exp(-0.5 * np.where(t < m, (t - m) / sl, (t - m) / sr) ** 2) * h / 2; x = g(t); inn = (t >= f(lo)) & (t <= f(hi))
    fb = ax.fill_between if horizontal else ax.fill_betweenx
    fb(x, pos - a, pos + a, color=color, alpha=0.13, lw=0, zorder=z - 1)
    fb(x, pos - a, pos + a, where=inn, color=color, alpha=0.33 if sig else 0.18, lw=0, zorder=z - 1, interpolate=True)
    if horizontal:
        ax.plot([lo, hi], [pos, pos], color=color, lw=0.7, zorder=z, solid_capstyle="butt")
        ax.plot(est, pos, "o", ms=ms, mfc=color if sig else "white", mec="white" if sig else color, mew=0.7, zorder=z + 1)
    else:
        ax.plot([pos, pos], [lo, hi], color=color, lw=0.7, zorder=z, solid_capstyle="butt")
        ax.plot(pos, est, "o", ms=ms, mfc=color if sig else "white", mec="white" if sig else color, mew=0.7, zorder=z + 1)


def fan(ax, x, mid, lo, hi, color, lw=1.1, z=2):
    """Nested 95/80/50% bands (normal approximation to the reported 95% CI, asymmetric sides kept)."""
    x, mid, lo, hi = [np.asarray(v, float) for v in (x, mid, lo, hi)]
    for q, al in [(1.0, 0.09), (0.654, 0.12), (0.344, 0.16)]:
        ax.fill_between(x, mid - q * (mid - lo), mid + q * (hi - mid), color=color, alpha=al, lw=0, zorder=z)
    ax.plot(x, mid, color=color, lw=lw, zorder=z + 1)


def surface_grid(df, xe, ye, sig=1.0, nmin=15):
    nx, ny = len(xe) - 1, len(ye) - 1; IW = np.zeros((ny, nx)); Wt = np.zeros((ny, nx)); NP = np.zeros((ny, nx))
    for r in df.itertuples():
        IW[int(r.yb), int(r.xb)] = r.iw; Wt[int(r.yb), int(r.xb)] = r.w; NP[int(r.yb), int(r.xb)] = r.n_pat
    Z = 100 * ndi.gaussian_filter(IW, sig) / np.maximum(ndi.gaussian_filter(Wt, sig), 1e-9)
    return np.ma.masked_where(NP < nmin, Z), IW, Wt


def landscape(ax, Z, xe, ye, levels, lab_levels):
    xc, yc = (np.array(xe[:-1]) + np.array(xe[1:])) / 2, (np.array(ye[:-1]) + np.array(ye[1:])) / 2
    cf = ax.contourf(xc, yc, Z, levels=levels, cmap=RISK, extend="both", antialiased=True)
    cs = ax.contour(xc, yc, Z, levels=lab_levels, colors="white", linewidths=0.6)
    cl = ax.clabel(cs, fmt="%d%%", fontsize=4.9, inline=True, inline_spacing=1.5)
    for t_ in cl:
        t_.set_color("white"); t_.set_path_effects([pe.withStroke(linewidth=1.1, foreground="#00000060")])
    for s in ax.spines.values():
        s.set_visible(False)
    return cf


def split_density(ax, a, b, xlim, ca, cb, bw=0.22, scale=1.0, y0=0.0):
    xs = np.linspace(*xlim, 400)
    for v, c, sgn in [(a, ca, 1), (b, cb, -1)]:
        v = v[np.isfinite(v)]; med = np.median(v) if len(v) else np.nan; v = v[(v >= xlim[0]) & (v <= xlim[1])]
        if len(v) < 10:
            continue
        k = gaussian_kde(v, bw_method=bw)(xs); k = k / k.max() * scale
        ax.fill_between(xs, y0, y0 + sgn * k, color=c, alpha=0.75 if c == SAVED else 0.8, lw=0)
        ax.plot(xs, y0 + sgn * k, color=c, lw=0.6)
        kk = np.interp(med, xs, k)
        ax.plot([med, med], [y0, y0 + sgn * kk], color="white", lw=1.6); ax.plot([med, med], [y0, y0 + sgn * kk], color=INK, lw=0.7)
    ax.axhline(y0, color=INK2, lw=0.4)


def mrs_scale(F, x, y, m, w=0.95, h=0.12):
    s = w / 7
    for k in range(7):
        F.box(x + k * s + 0.006, y, s - 0.012, h, boxstyle="round,pad=0,rounding_size=0.002", fc=MRS7[k], ec="none", alpha=1 if k == m else 0.35)
        F.t(x + k * s + s / 2, y + h + 0.03, str(k), fontsize=4.9, color=INK if k == m else INK3, ha="center", fontweight="bold" if k == m else None)
    F.box(x + m * s - 0.004, y - 0.02, s + 0.008, h + 0.04, boxstyle="round,pad=0,rounding_size=0.004", fc="none", ec=INK, lw=0.8)
    F.t(x, y - 0.05, "3-month mRS", fontsize=5.0, color=INK3, va="bottom")


def clock(ax, hours, color=TIME, full=6):
    ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal"); ax.set_axis_off()
    ax.add_patch(Circle((0, 0), 1, fc="white", ec=INK3, lw=0.6))
    ax.add_patch(Wedge((0, 0), 1, 90 - 360 * min(hours, full) / full, 90, fc=color, ec="none", alpha=0.85))
    for k in range(full):
        a = np.pi / 2 - 2 * np.pi * k / full; ax.plot([0.82 * np.cos(a), np.cos(a)], [0.82 * np.sin(a), np.sin(a)], color=INK3, lw=0.4)


import io
ROC = pd.read_csv(io.StringIO("""model,fpr,tpr
CTP,0.0,0.0
CTP,0.0012,0.0002
CTP,0.0015,0.0005
CTP,0.0022,0.0034
CTP,0.003,0.0064
CTP,0.0036,0.0091
CTP,0.0045,0.0134
CTP,0.0048,0.0147
CTP,0.0053,0.0209
CTP,0.0064,0.0291
CTP,0.0068,0.0307
CTP,0.0074,0.0308
CTP,0.0078,0.0312
CTP,0.0125,0.0322
CTP,0.0129,0.0331
CTP,0.0131,0.0331
CTP,0.0136,0.0336
CTP,0.0139,0.0344
CTP,0.0141,0.0345
CTP,0.0145,0.0356
CTP,0.0147,0.0367
CTP,0.0213,0.038
CTP,0.026,0.0488
CTP,0.0274,0.0529
CTP,0.0282,0.0559
CTP,0.0319,0.0632
CTP,0.0363,0.0641
CTP,0.0439,0.0747
CTP,0.0459,0.0806
CTP,0.0483,0.0904
CTP,0.0503,0.0984
CTP,0.0546,0.1081
CTP,0.0592,0.116
CTP,0.0648,0.1278
CTP,0.0677,0.14
CTP,0.0724,0.1487
CTP,0.0773,0.157
CTP,0.0812,0.1631
CTP,0.0813,0.1631
CTP,0.0849,0.1688
CTP,0.0875,0.1829
CTP,0.0911,0.1972
CTP,0.0962,0.2127
CTP,0.099,0.2247
CTP,0.1022,0.2376
CTP,0.1066,0.2474
CTP,0.1068,0.2475
CTP,0.1071,0.2477
CTP,0.1115,0.2682
CTP,0.1116,0.2682
CTP,0.114,0.2755
CTP,0.1158,0.2829
CTP,0.1161,0.283
CTP,0.1215,0.2842
CTP,0.1248,0.2977
CTP,0.1249,0.2978
CTP,0.125,0.298
CTP,0.125,0.298
CTP,0.1286,0.3118
CTP,0.1332,0.3175
CTP,0.1333,0.3178
CTP,0.1334,0.3178
CTP,0.1376,0.3243
CTP,0.1424,0.3314
CTP,0.1425,0.3314
CTP,0.1426,0.3315
CTP,0.1426,0.3315
CTP,0.1428,0.3315
CTP,0.1474,0.3357
CTP,0.1475,0.3361
CTP,0.1527,0.3467
CTP,0.1534,0.3513
CTP,0.1535,0.3515
CTP,0.1563,0.3595
CTP,0.1563,0.3595
CTP,0.1564,0.3595
CTP,0.1594,0.3692
CTP,0.1644,0.3821
CTP,0.1683,0.3962
CTP,0.1724,0.3965
CTP,0.1732,0.3965
CTP,0.1781,0.3991
CTP,0.1793,0.3996
CTP,0.1885,0.4002
CTP,0.1904,0.4004
CTP,0.1909,0.4004
CTP,0.1933,0.4045
CTP,0.1942,0.4047
CTP,0.195,0.4058
CTP,0.2047,0.4128
CTP,0.2058,0.4133
CTP,0.2125,0.414
CTP,0.2208,0.4202
CTP,0.222,0.422
CTP,0.2227,0.4228
CTP,0.2243,0.4257
CTP,0.2252,0.4343
CTP,0.2258,0.4346
CTP,0.2278,0.4376
CTP,0.2289,0.44
CTP,0.2313,0.4437
CTP,0.2313,0.4438
CTP,0.2359,0.4476
CTP,0.2442,0.4535
CTP,0.254,0.4598
CTP,0.2597,0.4632
CTP,0.2656,0.4708
CTP,0.2701,0.4772
CTP,0.2719,0.4822
CTP,0.2764,0.4887
CTP,0.2819,0.4932
CTP,0.2887,0.4997
CTP,0.2925,0.5085
CTP,0.2933,0.5099
CTP,0.2976,0.523
CTP,0.3013,0.5332
CTP,0.3029,0.5333
CTP,0.3075,0.5431
CTP,0.3167,0.5447
CTP,0.3196,0.5537
CTP,0.325,0.5661
CTP,0.3287,0.5783
CTP,0.3363,0.582
CTP,0.3478,0.5882
CTP,0.3479,0.5882
CTP,0.3559,0.5934
CTP,0.3672,0.6015
CTP,0.375,0.6016
CTP,0.3765,0.6021
CTP,0.3873,0.6112
CTP,0.3884,0.6121
CTP,0.3965,0.6166
CTP,0.3973,0.6172
CTP,0.3975,0.6172
CTP,0.4057,0.6177
CTP,0.4058,0.6178
CTP,0.4111,0.6199
CTP,0.4175,0.6309
CTP,0.4253,0.6449
CTP,0.4254,0.6449
CTP,0.4262,0.6456
CTP,0.4276,0.6461
CTP,0.4352,0.6568
CTP,0.442,0.6687
CTP,0.4426,0.6695
CTP,0.443,0.67
CTP,0.4542,0.6751
CTP,0.4543,0.6751
CTP,0.4544,0.6752
CTP,0.4581,0.6771
CTP,0.4582,0.6771
CTP,0.4637,0.679
CTP,0.4675,0.6822
CTP,0.4682,0.6827
CTP,0.4682,0.6827
CTP,0.4684,0.6827
CTP,0.4711,0.6857
CTP,0.4712,0.6857
CTP,0.4713,0.6859
CTP,0.4738,0.6879
CTP,0.4799,0.6922
CTP,0.4868,0.6947
CTP,0.4916,0.6977
CTP,0.4917,0.6978
CTP,0.4918,0.6979
CTP,0.4927,0.6994
CTP,0.496,0.703
CTP,0.4961,0.7032
CTP,0.4962,0.7033
CTP,0.4963,0.7034
CTP,0.5009,0.7069
CTP,0.501,0.7071
CTP,0.5011,0.7071
CTP,0.5012,0.7072
CTP,0.5013,0.7072
CTP,0.5013,0.7073
CTP,0.506,0.7221
CTP,0.506,0.7223
CTP,0.5095,0.7285
CTP,0.5209,0.7298
CTP,0.5251,0.7365
CTP,0.5251,0.7366
CTP,0.5252,0.7366
CTP,0.5253,0.7367
CTP,0.5276,0.7432
CTP,0.5277,0.7434
CTP,0.5421,0.748
CTP,0.551,0.7507
CTP,0.556,0.76
CTP,0.5561,0.7601
CTP,0.5667,0.764
CTP,0.5762,0.7676
CTP,0.5764,0.7676
CTP,0.5765,0.7678
CTP,0.5765,0.7679
CTP,0.5767,0.768
CTP,0.5801,0.7775
CTP,0.5825,0.7775
CTP,0.5963,0.7849
CTP,0.5964,0.785
CTP,0.6058,0.7949
CTP,0.6059,0.7949
CTP,0.606,0.795
CTP,0.6062,0.7951
CTP,0.6143,0.8055
CTP,0.6144,0.8056
CTP,0.617,0.8061
CTP,0.6171,0.8062
CTP,0.6259,0.8065
CTP,0.626,0.8066
CTP,0.6348,0.8182
CTP,0.6373,0.8187
CTP,0.6373,0.8188
CTP,0.6393,0.8195
CTP,0.6457,0.833
CTP,0.6484,0.8342
CTP,0.6616,0.835
CTP,0.6701,0.8384
CTP,0.6756,0.8394
CTP,0.6829,0.8421
CTP,0.6842,0.8435
CTP,0.6865,0.8456
CTP,0.6867,0.8457
CTP,0.6912,0.847
CTP,0.6988,0.8482
CTP,0.7124,0.8531
CTP,0.7148,0.8538
CTP,0.7194,0.8563
CTP,0.7207,0.8571
CTP,0.7254,0.8608
CTP,0.734,0.8643
CTP,0.7421,0.8676
CTP,0.7511,0.8705
CTP,0.7546,0.8725
CTP,0.7601,0.8749
CTP,0.7693,0.878
CTP,0.7713,0.8802
CTP,0.7978,0.8821
CTP,0.8009,0.8876
CTP,0.8176,0.8896
CTP,0.8464,0.8969
CTP,0.8687,0.901
CTP,0.8895,0.9055
CTP,0.8949,0.9112
CTP,0.9166,0.919
CTP,0.9217,0.9284
CTP,0.9373,0.9356
CTP,0.9445,0.9465
CTP,0.9694,0.9597
CTP,0.9817,0.976
CTP,1.0,1.0
CTP + water,0.0,0.0
CTP + water,0.001,0.0014
CTP + water,0.0019,0.0088
CTP + water,0.0026,0.0133
CTP + water,0.003,0.0148
CTP + water,0.0032,0.0149
CTP + water,0.0034,0.0167
CTP + water,0.0036,0.0174
CTP + water,0.0041,0.0186
CTP + water,0.0042,0.019
CTP + water,0.0046,0.0204
CTP + water,0.0049,0.0207
CTP + water,0.0053,0.0223
CTP + water,0.0059,0.0245
CTP + water,0.0062,0.0254
CTP + water,0.0065,0.0263
CTP + water,0.0088,0.0296
CTP + water,0.0091,0.0307
CTP + water,0.0137,0.0395
CTP + water,0.016,0.0436
CTP + water,0.0208,0.0553
CTP + water,0.0247,0.07
CTP + water,0.0277,0.085
CTP + water,0.0321,0.097
CTP + water,0.0367,0.1115
CTP + water,0.0388,0.125
CTP + water,0.0438,0.1456
CTP + water,0.0441,0.1458
CTP + water,0.0444,0.1465
CTP + water,0.0445,0.1467
CTP + water,0.0463,0.1508
CTP + water,0.0494,0.156
CTP + water,0.0516,0.1686
CTP + water,0.0517,0.1687
CTP + water,0.0557,0.1726
CTP + water,0.0579,0.1759
CTP + water,0.0594,0.1803
CTP + water,0.0595,0.1804
CTP + water,0.062,0.1844
CTP + water,0.0624,0.1873
CTP + water,0.0635,0.1896
CTP + water,0.0649,0.1937
CTP + water,0.0651,0.194
CTP + water,0.0669,0.1961
CTP + water,0.0684,0.2019
CTP + water,0.0698,0.2042
CTP + water,0.071,0.2091
CTP + water,0.0721,0.2103
CTP + water,0.0725,0.2106
CTP + water,0.0739,0.2111
CTP + water,0.0774,0.2201
CTP + water,0.0795,0.2245
CTP + water,0.0809,0.2276
CTP + water,0.0823,0.2299
CTP + water,0.0835,0.2319
CTP + water,0.0844,0.234
CTP + water,0.0854,0.2369
CTP + water,0.0875,0.2378
CTP + water,0.0882,0.239
CTP + water,0.0909,0.241
CTP + water,0.0938,0.245
CTP + water,0.0944,0.246
CTP + water,0.0958,0.2479
CTP + water,0.0966,0.2495
CTP + water,0.0975,0.2505
CTP + water,0.0986,0.2533
CTP + water,0.1001,0.2579
CTP + water,0.1014,0.26
CTP + water,0.1042,0.2622
CTP + water,0.1061,0.2639
CTP + water,0.1093,0.265
CTP + water,0.1117,0.2676
CTP + water,0.1126,0.2688
CTP + water,0.1146,0.2718
CTP + water,0.1179,0.2748
CTP + water,0.1182,0.2754
CTP + water,0.12,0.279
CTP + water,0.1214,0.2811
CTP + water,0.1231,0.286
CTP + water,0.1249,0.2888
CTP + water,0.1254,0.2892
CTP + water,0.1264,0.2909
CTP + water,0.1276,0.294
CTP + water,0.1302,0.2978
CTP + water,0.1302,0.2978
CTP + water,0.131,0.2999
CTP + water,0.1325,0.3024
CTP + water,0.138,0.3063
CTP + water,0.1387,0.3071
CTP + water,0.141,0.3122
CTP + water,0.1425,0.3149
CTP + water,0.1448,0.3221
CTP + water,0.1458,0.3234
CTP + water,0.1465,0.3246
CTP + water,0.1468,0.3252
CTP + water,0.1502,0.3313
CTP + water,0.1504,0.3316
CTP + water,0.1513,0.3368
CTP + water,0.1525,0.3395
CTP + water,0.1554,0.3428
CTP + water,0.1572,0.348
CTP + water,0.1586,0.3519
CTP + water,0.1597,0.354
CTP + water,0.1601,0.3554
CTP + water,0.1622,0.3614
CTP + water,0.1644,0.3661
CTP + water,0.1659,0.3693
CTP + water,0.1675,0.3712
CTP + water,0.1705,0.3755
CTP + water,0.1726,0.379
CTP + water,0.1755,0.383
CTP + water,0.178,0.3929
CTP + water,0.1802,0.3959
CTP + water,0.1803,0.3963
CTP + water,0.1826,0.3971
CTP + water,0.1849,0.4012
CTP + water,0.1875,0.4086
CTP + water,0.1882,0.4091
CTP + water,0.1903,0.4141
CTP + water,0.1925,0.4164
CTP + water,0.1937,0.4182
CTP + water,0.1953,0.422
CTP + water,0.1956,0.4227
CTP + water,0.198,0.4311
CTP + water,0.2013,0.4321
CTP + water,0.2015,0.4329
CTP + water,0.2029,0.4378
CTP + water,0.2029,0.438
CTP + water,0.2053,0.4449
CTP + water,0.2092,0.4509
CTP + water,0.2095,0.4514
CTP + water,0.2142,0.4598
CTP + water,0.2152,0.462
CTP + water,0.2195,0.466
CTP + water,0.2219,0.4684
CTP + water,0.2263,0.4719
CTP + water,0.2276,0.4741
CTP + water,0.2305,0.4775
CTP + water,0.2312,0.4784
CTP + water,0.2321,0.4805
CTP + water,0.2349,0.4816
CTP + water,0.2386,0.4864
CTP + water,0.24,0.4874
CTP + water,0.2431,0.4898
CTP + water,0.2439,0.491
CTP + water,0.2462,0.4964
CTP + water,0.247,0.4972
CTP + water,0.2505,0.5028
CTP + water,0.2525,0.5053
CTP + water,0.253,0.5062
CTP + water,0.2551,0.5113
CTP + water,0.2584,0.5126
CTP + water,0.264,0.5223
CTP + water,0.2643,0.5226
CTP + water,0.2676,0.5266
CTP + water,0.2701,0.5287
CTP + water,0.2726,0.5304
CTP + water,0.274,0.5316
CTP + water,0.2762,0.5333
CTP + water,0.2777,0.5348
CTP + water,0.2792,0.5376
CTP + water,0.2814,0.5399
CTP + water,0.284,0.5404
CTP + water,0.2844,0.5407
CTP + water,0.2868,0.5411
CTP + water,0.2913,0.5423
CTP + water,0.2917,0.5426
CTP + water,0.2923,0.5433
CTP + water,0.2947,0.5455
CTP + water,0.2981,0.5478
CTP + water,0.3,0.5501
CTP + water,0.3001,0.5503
CTP + water,0.3013,0.5516
CTP + water,0.3035,0.5562
CTP + water,0.3052,0.5584
CTP + water,0.3062,0.5593
CTP + water,0.3072,0.5603
CTP + water,0.3078,0.5609
CTP + water,0.3113,0.5647
CTP + water,0.3168,0.5753
CTP + water,0.3202,0.577
CTP + water,0.3215,0.5776
CTP + water,0.325,0.5788
CTP + water,0.3255,0.5789
CTP + water,0.329,0.5814
CTP + water,0.3299,0.5825
CTP + water,0.336,0.5856
CTP + water,0.3375,0.587
CTP + water,0.3433,0.5904
CTP + water,0.3476,0.593
CTP + water,0.3492,0.5937
CTP + water,0.3508,0.5963
CTP + water,0.3545,0.5983
CTP + water,0.3566,0.5995
CTP + water,0.3608,0.6024
CTP + water,0.3641,0.6075
CTP + water,0.3669,0.609
CTP + water,0.3674,0.6096
CTP + water,0.369,0.6118
CTP + water,0.3702,0.613
CTP + water,0.3707,0.614
CTP + water,0.3735,0.6156
CTP + water,0.3754,0.6186
CTP + water,0.3783,0.6215
CTP + water,0.3818,0.6236
CTP + water,0.3846,0.6264
CTP + water,0.3868,0.6282
CTP + water,0.3902,0.6321
CTP + water,0.3932,0.6338
CTP + water,0.3939,0.6355
CTP + water,0.3974,0.642
CTP + water,0.4007,0.6469
CTP + water,0.4037,0.6503
CTP + water,0.4061,0.6531
CTP + water,0.4097,0.6576
CTP + water,0.4107,0.6582
CTP + water,0.4149,0.6587
CTP + water,0.416,0.6592
CTP + water,0.419,0.6641
CTP + water,0.4206,0.665
CTP + water,0.4224,0.6684
CTP + water,0.4231,0.6701
CTP + water,0.4249,0.6706
CTP + water,0.4299,0.6721
CTP + water,0.4324,0.6776
CTP + water,0.4343,0.6793
CTP + water,0.4376,0.6833
CTP + water,0.4396,0.6868
CTP + water,0.4459,0.6892
CTP + water,0.4472,0.6895
CTP + water,0.4532,0.6965
CTP + water,0.4543,0.697
CTP + water,0.4563,0.6976
CTP + water,0.4613,0.6983
CTP + water,0.4658,0.6988
CTP + water,0.468,0.7011
CTP + water,0.4701,0.7032
CTP + water,0.4735,0.7051
CTP + water,0.4746,0.7056
CTP + water,0.4752,0.7059
CTP + water,0.4795,0.7095
CTP + water,0.4827,0.7121
CTP + water,0.4852,0.7168
CTP + water,0.4864,0.7182
CTP + water,0.4896,0.7212
CTP + water,0.4928,0.7221
CTP + water,0.4971,0.7239
CTP + water,0.4997,0.7252
CTP + water,0.5015,0.7258
CTP + water,0.5036,0.727
CTP + water,0.504,0.7272
CTP + water,0.5051,0.728
CTP + water,0.5113,0.729
CTP + water,0.5126,0.7309
CTP + water,0.5156,0.7336
CTP + water,0.5183,0.7357
CTP + water,0.5231,0.7391
CTP + water,0.5252,0.7403
CTP + water,0.5261,0.7416
CTP + water,0.5311,0.7469
CTP + water,0.5317,0.7478
CTP + water,0.5324,0.7484
CTP + water,0.5377,0.7499
CTP + water,0.5404,0.7527
CTP + water,0.5435,0.7539
CTP + water,0.5488,0.7563
CTP + water,0.5494,0.7567
CTP + water,0.5521,0.7582
CTP + water,0.5545,0.7621
CTP + water,0.5554,0.7632
CTP + water,0.5598,0.7648
CTP + water,0.5611,0.766
CTP + water,0.5615,0.7663
CTP + water,0.5657,0.768
CTP + water,0.5688,0.7696
CTP + water,0.5697,0.7699
CTP + water,0.5724,0.7712
CTP + water,0.5746,0.7739
CTP + water,0.5751,0.7741
CTP + water,0.5766,0.7746
CTP + water,0.5853,0.7777
CTP + water,0.5879,0.7789
CTP + water,0.5899,0.7798
CTP + water,0.5916,0.7808
CTP + water,0.5961,0.7868
CTP + water,0.5979,0.7877
CTP + water,0.6015,0.7921
CTP + water,0.6015,0.7921
CTP + water,0.6074,0.7933
CTP + water,0.6078,0.7941
CTP + water,0.6085,0.7944
CTP + water,0.6104,0.795
CTP + water,0.611,0.7965
CTP + water,0.6117,0.7967
CTP + water,0.6191,0.8024
CTP + water,0.6194,0.8029
CTP + water,0.6253,0.8048
CTP + water,0.6276,0.8075
CTP + water,0.6291,0.8096
CTP + water,0.631,0.8103
CTP + water,0.6437,0.8141
CTP + water,0.6453,0.815
CTP + water,0.6453,0.815
CTP + water,0.648,0.8182
CTP + water,0.6498,0.8209
CTP + water,0.6513,0.8225
CTP + water,0.6528,0.8246
CTP + water,0.6589,0.8265
CTP + water,0.659,0.8265
CTP + water,0.6601,0.8271
CTP + water,0.6648,0.8301
CTP + water,0.6648,0.8301
CTP + water,0.6683,0.831
CTP + water,0.6748,0.8353
CTP + water,0.6761,0.8361
CTP + water,0.6777,0.8385
CTP + water,0.6792,0.8418
CTP + water,0.6799,0.8424
CTP + water,0.6805,0.8425
CTP + water,0.6815,0.8435
CTP + water,0.6863,0.8451
CTP + water,0.6868,0.8458
CTP + water,0.6927,0.8473
CTP + water,0.7074,0.8571
CTP + water,0.7074,0.8572
CTP + water,0.7075,0.8572
CTP + water,0.7081,0.8578
CTP + water,0.7092,0.8584
CTP + water,0.7112,0.8592
CTP + water,0.7113,0.8592
CTP + water,0.7142,0.8642
CTP + water,0.7179,0.8666
CTP + water,0.719,0.8666
CTP + water,0.719,0.8667
CTP + water,0.7204,0.8672
CTP + water,0.7209,0.8676
CTP + water,0.7266,0.8733
CTP + water,0.7276,0.8738
CTP + water,0.7315,0.8786
CTP + water,0.7333,0.8791
CTP + water,0.7353,0.88
CTP + water,0.7361,0.8812
CTP + water,0.7368,0.8821
CTP + water,0.7377,0.8824
CTP + water,0.7413,0.8868
CTP + water,0.742,0.8868
CTP + water,0.7435,0.887
CTP + water,0.744,0.8871
CTP + water,0.7478,0.8873
CTP + water,0.7484,0.8875
CTP + water,0.75,0.8878
CTP + water,0.7511,0.889
CTP + water,0.7514,0.8892
CTP + water,0.7555,0.8938
CTP + water,0.7561,0.8945
CTP + water,0.757,0.8947
CTP + water,0.7573,0.8948
CTP + water,0.7588,0.8955
CTP + water,0.7596,0.8959
CTP + water,0.7608,0.8962
CTP + water,0.7649,0.8976
CTP + water,0.7697,0.9025
CTP + water,0.7709,0.9028
CTP + water,0.7751,0.9038
CTP + water,0.7821,0.9048
CTP + water,0.7883,0.9052
CTP + water,0.7889,0.9055
CTP + water,0.7924,0.9067
CTP + water,0.793,0.9074
CTP + water,0.7961,0.9079
CTP + water,0.7974,0.9086
CTP + water,0.8005,0.9094
CTP + water,0.805,0.9108
CTP + water,0.8119,0.9125
CTP + water,0.8157,0.9129
CTP + water,0.819,0.9142
CTP + water,0.8233,0.9156
CTP + water,0.8279,0.9163
CTP + water,0.8329,0.9187
CTP + water,0.8339,0.92
CTP + water,0.8378,0.9221
CTP + water,0.846,0.9243
CTP + water,0.8522,0.9262
CTP + water,0.8552,0.9273
CTP + water,0.8605,0.9296
CTP + water,0.8641,0.9304
CTP + water,0.867,0.9315
CTP + water,0.8699,0.9322
CTP + water,0.8858,0.9335
CTP + water,0.8893,0.9364
CTP + water,0.898,0.9381
CTP + water,0.9135,0.9402
CTP + water,0.9171,0.943
CTP + water,0.9315,0.9489
CTP + water,0.9523,0.9561
CTP + water,0.9538,0.9575
CTP + water,0.9739,0.966
CTP + water,0.9789,0.9712
CTP + water,0.989,0.9852
CTP + water,1.0,1.0
"""))   # results/paper2_F_roc.csv (F1, pooled 10-fold CV)
DICE = pd.read_csv(io.StringIO("""dice_ctp,dice_ctp_water,penumbra_lost_ml
0.0857,0.1051,3.5733
0.0619,0.0617,2.2973
0.0904,0.0886,3.5129
0.297,0.3362,2.5201
0.3359,0.3717,24.0684
0.0879,0.0892,9.0661
0.0842,0.1328,5.5567
0.1863,0.2342,9.5786
0.0055,0.0062,1.056
0.8581,0.8021,38.1219
0.2584,0.2842,21.3706
0.1665,0.312,1.1742
0.2601,0.255,5.1762
0.2241,0.22,14.9144
0.0851,0.1376,5.1296
0.0232,0.0261,1.4367
0.0437,0.0393,1.053
0.1243,0.0657,5.2762
0.3227,0.3353,2.3468
0.0404,0.0528,2.4441
0.048,0.0846,2.1985
0.0896,0.1333,1.1531
0.0197,0.0291,1.4141
0.127,0.1403,1.1275
0.5206,0.5916,19.3543
0.8016,0.7376,87.9284
0.1906,0.1859,1.0701
0.2199,0.2474,19.0954
0.4933,0.4923,6.786
0.1426,0.1515,4.0063
0.2236,0.1878,2.4753
0.2645,0.2293,8.2939
0.1008,0.1468,2.9747
0.4145,0.4783,11.4309
0.3854,0.3468,1.944
0.4645,0.4865,46.3014
0.0658,0.0798,3.0079
0.3633,0.4008,12.5263
0.6966,0.7165,13.5696
0.065,0.0864,1.8017
0.1975,0.187,4.9586
0.3696,0.307,11.8453
0.1918,0.2493,2.2863
0.0695,0.0792,3.5008
0.2557,0.2638,1.5129
0.3306,0.3455,7.2602
0.0438,0.0517,1.9524
0.1163,0.125,6.4331
0.7007,0.7429,51.5774
0.1487,0.1461,3.2118
0.4857,0.4916,17.027
0.3202,0.3166,4.5142
0.0425,0.0403,1.5799
0.5966,0.585,50.0364
0.5855,0.6172,16.9799
0.4873,0.5102,15.0179
0.0449,0.0751,10.0603
0.0377,0.0507,1.2556
0.1845,0.1852,75.5156
0.5375,0.527,30.2562
0.1262,0.1459,5.3723
0.0912,0.0922,2.9366
0.7452,0.6872,45.2515
0.6143,0.6213,23.7001
0.4271,0.4378,25.0579
0.3497,0.3614,25.561
0.7403,0.6389,9.0828
0.047,0.0448,1.3259
0.6279,0.6467,2.3232
0.6137,0.6006,57.682
0.2073,0.2185,2.0271
0.7324,0.7205,56.3083
0.2739,0.2561,10.4889
0.4358,0.3515,30.9022
0.4011,0.4129,71.362
0.2075,0.2649,2.6707
0.1895,0.2245,6.0974
0.0724,0.0734,2.298
0.3085,0.4684,3.805
0.558,0.7007,13.712
0.4287,0.5455,34.7122
0.0005,0.0007,6.2667
0.464,0.4498,9.9994
0.1151,0.1231,3.4504
0.0604,0.1236,6.446
0.1523,0.1452,4.0678
0.4864,0.4477,17.7713
0.4718,0.4134,42.6335
0.2016,0.2364,14.8946
0.1684,0.1656,12.6326
0.3318,0.3644,19.1788
0.3225,0.3255,3.5002
0.1245,0.1198,4.324
0.1584,0.2026,9.5231
0.5105,0.5043,47.3732
0.6315,0.6399,43.7346
0.1599,0.1588,9.7762
0.1132,0.1449,3.052
0.1693,0.173,7.5931
0.9182,0.8333,36.6127
0.1044,0.1126,5.5465
0.2991,0.3168,3.8302
0.1709,0.1738,27.9646
0.0975,0.1129,6.352
0.2091,0.201,4.4107
0.2991,0.3327,3.2485
0.0709,0.0629,2.4373
0.3961,0.4157,14.1614
0.4897,0.4855,27.6546
0.2873,0.2711,10.4412
0.1826,0.1819,5.9866
0.0583,0.0603,3.007
"""))   # results/paper2_F_dice.csv (F1, per-patient Dice)
PATS = rd("fd3_patients.csv"); PATS["lost_pct"] = 100 * PATS.lost_frac
CS = rd("fd2_cases.csv"); ROLE = lambda r: list(CS[CS.role == r].subject_id)
PT0 = rd("fd_patients.csv").set_index("subject_id")


def info(sid):
    r = CS[CS.subject_id == sid]
    if len(r):
        return r.iloc[0]
    p = PT0.loc[sid]; return pd.Series({"im2_nwu_pen_med": p.im2_nwu_pen_med, "pen_cov_ml": p.pen_cov_ml, "lost": p.pen_lost_cov_ml / p.pen_cov_ml,
                                        "mrs90": p.mrs90, "tici": p.tici, "onset_to_imaging_min": p.onset_to_imaging_min, "share": np.nan})


def fate_vals(dd):
    n = dd["ncct"].shape[0]
    return [np.concatenate([dd["nwu"][j][dd["pen"][j] & (dd["final"][j] == f) & np.isfinite(dd["nwu"][j])] for j in range(n)]) for f in (False, True)]


def est_axes(F, x, y, w, h, rows, lim, ticks, xlabel, log=True, ref=1.0, ci_x=None, p_x=None, lab_x=None, fs=5.8, unit="OR (95% CI)", color=WATER):
    """Estimate column: group headers (rows with 'group'), capsule marks, aligned text columns (x positions in inches)."""
    ax = F.ax(x, y, w, h); n = len(rows); tr = ax.get_yaxis_transform()
    for i, r in enumerate(rows):
        yy = n - 1 - i
        if "group" in r:
            F.t(lab_x if lab_x is not None else x - 0.05, y + h * (i + 0.5) / n, r["group"][0].upper() + r["group"][1:], fontsize=fs - 0.6, color=r.get("gc", INK3), fontstyle="italic", ha="right", va="center")
            continue
        sig = r["lo"] > ref or r["hi"] < ref if ref is not None else True
        c = r.get("color", color); eye(ax, yy, r["est"], r["lo"], r["hi"], c, log=log, sig=sig, ms=r.get("ms", 3.6), h=0.62)
        yi = y + h * (i + 0.5) / n
        F.t(lab_x if lab_x is not None else x - 0.05, yi, r["label"], fontsize=fs, ha="right", va="center", color=INK if sig else INK2)
        if ci_x is not None:
            d_ = r.get("d", 2); F.t(ci_x, yi, f"{r['est']:.{d_}f}  ({r['lo']:.{d_}f}–{r['hi']:.{d_}f})", fontsize=fs - 0.2, va="center", color=INK if sig else INK2)
        if p_x is not None and "p" in r:
            F.t(p_x, yi, ptxt(r["p"]).replace("P = ", "").replace("P < ", "<"), fontsize=fs - 0.2, va="center", color=INK if sig else INK2)
    if ci_x is not None:
        F.t(ci_x, y - 0.03, unit, fontsize=fs - 0.6, color=INK3, va="bottom")
    if p_x is not None:
        F.t(p_x, y - 0.03, "P", fontsize=fs - 0.6, color=INK3, fontstyle="italic", va="bottom")
    ax.set_ylim(-0.5, n - 0.5); ax.set_yticks([])
    if log:
        ax.set_xscale("log"); ax.minorticks_off()
    ax.set_xlim(*lim); ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks])
    if ref is not None:
        ax.axvline(ref, color=INK2, lw=0.5, zorder=1, ls=(0, (2, 1.5)))
    ax.set_xlabel(xlabel); spine(ax, left=False)
    return ax


def rgba_layer(e, b, kind):
    rgb = comp(e, b, kind)
    if kind == "dwi":
        x = crop(e["dwi"], b); a = (np.isfinite(x) & (x > 0)).astype(float)
    else:
        a = crop(e["brain"].astype(float), b, 0)
    a = ndi.gaussian_filter(a, 0.5); return np.dstack([rgb, np.clip(a, 0, 1)])


# ================================================================== FIGURE 1
def fig1():
    F = Fig(7.8); sid = ROLE("fig1")[0]; d = case(sid); jm = main_slice(d); e = sl(d, jm); b = brainbox(e); I = info(sid)
    F.head(0.05, 0.06, "a", "", "Five co-registered admission maps, the follow-up infarct and the fate of every penumbral voxel")
    ax = F.ax(0.05, 0.45, 4.05, 2.85); ax.set_xlim(-1.85, 1.95); ax.set_ylim(-0.12, 2.78); ax.set_axis_off()
    layers = [("ct", "Admission NCCT", "density (HU)", None), ("tmax", "CTP · Tmax", "delay; > 6 s = hypoperfused", (TMAXC, Normalize(4, 20), [4, 10, 20], "s")),
              ("rcbf", "CTP · relative CBF", "flow; < 30% = ischaemic core", (CBFC, Normalize(0, 1.2), [0, 0.3, 1.2], "")),
              ("masks", "Core and penumbra", "penumbra = hypoperfused minus core", None), ("nwu", "Net water uptake", "% density loss vs the mirror", (NWU_DIV, NWU_NORM, [-8, 0, 12], "%"))]
    SX, SY, SK, DY = 1.22, 0.6, 38, 0.5; shift = SY * np.tan(np.radians(SK))
    for k, (kind, name, desc, cb) in enumerate(layers):
        ox, oy = 0.04 * k, DY * k; T = Affine2D().scale(SX, SY).skew_deg(SK, 0).translate(ox, oy) + ax.transData
        ax.add_patch(Polygon([(0, 0), (1, 0), (1, 1), (0, 1)], closed=True, transform=T, fc="#FBFBFC", ec=HAIR, lw=0.5, zorder=2 * k))
        im = ax.imshow(rgba_layer(e, b, kind), extent=(0, 1, 0, 1), transform=T, interpolation="bilinear", zorder=2 * k + 1)
        ax.add_patch(Polygon([(0, 0), (1, 0), (1, 1), (0, 1)], closed=True, transform=T, fc="none", ec=INK3, lw=0.4, zorder=2 * k + 1))
        yl = oy + SY * 0.55; xl = ox + shift * 0.55
        ax.plot([-0.12, xl + 0.02], [yl, yl], color=INK3, lw=0.4, ls=(0, (1, 1.2)), zorder=20)
        ax.text(-0.16, yl + 0.06, name, ha="right", va="bottom", fontsize=6.0, fontweight="bold", color=INK, zorder=21)
        ax.text(-0.16, yl + 0.02, desc, ha="right", va="top", fontsize=5.1, color=INK3, zorder=21)
        if cb:
            cax = ax.inset_axes([-1.0, yl - 0.2, 0.84, 0.045], transform=ax.transData); cbo = F.f.colorbar(ScalarMappable(cb[1], cb[0]), cax=cax, orientation="horizontal", ticks=cb[2])
            cbo.outline.set_visible(False); cbo.ax.tick_params(labelsize=4.6, length=1.2, pad=0.8, width=0.3, color=INK3); cbo.ax.set_xticklabels([f"{t:g}{cb[3]}" for t in cb[2]])
        if kind == "masks":
            ax.add_patch(Rectangle((-0.98, yl - 0.22), 0.06, 0.06, fc="#F1E3C6", ec=INK3, lw=0.3)); ax.text(-0.9, yl - 0.19, "penumbra", fontsize=4.8, color=INK2, va="center")
            ax.add_patch(Rectangle((-0.5, yl - 0.22), 0.06, 0.06, fc=CORE, ec="none")); ax.text(-0.42, yl - 0.19, "core", fontsize=4.8, color=INK2, va="center")
    ax.annotate("", xy=(1.95, 1.45), xytext=(1.58, 1.45), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.7, mutation_scale=7))
    # follow-up and fate
    ad = F.ax(4.3, 0.62, 1.12, 1.12); tile(ad, e, b, "dwi"); cont(ad, e["final"], b, INF, 0.8); lab(ad, "Follow-up DWI", fs=5.3); lab(ad, "day 2–9", loc="bl", fs=5.0)
    af = F.ax(5.6, 0.62, 1.5, 1.5); tile(af, e, b, "fate"); lab(af, "Penumbral fate", fs=5.4); scalebar(af, e, b)
    F.t(4.3, 1.82, "final infarct", fontsize=5.4, color=INK2, va="center"); F.line([4.85, 5.02], [1.82, 1.82], color=INF, lw=1.0)
    F.t(4.86, 2.0, "penumbra ∩ final infarct\n→ infarcted; otherwise saved", fontsize=5.0, color=INK3, ha="center", linespacing=1.25)
    F.f.patches.append(FancyArrowPatch(((5.44) / W, 1 - 1.18 / F.h), ((5.58) / W, 1 - 1.18 / F.h), transform=F.f.transFigure, arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.7))
    F.key(5.62, 2.3, [(SAVED, "penumbra saved")]); F.key(5.62, 2.45, [(INF, "penumbra infarcted")]); F.key(5.62, 2.6, [(CORE, "ischaemic core")])
    F.t(4.1, 2.95, "Example: eTICI 3, median penumbral water +6.3%, 32% of penumbra infarcted", fontsize=5.1, color=INK3)

    # b: measurement
    F.head(0.05, 3.35, "b", "", "Net water uptake: each voxel against its mirror")
    mid = float(np.atleast_1d(e["midx"])[0]); hu = e["ncct"]; tis = e["brain"] & ~e["csf"] & (hu >= 15) & (hu <= 60)
    pm = lambda cy, cx: (np.nanmean(np.where(tis, hu, np.nan)[cy - 4:cy + 5, cx - 4:cx + 5]), tis[cy - 4:cy + 5, cx - 4:cx + 5].mean())
    smw = smooth_in(e["nwu"], e["pen"], 2.0); dist = ndi.distance_transform_edt(e["pen"]); best = None
    cand = np.argwhere(e["pen"] & np.isfinite(smw) & (np.abs(smw - 8) < 3) & (dist >= 4)); cand = cand[np.argsort(-dist[tuple(cand.T)])] if len(cand) else cand
    for cy, cx in cand[:600]:
        mx_ = int(round(2 * mid - cx))
        if 6 <= mx_ < hu.shape[1] - 6:
            hi_, fi = pm(cy, cx); hm_, fm_ = pm(cy, mx_)
            if fi >= 0.85 and fm_ >= 0.85 and hm_ > 0 and 4 <= 100 * (1 - hi_ / hm_) <= 12:
                best = (cy, cx, mx_, hi_, hm_); break
    cy, cx, mx_, hu_i, hu_m = best; nwu_v = 100 * (1 - hu_i / hu_m)
    ab = F.ax(0.1, 3.72, 1.62, 1.62); tile(ab, e, b, "ct"); ab.axvline(mid - b[2], color="white", lw=0.5, ls=(0, (3, 2)), alpha=0.8)
    hz = 14
    for xx, c in [(cx, INF), (mx_, WATER)]:
        ab.add_patch(Rectangle((xx - b[2] - hz, cy - b[0] - hz), 2 * hz, 2 * hz, fill=False, ec=c, lw=1.0))
    lab(ab, "fitted midline", loc="bl", fs=4.9)
    for k_, (xx, c, nm, hv, yy) in enumerate([(cx, INF, "ischaemic", hu_i, 3.72), (mx_, WATER, "mirror", hu_m, 4.62)]):
        ai = F.ax(1.95, yy, 0.72, 0.72); zb = (cy - hz, cy + hz + 1, xx - hz, xx + hz + 1); tile(ai, e, zb, "ct")
        ai.add_patch(Rectangle((hz - 4.5, hz - 4.5), 9, 9, fill=False, ec="white", lw=0.8))
        for s_ in ai.spines.values():
            s_.set_visible(True); s_.set_edgecolor(c); s_.set_linewidth(1.3)
        F.t(2.75, yy + 0.08, f"{nm} side", fontsize=5.6, color=c); F.t(2.75, yy + 0.24, f"9 × 9 tissue mean {hv:.1f} HU", fontsize=5.6, color=INK2)
    F.t(0.12, 5.47, f"NWU = 100 × (1 − {hu_i:.1f} / {hu_m:.1f}) = {nwu_v:.1f}%", fontsize=6.0, color=INK)
    F.t(0.12, 5.64, "Only tissue voxels of 15–60 HU enter each mean (CSF excluded); the midline is fitted per slice.", fontsize=5.0, color=INK3)

    # c: through the lesion
    F.head(3.75, 3.35, "c", "", "Penumbral fate on three slices through the lesion")
    oo = slice_order(d)[:3]; zst = np.atleast_1d(d["zooms"]); s0 = int(d["slices"][jm]) if "slices" in d else 0
    areas = []; names = []
    for i, j in enumerate(oo):
        ej = sl(d, j); a_ = F.ax(3.8 + i * 1.12, 3.72, 1.08, 1.08); tile(a_, ej, brainbox(ej), "fate")
        dz = (int(d["slices"][j]) - s0) if "slices" in d else 0
        nm_ = (f"{dz * float(zst[2]):+.0f} mm".replace("-", "−") if zst.size > 2 else f"{dz:+d}") if dz else "index slice"; names.append(nm_); lab(a_, nm_, fs=5.0)
        px = float(zst[0]) * float(zst[1]) / 100
        areas.append([(ej["pen"] & ~ej["final"]).sum() * px, (ej["pen"] & ej["final"]).sum() * px, ej["core"].sum() * px])
    ax = F.ax(3.8, 4.92, 3.32, 0.62); A = np.array(areas)
    for i in range(len(A)):
        left = 0
        for v, c in zip(A[i], [SAVED, INF, CORE]):
            ax.barh(i, v, left=left, height=0.62, color=c, lw=0); left += v
        ax.text(left + 0.4, i, f"{100 * A[i, 1] / max(A[i, 0] + A[i, 1], 1e-9):.0f}% of penumbra infarcted", fontsize=4.9, color=INK2, va="center")
    ax.set_yticks(range(len(A))); ax.set_yticklabels(names, fontsize=5.0); ax.invert_yaxis()
    ax.set_xlabel("area on slice (cm²)", fontsize=5.4); spine(ax, left=False); ax.tick_params(axis="y", length=0); ax.set_xlim(0, A.sum(1).max() * 1.55)

    # d: ridgelines, voxel water by fate within Tmax bands
    F.head(0.05, 5.95, "d", "", "Voxel water in saved and infarcted penumbra, by Tmax band (all 143 patients)")
    S1 = rd("fd3_surface_nwu_tmax.csv"); xe = np.arange(-8, 15, 1.0); xc = (xe[:-1] + xe[1:]) / 2; xs = np.linspace(-7.5, 13.5, 300)
    bands = [(6, 8, "6–8 s"), (8, 10, "8–10 s"), (10, 12, "10–12 s"), (12, 15, "12–15 s"), (15, 19, "15–19 s"), (19, 24, "≥ 19 s")]
    ax = F.ax(0.72, 6.32, 2.2, 1.12); SP = 0.6; nb = len(bands)
    for i, (a_, b_, nm) in enumerate(bands):
        q = S1[(S1.y > a_) & (S1.y < b_)].groupby("xb")[["iw", "w"]].sum().reindex(range(len(xc)), fill_value=0)
        base = (nb - 1 - i) * SP; meds = []
        for v, c, ec, al, z in [((q.w - q.iw).values, SAVED, "#3E9A86", 0.85, 4 * i), (q.iw.values, INF, INF, 0.5, 4 * i + 1)]:
            p = ndi.gaussian_filter1d(v / v.sum(), 0.9); d_ = np.interp(xs, xc, p) / 0.11
            ax.fill_between(xs, base, base + d_, color=c, alpha=al, lw=0, zorder=z); ax.plot(xs, base + d_, color=ec, lw=0.55, zorder=z)
            med = float(np.interp(0.5, np.cumsum(v) / v.sum(), xe[1:])); meds.append(med)
            ax.plot([med, med], [base, base + np.interp(med, xs, d_)], color="#1F5E52" if c == SAVED else "#6E0F25", lw=0.8, zorder=4 * i + 2)
        ax.plot([-7.5, 13.5], [base, base], color=INK3, lw=0.35, zorder=4 * i + 3)
        ax.text(-7.9, base + 0.05, nm, ha="right", va="bottom", fontsize=5.2, color=INK2)
        ax.text(14.0, base + 0.05, f"{100 * q.iw.sum() / q.w.sum():.0f}%      {meds[1] - meds[0]:+.1f}".replace("-", "−"), ha="left", va="bottom", fontsize=5.2, color=INK2)
    ax.set_xlim(-7.5, 13.5); ax.set_ylim(-0.04, (nb - 1) * SP + 1.15); ax.set_yticks([]); spine(ax, left=False)
    ax.set_xlabel("Voxel net water uptake (%)")
    ax.text(-7.9, (nb - 1) * SP + 1.13, "Tmax", ha="right", va="top", fontsize=5.0, color=INK3)
    ax.text(14.0, (nb - 1) * SP + 1.13, "infarcted  Δ median", ha="left", va="top", fontsize=5.0, color=INK3)
    F.key(0.75, 7.68, [(SAVED, "saved penumbra"), (INF, "infarcted penumbra")], dx=0.95, fs=5.0); F.t(2.7, 7.68, "ticks: medians; voxel-weighted", fontsize=5.0, color=INK3, va="center")

    # e: study flow (plain boxes)
    F.head(3.75, 5.95, "e", "", "Study flow")
    def fbox(x, y, w, t):
        F.box(x, y, w, 0.27, boxstyle="square,pad=0", fc="white", ec=INK3, lw=0.5); F.t(x + w / 2, y + 0.135, t, fontsize=5.3, ha="center", va="center", color=INK, linespacing=1.25)
    fbox(3.95, 6.3, 3.1, "ISLES'24 public training set: 149 patients\n(TUM Munich 100, University Hospital Zurich 49)")
    fbox(3.95, 6.78, 3.1, "Penumbra and net water uptake measured: 143 patients\n(32.3 million penumbral voxels; voxel-level analyses)")
    n_m, n_t, n_b = int(PATS.mrs90.notna().sum()), int(PATS.tici.isin(["2c", "3"]).sum()), int((PATS.tici.isin(["2c", "3"]) & PATS.mrs90.notna()).sum())
    fbox(3.95, 7.2, 1.5, f"3-month mRS recorded\n{n_m} patients")
    fbox(5.55, 7.2, 1.5, f"eTICI 2c–3 (Munich only)\n{n_t} patients; {n_b} with mRS")
    for (x0, y0, x1, y1) in [(5.5, 6.57, 5.5, 6.78), (4.7, 7.05, 4.7, 7.2), (6.3, 7.05, 6.3, 7.2)]:
        F.f.patches.append(FancyArrowPatch((x0 / W, 1 - y0 / F.h), (x1 / W, 1 - y1 / F.h), transform=F.f.transFigure, arrowstyle="-|>", mutation_scale=5, color=INK3, lw=0.5))
    F.save("Figure1_imaging_pipeline")


def info_col(F, x, y, title, color, items, dx=0.52, dy=0.3):
    F.t(x, y, title, fontsize=6.6, fontweight="bold", color=color)
    for j, (kk, vv) in enumerate(items):
        xx, yy = x + (j % 2) * dx, y + 0.2 + (j // 2) * dy
        F.t(xx, yy, kk, fontsize=5.0, color=INK3); F.t(xx, yy + 0.1, vv, fontsize=7.0, fontweight="bold")


def spec_curve(F, x, y, w, h_top, h_mat, specs, rows, groups, lim, ticks, ylabel, primary=0, color=WATER, ref=1.0):
    """Specification curve: estimates sorted (top), which choices define each specification (matrix below)."""
    o = sorted(range(len(specs)), key=lambda i: specs[i]["est"]); n = len(o)
    at = F.ax(x, y, w, h_top); spine(at, bottom=False, grid="y")
    pe_ = specs[primary]; at.axhspan(pe_["lo"], pe_["hi"], color=INF, alpha=0.07, lw=0, zorder=0)
    for k, i in enumerate(o):
        s_ = specs[i]; sig = s_["lo"] > ref or s_["hi"] < ref; c = INF if i == primary else color
        eye(at, k, s_["est"], s_["lo"], s_["hi"], c, log=True, horizontal=False, sig=sig, h=0.72, ms=4.0 if i == primary else 3.4)
    at.axhline(ref, color=INK2, lw=0.5, ls=(0, (2, 1.5)))
    at.set_yscale("log"); at.minorticks_off(); at.set_ylim(*lim); at.set_yticks(ticks); at.set_yticklabels([f"{t:g}" for t in ticks]); at.set_xlim(-0.6, n - 0.4); at.set_xticks([])
    at.set_ylabel(ylabel, fontsize=5.8)
    am = F.ax(x, y + h_top + 0.06, w, h_mat); am.set_xlim(-0.6, n - 0.4); am.set_ylim(len(rows) - 0.5, -0.5); am.set_axis_off()
    for r in range(len(rows)):
        if r % 2 == 0:
            am.add_patch(Rectangle((-0.6, r - 0.5), n + 0.2, 1, color=PAPER, lw=0, zorder=0))
        F.t(x - 0.05, y + h_top + 0.06 + h_mat * (r + 0.5) / len(rows), rows[r], fontsize=5.1, color=INK2, ha="right", va="center")
    for k, i in enumerate(o):
        rr = specs[i]["rows"]; c = INF if i == primary else color
        am.plot([k] * len(rr), rr, color=c, lw=0.6, zorder=1)
        am.scatter([k] * len(rr), rr, s=11, color=c, zorder=2, lw=0)
        am.scatter(k, -0.5, s=0)
    for g, (r0, r1) in groups.items():
        yy = y + h_top + 0.06 + h_mat * ((r0 + r1 + 1) / 2) / len(rows)
        F.t(x - 1.85, yy, g[0].upper() + g[1:], fontsize=5.0, color=INK3, fontstyle="italic", va="center")
        F.line([x - 1.88, x - 1.88], [y + h_top + 0.06 + h_mat * r0 / len(rows) + 0.02, y + h_top + 0.06 + h_mat * (r1 + 1) / len(rows) - 0.02], color=HAIR, lw=0.6)
    return at


# ================================================================== shared: CT rows and plain fact columns
CS4 = rd("fd4_cases.csv")
HEADS = {"ctn": "NCCT (window 12–58 HU)", "nwu": "Net water uptake", "fate": "Penumbral fate", "dwi": "Follow-up DWI"}
TAGS = {"ctn": "NCCT", "nwu": "water", "fate": "fate", "dwi": "DWI"}


def draw(ax, e, b, kind):
    if kind == "ctn":
        tile(ax, e, b, "ctn")
    elif kind == "nwu":
        tile(ax, e, b, "nwu", outline="white")
    elif kind == "dwi":
        tile(ax, e, b, "dwi"); cont(ax, e["final"], b, INF, 0.7)
    else:
        tile(ax, e, b, kind)


def case_row(F, sid, x0, y, tw, kinds=("ctn", "nwu", "fate", "dwi"), heads=True, gap=0.04):
    dd = case(sid); jm = main_slice(dd); e = sl(dd, jm); b = lesionbox(e)
    for k, kind in enumerate(kinds):
        ax = F.ax(x0 + k * (tw + gap), y, tw, tw); draw(ax, e, b, kind)
        if heads:
            F.t(x0 + k * (tw + gap), y - 0.04, HEADS[kind], fontsize=5.4, color=INK2, va="bottom")
        if k == 0:
            scalebar(ax, e, b)
    return info(sid)


def facts(F, x, y, title, lines, color=INK):
    F.t(x, y, title, fontsize=6.0, color=color)
    for j, t in enumerate(lines):
        F.t(x, y + 0.2 + j * 0.155, t, fontsize=5.4, color=INK2)


def tic(v):
    return str(v) if isinstance(v, str) or pd.notna(v) else "not graded"


def legend_row(F, y, extra=None):
    F.cbar(NWU_DIV, NWU_NORM, 0.15, y, 1.0, 0.05, "Net water uptake (%)", [-8, 0, 6, 12])
    F.line([1.6, 1.75], [y + 0.02, y + 0.02], color="white", lw=0.75, path_effects=[pe.withStroke(linewidth=1.9, foreground="black")]); F.t(1.8, y + 0.02, "final infarct (follow-up DWI)", fontsize=5.2, color=INK2, va="center")
    F.key(3.25, y + 0.02, [(SAVED, "penumbra saved"), (INF, "penumbra infarcted"), (CORE, "core")], dx=0.85, fs=5.2)
    if extra:
        F.t(5.95, y + 0.02, extra, fontsize=5.0, color=INK3, va="center")


# ================================================================== FIGURE 2
def fig2():
    F = Fig(9.6)
    G = CS4[CS4.role == "gal"].sort_values("im2_nwu_pen_med")
    F.head(0.05, 0.06, "a", "", "Six patients in whom ≥ 10% of the penumbra infarcted, ordered by median penumbral water (fixed selection rule)")
    tw, gp, x0, y0 = 1.0, 0.04, 0.5, 0.66
    for r, t in enumerate(["NCCT, window 12–58 HU", "Net water uptake", "Penumbral fate"]):
        F.t(0.33, y0 + r * (tw + gp) + tw / 2, t, fontsize=5.4, color=INK2, rotation=90, ha="center", va="center")
    F.t(0.33, 3.98, "Voxel water", fontsize=5.4, color=INK2, rotation=90, ha="center", va="center")
    for k, (_, I) in enumerate(G.iterrows()):
        dd = case(I.subject_id); jm = main_slice(dd); e = sl(dd, jm); b = lesionbox(e); xx = x0 + k * (tw + gp)
        F.t(xx, 0.41, f"NWU {I.im2_nwu_pen_med:+.1f}%", fontsize=5.6, color=INK)
        F.t(xx, 0.53, f"{100 * I.lost:.0f}% infarcted · eTICI {tic(I.tici)}", fontsize=4.9, color=INK3)
        for r, kind in enumerate(["ctn", "nwu", "fate"]):
            ax = F.ax(xx, y0 + r * (tw + gp), tw, tw); draw(ax, e, b, kind)
            if k == 0 and r == 0:
                scalebar(ax, e, b)
        sv, iv = fate_vals(dd); ax = F.ax(xx + 0.03, 3.8, tw - 0.06, 0.36)
        split_density(ax, sv, iv, (-15, 25), SAVED, INF)
        ax.set_xlim(-15, 25); ax.set_ylim(-1.1, 1.1); ax.set_yticks([]); spine(ax, left=False); ax.set_xticks([-10, 0, 10, 20]); ax.tick_params(labelsize=4.7)
        ax.axvline(0, color=HAIR, lw=0.4, zorder=0)
    F.t(x0 + 3 * (tw + gp) - gp / 2, 4.33, "voxel net water uptake (%), saved penumbra above the line and infarcted below; tick = median", fontsize=5.1, color=INK2, ha="center")
    legend_row(F, 4.58)

    yb = 4.95
    F.head(0.05, yb, "b", "", "Observed infarction by voxel water and Tmax, all 143 patients")
    S1 = rd("fd3_surface_nwu_tmax.csv"); xe = np.arange(-8, 15, 1.0); ye = np.r_[np.arange(6, 20, 1.0), 24]; Z, IW, Wt = surface_grid(S1, xe, ye)
    ax = F.ax(0.5, yb + 0.78, 2.7, 1.6); landscape(ax, Z, xe, ye, np.arange(6, 31, 2), [10, 15, 20, 25])
    xc_, yc_ = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2; ld = ndi.gaussian_filter(np.log10(np.maximum(Wt, 1.0)), 0.9)
    ax.contour(xc_, yc_, ld, levels=np.percentile(ld[Wt > 0], [50, 80]), colors=[INK], linewidths=0.45, linestyles=[(0, (1, 1.3))], alpha=0.75)
    ax.set_xlabel("Voxel net water uptake (%)"); ax.set_ylabel("Tmax (s)"); ax.set_xticks([-8, -4, 0, 4, 8, 12]); ax.set_yticks([6, 10, 14, 18, 22]); ax.set_xlim(-7.5, 13.5); ax.set_ylim(6.5, 21.5)
    FC = rd("fd3_curve_fine.csv"); s = FC[(FC.group == "all") & FC.x.between(-7, 13)].sort_values("x")
    at = F.ax(0.5, yb + 0.38, 2.7, 0.32); fan(at, s.x, s.pct, s.lo, s.hi, INF, lw=1.0)
    at.set_xlim(-7.5, 13.5); at.set_ylim(5, 20); at.set_yticks([10, 20]); at.set_xticks([]); spine(at, bottom=False); at.set_ylabel("%", fontsize=5.0, labelpad=1)
    at.text(-7.3, 19.5, "all Tmax, with 50/80/95% bands", fontsize=5.0, color=INK2, va="top")
    ar = F.ax(3.27, yb + 0.78, 0.4, 1.6); yc = (ye[:-1] + ye[1:]) / 2; rr = 100 * IW.sum(1) / Wt.sum(1)
    ar.fill_betweenx(yc, 0, rr, color=INF, alpha=0.15, lw=0); ar.plot(rr, yc, color=INF, lw=1.0); ar.set_ylim(6.5, 21.5); ar.set_xlim(0, 25); ar.set_xticks([0, 20]); ar.set_yticks([])
    spine(ar, left=False); ar.set_xlabel("all water", fontsize=5.0, labelpad=1)
    F.cbar(RISK, Normalize(6, 30), 3.85, yb + 0.9, 0.06, 1.35, "% of penumbra infarcted", [10, 20, 30], orient="vertical")
    F.t(0.5, yb + 2.67, "dotted lines enclose the densest 50% and 20% of voxel bins", fontsize=4.9, color=INK3)

    F.head(4.45, yb, "c", "", "Within each patient, higher-water fifths of the penumbra infarct more")
    WP = rd("fd_within_patient.csv"); ax = F.ax(4.88, yb + 0.55, 0.62, 1.83); spine(ax, grid="y")
    ax.plot(WP.quintile, WP.pct, color=INK3, lw=0.6, zorder=1)
    for i_, r in WP.iterrows():
        eye(ax, r.quintile, r.pct, r.lo, r.hi, WATER_SEQ(0.35 + 0.15 * i_), log=False, horizontal=False, h=0.78, ms=3.6)
    ax.set_yticks([0, 5, 10, 15, 20]); ax.set_xlim(0.4, 5.6); ax.set_ylim(0, 22); ax.set_xticks(range(1, 6)); ax.set_xticklabels(["Q1", "", "Q3", "", "Q5"])
    ax.set_ylabel("% infarcted, mean of patients"); ax.set_xlabel("water fifth")
    PW = rd("fd3_wp_patient.csv").pivot(index="subject_id", columns="q", values="pct").dropna(); f = lambda v: np.sqrt(np.clip(np.asarray(v, float), 0, None))
    ax = F.ax(5.9, yb + 0.55, 1.2, 1.83); spine(ax, grid="y"); dl = PW[4] - PW[0]
    for sid_, r in PW.iterrows():
        dv = r[4] - r[0]; c = INF if dv > 1 else WATER if dv < -1 else INK3
        ax.plot(range(1, 6), f(r.values), color=c, lw=0.35, alpha=0.2, zorder=1)
    q25, q50, q75 = [PW.quantile(q) for q in (0.25, 0.5, 0.75)]
    ax.fill_between(range(1, 6), f(q25), f(q75), color=INK, alpha=0.12, lw=0, zorder=2); ax.plot(range(1, 6), f(q50), color=INK, lw=1.3, zorder=3)
    tk = [0, 1, 5, 10, 25, 50, 100]; ax.set_yticks(f(tk)); ax.set_yticklabels([str(t) for t in tk]); ax.set_ylim(0, 10); ax.set_xlim(0.8, 5.2)
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(["Q1", "", "Q3", "", "Q5"]); ax.set_xlabel("water fifth"); ax.set_ylabel("% infarcted (square-root scale)")
    up, dn = int((dl > 1).sum()), int((dl < -1).sum()); n = len(PW)
    F.t(5.9, yb + 0.3, f"One line per patient (n = {n}); red: Q5 > Q1 by > 1 point ({up}),", fontsize=4.9, color=INK2)
    F.t(5.9, yb + 0.41, f"blue: lower ({dn}); black: median and IQR", fontsize=4.9, color=INK2)

    yd = 7.62
    F.head(0.05, yd, "d", "", "Cross-validated prediction of penumbral infarction: CT perfusion with and without NCCT water")
    a_, b_ = ROC[ROC.model == "CTP"], ROC[ROC.model == "CTP + water"]; ax = F.ax(0.5, yd + 0.42, 1.25, 1.25); spine(ax, grid="both")
    fx = np.linspace(0, 1, 500); ta, tb = np.interp(fx, a_.fpr, a_.tpr), np.interp(fx, b_.fpr, b_.tpr)
    ax.plot([0, 1], [0, 1], color=INK3, lw=0.5, ls=(0, (2, 2)))
    ax.fill_between(fx, ta, tb, where=tb >= ta, color=WATER, alpha=0.3, lw=0, interpolate=True)
    ax.plot(a_.fpr, a_.tpr, color=INK3, lw=0.9); ax.plot(b_.fpr, b_.tpr, color=WATER, lw=1.0)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1]); ax.set_xlabel("1 − specificity"); ax.set_ylabel("sensitivity")
    ax.text(0.04, 0.96, "CTP + water: AUC 0.662", color=WATER, fontsize=5.0, va="top"); ax.text(0.04, 0.86, "CTP alone: AUC 0.645", color=INK2, fontsize=5.0, va="top")
    ai = ax.inset_axes([0.52, 0.1, 0.44, 0.3]); ai.fill_between(fx, 0, 100 * (tb - ta), color=WATER, alpha=0.35, lw=0); ai.plot(fx, 100 * (tb - ta), color=WATER, lw=0.6)
    ai.axhline(0, color=INK3, lw=0.4); ai.set_xlim(0, 1); ai.set_xticks([]); ai.tick_params(labelsize=4.2, length=1, pad=0.8); ai.set_yticks([0, 2, 4])
    ai.set_title("sensitivity gain (points)", fontsize=4.4, color=INK2, pad=1.5); [ai.spines[k_].set_visible(False) for k_ in ("top", "right")]; ai.patch.set_alpha(0.85)
    rows = [{"group": "10-fold cross-validation by patient (n = 143)"},
            {"label": "Over Tmax and rCBF", "est": 0.01696, "lo": 0.00970, "hi": 0.02514, "d": 3},                 # paper2_novelty_F.csv F1
            {"label": "Over all four perfusion maps", "est": 0.00876, "lo": 0.00320, "hi": 0.01500, "d": 3},       # paper2_expansion_K1.csv K1a
            {"group": "Trained in one centre, tested in the other"},
            {"label": "Munich → Zurich (n = 45)", "est": 0.01290, "lo": 0.00116, "hi": 0.02580, "d": 3},          # F2
            {"label": "Zurich → Munich (n = 98)", "est": 0.00732, "lo": -0.00125, "hi": 0.01816, "d": 3}]
    est_axes(F, 3.95, yd + 0.5, 0.95, 1.12, rows, (-0.006, 0.03), [0, 0.01, 0.02, 0.03], "Δ AUC with water", log=False, ref=0, ci_x=5.0, lab_x=3.9, unit="Δ AUC (95% CI)", fs=5.5)
    ax = F.ax(6.08, yd + 0.42, 1.02, 1.02); spine(ax, grid="both"); up_ = DICE.dice_ctp_water > DICE.dice_ctp
    ax.plot([0, 1], [0, 1], color=INK3, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.scatter(DICE.dice_ctp, DICE.dice_ctp_water, s=2 + 2.2 * np.sqrt(DICE.penumbra_lost_ml), color=np.where(up_, WATER, "#A9AEB8"), alpha=0.85, edgecolors="white", linewidths=0.3, zorder=3)
    ax.set_xlim(0, 0.95); ax.set_ylim(0, 0.95); ax.set_xticks([0, 0.4, 0.8]); ax.set_yticks([0, 0.4, 0.8]); ax.set_xlabel("Dice, CTP alone"); ax.set_ylabel("Dice, CTP + water")
    ax.text(0.03, 0.93, f"better with water: {int(up_.sum())} of {len(DICE)}", fontsize=4.9, color=WATER, va="top")
    ax.text(0.03, 0.83, "median 0.208 → 0.235", fontsize=4.9, color=INK2, va="top"); ax.text(0.93, 0.03, "area: penumbra lost", fontsize=4.6, color=INK3, ha="right")
    F.save("Figure2_water_marks_dying_penumbra")


# ================================================================== FIGURE 3
def fig3():
    F = Fig(8.2)
    F.head(0.05, 0.06, "a", "", "Two reperfused patients with low and high water-laden penumbra: admission CT, tissue fate and 3-month outcome")
    for r, (role, ttl) in enumerate([("fig3_low", "Patient A: low water-laden share"), ("fig3_high", "Patient B: high water-laden share")]):
        y = 0.5 + r * 1.18; I = case_row(F, ROLE(role)[0], 0.1, y, 1.1, heads=(r == 0))
        facts(F, 4.82, y + 0.05, ttl, [f"Water-laden share: {100 * I.share:.0f}% of penumbra", f"Median penumbral NWU: {I.im2_nwu_pen_med:+.1f}%",
                                       f"Penumbra {I.pen_cov_ml:.0f} mL; {100 * I.lost:.0f}% infarcted", f"Reperfusion: eTICI {tic(I.tici)}", f"3-month mRS: {int(I.mrs90)}"])
    legend_row(F, 2.93, "water-laden = voxel NWU ≥ 4%")
    F.oy = 1.0

    F.head(0.05, 2.3, "b", "", "3-month mRS by thirds of the water-laden share (eTICI 2c–3, n = 86)")
    T = [("Low", "18–38%", 29, [41.38, 20.69, 6.90, 10.34, 10.34, 3.45, 6.90]), ("Middle", "39–49%", 28, [14.29, 28.57, 7.14, 14.29, 21.43, 3.57, 10.71]),
         ("High", "50–73%", 29, [0.0, 27.59, 17.24, 10.34, 13.79, 3.45, 27.59])]        # paper2_figure_data/fig1C_mrs_by_tertile.csv
    ax = F.ax(1.0, 2.9, 3.2, 1.45); H_ = 0.44; ys = [2, 1, 0]; cums = []
    for i, (lb, rg, n_, m) in enumerate(T):
        y = ys[i]; c0 = np.r_[0, np.cumsum(m)]; cums.append(c0)
        for k, w in enumerate(m):
            if w > 0:
                ax.add_patch(Rectangle((c0[k] + 0.3, y - H_ / 2), max(w - 0.6, 0.1), H_, fc=MRS7[k], ec="none"))
            if w >= 7:
                ax.text(c0[k] + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=5.2, color="white" if k in (0, 1, 5, 6) else INK)
        ax.text(-2, y + 0.04, f"{lb} third", ha="right", va="bottom", fontsize=5.8, color=INK)
        ax.text(-2, y + 0.0, f"{rg}, n = {n_}", ha="right", va="top", fontsize=4.9, color=INK3)
    for (ya, ca), (yb_, cb_) in zip(zip(ys[:-1], cums[:-1]), zip(ys[1:], cums[1:])):
        for k in range(7):
            x0a, x1a, x0b, x1b = ca[k] + 0.3, ca[k + 1] - 0.3, cb_[k] + 0.3, cb_[k + 1] - 0.3
            if x1a <= x0a or x1b <= x0b:
                continue
            y0, y1 = ya - H_ / 2, yb_ + H_ / 2; ym = (y0 + y1) / 2
            verts = [(x0a, y0), (x0a, ym), (x0b, ym), (x0b, y1), (x1b, y1), (x1b, ym), (x1a, ym), (x1a, y0), (x0a, y0)]
            codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
            ax.add_patch(PathPatch(Path(verts, codes), fc=MRS7[k], ec="none", alpha=0.2))
    for k in range(7):
        ax.text((k + 0.5) * 100 / 7, 2.6, str(k), ha="center", va="center", fontsize=5.4, color=INK)
        ax.add_patch(Rectangle((k * 100 / 7 + 1.5, 2.43), 100 / 7 - 3, 0.06, fc=MRS7[k], ec="none", clip_on=False))
    ax.text(-2, 2.6, "mRS", ha="right", va="center", fontsize=5.4, color=INK2)
    ax.set_xlim(0, 100); ax.set_ylim(-0.35, 2.75); ax.set_yticks([]); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0", "25", "50", "75", "100%"]); spine(ax, left=False)
    ax.set_xlabel("patients (%)")

    F.head(4.55, 2.3, "c", "", "Water-laden share by 3-month mRS, each reperfused patient")
    B = PATS[PATS.tici.isin(["2c", "3"]) & PATS.mrs90.notna()].copy(); ax = F.ax(4.95, 2.75, 2.15, 1.55); spine(ax, grid="y")
    ys_ = np.linspace(10, 82, 220)
    for m in range(7):
        q = B[B.mrs90 == m]; v = 100 * q.share.values
        if not len(v):
            continue
        if len(v) >= 5:
            k = gaussian_kde(v, bw_method=0.55)(ys_); k = k / k.max() * 0.36
            ax.fill_betweenx(ys_, m - 0.04 - k, m - 0.04, color=MRS7[m], alpha=0.75, lw=0, zorder=2); ax.plot(m - 0.04 - k, ys_, color=INK3, lw=0.35, zorder=2)
        q1, md, q3 = np.percentile(v, [25, 50, 75]); ax.plot([m - 0.04, m - 0.04], [q1, q3], color=INK, lw=1.1, zorder=4, solid_capstyle="butt")
        ax.plot(m - 0.04, md, "o", ms=2.8, mfc="white", mec=INK, mew=0.7, zorder=5)
        xj = m + 0.1 + rs.uniform(0, 0.24, len(v))
        ax.scatter(xj, v, s=7, c=q.lost_pct.values.clip(0, 60), cmap=RISK, vmin=0, vmax=60, edgecolors=INK3, linewidths=0.25, zorder=3)
        ax.text(m, 81, f"{len(v)}", ha="center", va="top", fontsize=4.8, color=INK3)
    ax.set_xticks(range(7)); ax.set_xlim(-0.6, 6.6); ax.set_ylim(10, 83); ax.set_xlabel("3-month mRS"); ax.set_ylabel("water-laden share (%)")
    F.cbar(RISK, Normalize(0, 60), 5.1, 4.62, 0.9, 0.05, "dots: % of penumbra infarcted", [0, 30, 60]); F.t(6.15, 4.64, "white dot, bar: median, IQR; top: n", fontsize=4.8, color=INK3, va="center")

    F.head(0.05, 4.95, "d", "", "Penumbral water and a worse 3-month mRS (ordinal logistic models)")
    rows = [{"label": "Per +2% water, adjusted for core and penumbra", "est": 1.3285, "lo": 1.0823, "hi": 1.6307, "p": 0.0066},       # I2-rob
            {"label": "Per +2% water, eTICI 2c–3", "est": 1.6562, "lo": 1.3019, "hi": 2.1068, "p": 4.0e-5},
            {"label": "Water ≥ 4% vs < 4%", "est": 2.2458, "lo": 1.0369, "hi": 4.8640, "p": 0.040},
            {"label": "Per +10% water-laden share, eTICI 2c–3", "est": 2.3738, "lo": 1.5583, "hi": 3.6161, "p": 5.7e-5}]   # N1
    est_axes(F, 2.45, 5.45, 0.95, 1.2, rows, (0.8, 5.5), [1, 2, 4], "common OR, log scale", ci_x=3.5, p_x=4.2, lab_x=2.38, color=WATER_SEQ(0.85))

    F.head(4.55, 4.95, "e", "", "Mediation through penumbral infarction (eTICI 2c–3)")
    ax = F.ax(4.6, 5.35, 2.5, 1.2); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.set_axis_off()
    for (x, y, t, c) in [(17, 10, "Water-laden share\n(per +10%)", WATER), (50, 40, "Penumbral\ninfarction", INF), (83, 10, "3-month mRS\n(ordinal)", INK2)]:
        ax.add_patch(FancyBboxPatch((x - 15, y - 6), 30, 12, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=c, lw=0.8, mutation_aspect=0.5))
        ax.text(x, y, t, ha="center", va="center", fontsize=5.3, color=INK, linespacing=1.15)
    ax.add_patch(FancyArrowPatch((24, 16.5), (40, 33.5), arrowstyle="-|>", mutation_scale=6, color=INF, lw=0.8))
    ax.add_patch(FancyArrowPatch((60, 33.5), (76, 16.5), arrowstyle="-|>", mutation_scale=6, color=INF, lw=0.8))
    ax.add_patch(FancyArrowPatch((32.5, 10), (67.5, 10), arrowstyle="-|>", mutation_scale=6, color=INK3, lw=0.6, ls=(0, (3, 2))))
    ax.text(50, 12.5, "direct", ha="center", fontsize=5.0, color=INK3); ax.text(50, 4.5, "OR 1.31 (0.89–2.15)", ha="center", fontsize=5.0, color=INK2)       # H5
    ax.text(30, 30, "indirect", ha="right", fontsize=5.0, color=INF)
    F.t(4.65, 6.62, "Total effect: OR 1.55 (1.05–2.64) per +10% share", fontsize=5.3, color=INK2)
    F.t(4.65, 6.78, "Proportion mediated: 39% (95% CI 10% to > 100%), P = 0.002", fontsize=5.3, color=INK2)
    F.save("Figure3_water_and_disability")


# ================================================================== FIGURE 4
def fig4():
    F = Fig(7.9)
    F.head(0.05, 0.06, "a", "", "Two patients imaged 1–3 h after onset, with low and high penumbral water")
    for r, (role, ttl) in enumerate([("fig4_low", "Patient C: low penumbral water"), ("fig4_high", "Patient D: high penumbral water")]):
        y = 0.5 + r * 1.18; I = case_row(F, ROLE(role)[0], 0.1, y, 1.1, heads=(r == 0))
        facts(F, 4.82, y + 0.05, ttl, [f"Onset to CT: {I.onset_to_imaging_min / 60:.1f} h", f"Median penumbral NWU: {I.im2_nwu_pen_med:+.1f}%",
                                       f"Penumbra {I.pen_cov_ml:.0f} mL; {100 * I.lost:.0f}% infarcted", f"Reperfusion: eTICI {tic(I.tici)}",
                                       f"3-month mRS: {int(I.mrs90)}" if pd.notna(I.mrs90) else "3-month mRS: not recorded"])
    legend_row(F, 2.93)
    F.oy = 1.05

    F.head(0.05, 2.3, "b", "", "Penumbral water against time from onset (n = 67 with known onset)")
    P4 = PATS.dropna(subset=["onset_to_imaging_min"]); P4 = P4[P4.im2_nwu_pen_med.between(-12, 15)]; x = np.log10(P4.onset_to_imaging_min / 60); yv = P4.im2_nwu_pen_med
    ax = F.ax(0.55, 3.15, 2.85, 2.95); spine(ax, grid="both")
    gx, gy = np.meshgrid(np.linspace(-0.4, 1.4, 120), np.linspace(-13, 14, 120)); kd = gaussian_kde(np.vstack([x, yv]))(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.contour(gx, gy, kd, levels=np.linspace(kd.max() * 0.15, kd.max() * 0.9, 5), colors=[HAIR], linewidths=0.5)
    ax.axhline(4, color=INK3, lw=0.45, ls=(0, (2, 1.5))); ax.text(-0.38, 4.4, "water-laden threshold, 4%", fontsize=4.9, color=INK3, ha="left")
    ax.scatter(x, yv, s=5 + P4.pen_cov_ml / 7, c=P4.lost_pct.clip(0, 60), cmap=RISK, vmin=0, vmax=60, edgecolors=INK2, linewidths=0.3, zorder=3)
    tk = [0.5, 1, 2, 4, 8, 16]; ax.set_xticks(np.log10(tk)); ax.set_xticklabels([f"{t:g}" for t in tk]); ax.set_xlim(-0.4, 1.4); ax.set_ylim(-13, 14)
    ax.set_xlabel("onset to CT (h, log scale)"); ax.set_ylabel("median penumbral NWU (%)")
    rho = pd.Series(x.values).rank().corr(pd.Series(yv.values).rank())
    ax.text(1.36, -12.3, f"Spearman ρ = {rho:.2f}; grey lines: point density", fontsize=5.0, ha="right", color=INK2)
    at = F.ax(0.55, 2.72, 2.85, 0.36); xs = np.linspace(-0.4, 1.4, 200); k1 = gaussian_kde(x)(xs)
    at.fill_between(xs, 0, k1, color=TIME, alpha=0.35, lw=0); at.plot(xs, k1, color=TIME, lw=0.7); at.set_xlim(-0.4, 1.4); at.set_axis_off()
    ar = F.ax(3.45, 3.15, 0.36, 2.95); ys_ = np.linspace(-13, 14, 200); k2 = gaussian_kde(yv)(ys_)
    ar.fill_betweenx(ys_, 0, k2, color=WATER, alpha=0.3, lw=0); ar.plot(k2, ys_, color=WATER, lw=0.7); ar.set_ylim(-13, 14); ar.set_axis_off()
    F.cbar(RISK, Normalize(0, 60), 0.75, 6.48, 1.0, 0.05, "colour: % of penumbra infarcted", [0, 30, 60]); F.t(2.05, 6.49, "area: penumbra volume", fontsize=5.0, color=INK3, va="center")

    F.head(4.2, 2.3, "c", "", "Prognostic information: likelihood-ratio χ² of water and of time")
    ax = F.ax(5.0, 2.95, 2.05, 1.25); spine(ax, left=False, grid="x")
    data = [("Penumbral infarction", 25.76, 2.97), ("3-month mRS", 14.17, 1.87)]                     # F4
    for i, (nm, w_, t_) in enumerate(data):
        y = 1 - i
        ax.plot([t_, w_], [y, y], color=HAIR, lw=2.2, zorder=1, solid_capstyle="butt")
        ax.plot(t_, y, "o", ms=4.6, mfc=TIME, mec="white", mew=0.7, zorder=3); ax.plot(w_, y, "o", ms=4.6, mfc=WATER, mec="white", mew=0.7, zorder=3)
        ax.text(t_ + 0.5, y - 0.22, f"time {t_:.1f}", ha="left", va="top", fontsize=5.0, color=INK2); ax.text(w_, y + 0.2, f"water {w_:.1f}", ha="center", fontsize=5.0, color=INK2)
        ax.text(-0.6, y, nm, ha="right", va="center", fontsize=5.6, color=INK)
    ax.axvline(3.84, color=INK3, lw=0.5, ls=(0, (2, 1.5)), zorder=0); ax.text(4.2, -0.55, "P = 0.05", fontsize=4.8, color=INK3, va="center")
    ax.set_xlim(0, 30); ax.set_ylim(-0.7, 1.5); ax.set_yticks([]); ax.set_xlabel("likelihood-ratio χ² (1 df, n = 67)")
    F.t(5.0, 4.62, "Ratio water/time: 8.7 (infarction), 7.6 (mRS)", fontsize=5.0, color=INK3)

    F.head(4.2, 4.85, "d", "", "Water and time in one model: odds ratio per SD")
    rows = [{"group": "penumbral infarction"},
            {"label": "Water", "est": 3.013, "lo": 1.907, "hi": 4.760, "color": WATER},
            {"label": "Time from onset", "est": 1.293, "lo": 1.029, "hi": 1.625, "color": TIME},
            {"group": "3-month mRS"},
            {"label": "Water", "est": 3.074, "lo": 1.644, "hi": 5.750, "color": WATER},
            {"label": "Time from onset", "est": 1.268, "lo": 0.817, "hi": 1.970, "color": TIME}]
    est_axes(F, 5.3, 5.25, 0.75, 1.0, rows, (0.7, 6.5), [1, 2, 4], "OR per SD, log scale", ci_x=6.15, lab_x=5.25)
    F.t(4.25, 6.62, "Wake-up stroke (onset unknown, n = 40): OR 1.09 per +2% water (1.03–1.16), P = 0.004", fontsize=4.9, color=INK3)
    F.save("Figure4_tissue_clock")


# ================================================================== FIGURE 5
def fig5():
    F = Fig(8.3)
    F.head(0.05, 0.06, "a", "", "Water-laden penumbra that survived fast, complete reperfusion (eTICI 3 ≤ 2 h after CT; three cases by a fixed rule)")
    tw = 0.98
    for i, s in enumerate(ROLE("fig5")):
        dd = case(s); jm = main_slice(dd); e = sl(dd, jm); b = lesionbox(e); I = info(s); x0 = 0.1 + i * 2.42
        F.t(x0, 0.42, f"Case {i + 1}: median penumbral NWU {I.im2_nwu_pen_med:+.1f}%", fontsize=5.6, color=INK)
        for k, kind in enumerate(["ctn", "nwu", "fate", "dwi"]):
            ax = F.ax(x0 + (k % 2) * (tw + 0.04), 0.6 + (k // 2) * (tw + 0.04), tw, tw); draw(ax, e, b, kind); lab(ax, TAGS[kind], fs=5.0)
            if k == 0:
                scalebar(ax, e, b)
        F.t(x0, 2.66, f"{100 * I.lost:.0f}% of {I.pen_cov_ml:.0f} mL infarcted · {I.delay_h:.1f} h CT to reperfusion · mRS {int(I.mrs90)}", fontsize=5.0, color=INK2)
    legend_row(F, 2.98)
    F.oy = 1.05

    F.head(0.05, 2.4, "b", "", "Infarction by voxel water after eTICI 3 within 2 h (n = 39), with all patients for reference")
    ax = F.ax(0.5, 2.85, 3.0, 1.38); spine(ax, grid="y")
    FC = rd("fd3_curve_fine.csv"); s = FC[(FC.group == "all") & FC.x.between(-7, 13)].sort_values("x")
    fan(ax, s.x, s.pct, s.lo, s.hi, INK3, lw=0.9)
    ax.text(12.9, s.hi.values[-1] + 1.0, "all patients, any reperfusion", fontsize=5.0, color=INK2, ha="right")
    G4 = pd.DataFrame({"a": [-8, -2, 0, 2, 4, 8], "b": [-2, 0, 2, 4, 8, 14],                       # paper2_expansion_G.csv G4
                       "pct": [5.54, 6.25, 6.81, 7.38, 8.46, 10.45], "lo": [2.89, 3.39, 3.84, 3.94, 4.52, 5.43], "hi": [9.19, 10.21, 11.17, 12.11, 13.23, 16.04]})
    for _, r in G4.iterrows():
        a_, b_ = max(r.a, -7.3), min(r.b, 13.3); xc = (a_ + b_) / 2
        ax.plot([a_ + 0.15, b_ - 0.15], [r.pct, r.pct], color=WATER, lw=1.1, solid_capstyle="butt", zorder=3)
        eye(ax, xc, r.pct, r.lo, r.hi, WATER, log=False, horizontal=False, h=1.5, ms=3.4)
    ax.text(10.8, G4.lo.iloc[-1] - 0.8, "eTICI 3 ≤ 2 h", fontsize=5.0, color=WATER, ha="center", va="top")
    ax.set_xlim(-7.5, 13.5); ax.set_ylim(0, 24); ax.set_xticks([-6, -2, 0, 2, 4, 8, 12]); ax.set_xlabel("Voxel net water uptake (%); bars span each bin")
    ax.set_ylabel("% of penumbra infarcted")

    F.head(3.95, 2.4, "c", "", "Observed infarction by CT-to-reperfusion delay (eTICI 2c–3, n = 65)")
    DL = rd("fd_curve_delay.csv"); ax = F.ax(4.35, 2.95, 1.9, 1.38); spine(ax, grid="y")
    for wv, c, lb, dx in [("NWU < 4%", WATER_SEQ(0.45), "water < 4%", -0.06), ("NWU >= 4%", WATER_SEQ(0.95), "water ≥ 4%", 0.06)]:
        s = DL[DL.water == wv].sort_values("bin"); xx = s.bin.values.astype(float) + dx
        fan(ax, xx, s.pct, s.lo, s.hi, c, lw=1.2)
        ax.plot(xx, s.pct, "o", ms=3.6, mfc=c, mec="white", mew=0.7, zorder=6)
        ax.text(2.2, s.pct.values[-1], lb, color=c, fontsize=5.4, va="center")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["< 1.5", "1.5–2.5", "≥ 2.5"]); ax.set_xlim(-0.3, 2.15); ax.set_ylim(0, 34)
    ax.set_xlabel("CT to reperfusion (h)"); ax.set_ylabel("% of penumbra infarcted")
    for i, (t, c) in enumerate([("Adjusted OR per hour:", INK2), ("water < 4%: 1.54 (1.17–2.02)", WATER_SEQ(0.45)), ("water ≥ 4%: 1.44 (1.17–1.78)", WATER_SEQ(0.95)), ("interaction P = 0.42", INK3)]):   # G1
        ax.text(-0.22, 33 - i * 2.6, t, fontsize=5.0, color=c, va="top")

    F.head(0.05, 4.65, "d", "", "Delay and penumbra lost in each reperfused patient (eTICI 2c–3)")
    D5 = PATS[PATS.tici.isin(["2c", "3"]) & PATS.delay_h.between(0, 8)]; ax = F.ax(0.5, 5.15, 2.95, 1.45); spine(ax, grid="y")
    f = lambda v: np.sqrt(np.clip(v, 0, None))
    for msk, c, lb in [(D5.im2_nwu_pen_med < 4, WATER_SEQ(0.45), "water < 4%"), (D5.im2_nwu_pen_med >= 4, WATER_SEQ(0.95), "water ≥ 4%")]:
        q = D5[msk]; ax.scatter(q.delay_h, f(q.lost_pct), s=4 + q.pen_cov_ml / 7, color=c, alpha=0.8, edgecolors="white", linewidths=0.4, zorder=3, label=f"{lb} (n = {len(q)})")
        eb = [0, 1.5, 2.5, 3.5, 6.2]; mx, my = [], []
        for lo_, hi_ in zip(eb[:-1], eb[1:]):
            qq = q[(q.delay_h >= lo_) & (q.delay_h < hi_)]
            if len(qq) >= 4:
                mx.append(qq.delay_h.median()); my.append(np.median(f(qq.lost_pct)))
        ax.plot(mx, my, color=c, lw=1.4, zorder=4, path_effects=[pe.withStroke(linewidth=2.6, foreground="white")])
    tk = [0, 1, 5, 10, 25, 50, 100]; ax.set_yticks(f(np.array(tk))); ax.set_yticklabels([str(t) for t in tk]); ax.set_ylim(0, 10); ax.set_xlim(0, 6.2)
    ax.set_xlabel("CT to reperfusion (h)"); ax.set_ylabel("% of penumbra infarcted (square-root scale)"); ax.legend(loc="upper right", fontsize=5.0, handletextpad=0.2, markerscale=0.8, borderaxespad=0)
    ax.text(6.1, f(60), "area: penumbra volume; lines: median per delay bin", fontsize=4.8, color=INK3, ha="right")

    F.head(3.95, 4.65, "e", "", "Penumbra lost per extra 30 min of delay (g-computation)")
    rows = [{"label": "Water < 4%", "est": 1.89, "lo": 0.43, "hi": 4.48, "color": WATER_SEQ(0.45)},             # G1
            {"label": "Water ≥ 4%", "est": 2.29, "lo": 0.59, "hi": 4.43, "color": WATER_SEQ(0.95)}]
    est_axes(F, 4.9, 5.25, 1.4, 0.55, rows, (0, 5), [0, 1, 2, 3, 4, 5], "mL per 100 mL of penumbra", log=False, ref=0, ci_x=6.4, lab_x=4.85, unit="mL (95% CI)")
    F.save("Figure5_not_a_write_off")


# ================================================================== FIGURE 6
def fig6():
    F = Fig(5.75); sid = ROLE("fig6")[0]; dd = case(sid); jm = main_slice(dd); e = sl(dd, jm); b = brainbox(e); I = info(sid)
    F.head(0.05, 0.06, "a", "", "Focal swelling: CSF effaced within the penumbra (illustrative case, chosen by eye)")
    a1 = F.ax(0.1, 0.5, 1.6, 1.6); tile(a1, e, b, "csf"); cont(a1, e["pen"], b, SWELL, 0.8)
    mxl = float(np.atleast_1d(e["midx"])[0]); a1.axvline(mxl - b[2], color="white", lw=0.5, ls=(0, (3, 2))); lab(a1, "NCCT; blue: CSF < 15 HU", fs=5.0); lab(a1, "orange line: penumbra", loc="bl", fs=5.0)
    hz = 22; sws = smooth_in(e["sw15"], e["pen"], 3.0); dbr = ndi.distance_transform_edt(e["brain"]); okz = e["pen"] & (dbr > 8) & (dbr < 26); sws[~(okz if okz.sum() > 50 else e["pen"])] = np.nan
    iy, ix = np.unravel_index(np.nanargmax(sws), sws.shape); mx = int(round(2 * mxl - ix))
    for k, (zx, c, t, flip, yy) in enumerate([(ix, SWELL, "ischaemic", False, 0.5), (mx, WATER, "mirror (flipped)", True, 1.34)]):
        zz = (iy - hz, iy + hz, zx - hz, zx + hz); az = F.ax(1.95, yy, 0.76, 0.76); img = comp(e, zz, "csf")
        az.imshow(img[:, ::-1] if flip else img, interpolation="bilinear"); az.set_xticks([]); az.set_yticks([])
        for s_ in az.spines.values():
            s_.set_edgecolor(c); s_.set_linewidth(1.3)
        cs_ = crop(e["csf"].astype(float), zz, 0); br_ = crop(e["brain"].astype(float), zz, 0) > 0
        lab(az, f"{t}", fs=4.8); lab(az, f"CSF {100 * cs_[br_].mean():.0f}% of window", loc="bl", fs=5.0)
        a1.add_patch(Rectangle((zx - b[2] - hz, iy - b[0] - hz), 2 * hz, 2 * hz, fill=False, ec=c, lw=0.9))
    F.t(2.83, 0.55, "Swelling score", fontsize=6.0, color=INK)
    F.t(2.83, 0.72, "CSF % on the mirror\nminus CSF % on the\nischaemic side, in a\n15 mm window.\n\n> 0 = CSF effaced", fontsize=5.1, color=INK2, linespacing=1.3)
    F.t(2.83, 1.85, f"this case: water {I.im2_nwu_pen_med:+.1f}%\n{100 * I.lost:.0f}% of penumbra infarcted", fontsize=4.9, color=INK3, linespacing=1.3)
    a4 = F.ax(3.75, 0.5, 1.6, 1.6); tile(a4, e, b, "sw", outline=INF); lab(a4, "swelling score; red line: final infarct", fs=5.0)
    F.cbar(SW_DIV, SW_NORM, 3.85, 2.25, 1.4, 0.05, "swelling score (points)", [-20, 0, 15, 30])

    F.head(5.5, 0.06, "b", "", "Infarction by swelling and water")
    S6 = rd("fd3_surface_sw_nwu.csv"); xe6 = np.arange(-25, 40, 5.0); ye6 = np.arange(-6, 15, 2.0); Z6, _, _ = surface_grid(S6, xe6, ye6, nmin=20)
    ax = F.ax(5.9, 0.5, 1.2, 1.6); landscape(ax, Z6, xe6, ye6, np.arange(6, 37, 3), [10, 15, 20, 25, 30])
    ax.set_xlabel("swelling score"); ax.set_ylabel("voxel NWU (%)"); ax.set_xticks([-20, 0, 20]); ax.set_yticks([-4, 0, 4, 8, 12]); ax.set_xlim(-22.5, 32.5); ax.set_ylim(-5, 13)
    F.cbar(RISK, Normalize(6, 36), 5.95, 2.45, 1.1, 0.05, "% of penumbra infarcted", [10, 20, 30])

    F.head(0.05, 2.95, "c", "", "Observed infarction by swelling score, within voxel-water strata (all 143 patients)")
    SW = rd("fd_curve_swelling.csv"); SA = rd("fd_curve_swelling_all.csv").sort_values("bin")
    at = F.ax(0.55, 3.38, 2.55, 0.28); at.bar(SA.bin, 100 * SA.vol_share, width=0.55, color=SWELL, alpha=0.45, lw=0); at.set_xlim(-0.4, 5.4); at.set_axis_off()
    for _, r in SA.iterrows():
        at.text(r.bin, 100 * r.vol_share + 1, f"{100 * r.vol_share:.0f}%", ha="center", va="bottom", fontsize=4.6, color=INK3)
    F.t(0.55, 3.3, "share of penumbral volume", fontsize=4.8, color=INK3, va="bottom")
    ax = F.ax(0.55, 3.75, 2.55, 1.35); spine(ax, grid="y")
    for wv, c, lb in [("NWU < 2%", WATER_SEQ(0.45), "voxel NWU < 2%"), ("NWU >= 2%", WATER_SEQ(0.95), "voxel NWU ≥ 2%")]:
        s_ = SW[SW.water == wv].sort_values("bin"); fan(ax, s_.bin, s_.pct, s_.lo, s_.hi, c, lw=1.2)
        ax.plot(s_.bin, s_.pct, "o", ms=3.4, mfc=c, mec="white", mew=0.7, zorder=6); ax.text(5.25, s_.pct.values[-1], lb, color=c, fontsize=5.2, va="center")
    ax.set_xticks(range(6)); ax.set_xticklabels([t.replace("<=", "≤").replace("-", "−") for t in SA.label], fontsize=5.0); ax.set_xlim(-0.4, 5.4); ax.set_ylim(0, 38)
    ax.set_xlabel("swelling score (points; > 0 = CSF effaced)"); ax.set_ylabel("% of penumbra infarcted")
    F.t(0.55, 5.52, "Adjusted OR per +10 points: 1.20 (1.10–1.30), with water and four perfusion maps; specifications in Supplementary Fig. S1", fontsize=4.9, color=INK2)   # K ref (= J1)

    F.head(4.25, 2.95, "d", "", "Own-spot vs neighbourhood water")
    ax = F.ax(4.35, 3.35, 1.4, 1.4); bb = lesionbox(e, 20, 150); ax.imshow(comp(e, bb, "nwu"), interpolation="bilinear"); ax.set_xticks([]); ax.set_yticks([]); [s_.set_visible(False) for s_ in ax.spines.values()]
    cy_, cx_ = [int(v) for v in ndi.center_of_mass(e["pen"])]; mm = float(np.atleast_1d(e["zooms"])[0])
    ax.add_patch(Wedge((cx_ - bb[2], cy_ - bb[0]), 20 / mm, 0, 360, width=10 / mm, fc=(1, 1, 1, 0.28), ec="white", lw=0.8))
    ax.add_patch(Rectangle((cx_ - bb[2] - 4.5, cy_ - bb[0] - 4.5), 9, 9, fc="white", ec=INK, lw=0.5)); lab(ax, "9 × 9 spot, 10–20 mm ring", fs=4.8)
    rows = [{"label": "spot", "est": 1.0138, "lo": 1.0067, "hi": 1.0210},      # H_voxel H3
            {"label": "ring", "est": 1.0946, "lo": 1.0401, "hi": 1.1521}]
    est_axes(F, 6.2, 3.55, 0.85, 0.6, rows, (0.98, 1.18), [1, 1.1], "OR per +2% water", lab_x=6.15, fs=5.4)
    F.t(5.9, 4.6, "spot: 1.01 (1.01–1.02)\nring: 1.09 (1.04–1.15)\nboth in one model with all\nfour perfusion maps", fontsize=4.9, color=INK2, linespacing=1.4)
    F.save("Figure6_swelling_and_regional_water")


# ================================================================== SUPPLEMENTARY FIGURE S1
def figS1():
    F = Fig(5.4)
    F.head(0.05, 0.06, "a", "", "Net water uptake: odds ratio of penumbral infarction per +2% across ten specifications; each differs from the primary model in one choice")
    specs = [dict(est=1.0844, lo=1.0534, hi=1.1164, rows=[0]), dict(est=1.0572, lo=1.0288, hi=1.0864, rows=[1]), dict(est=1.0223, lo=1.0120, hi=1.0328, rows=[2]),   # I2, I2 within, K1a
             dict(est=1.0769, lo=1.0375, hi=1.1178, rows=[3]), dict(est=1.0946, lo=1.0665, hi=1.1235, rows=[4]), dict(est=1.0897, lo=1.0274, hi=1.1557, rows=[5]),    # E2, E3
             dict(est=1.0965, lo=1.0611, hi=1.1330, rows=[6]), dict(est=1.0686, lo=1.0429, hi=1.0949, rows=[7]), dict(est=1.1069, lo=1.0684, hi=1.1469, rows=[8]),    # R
             dict(est=1.0428, lo=1.0053, hi=1.0817, rows=[9])]
    rows = ["Primary: Tmax + rCBF, 9 × 9 mirror", "Within the same patient", "+ rCBV, MTT, depth, distance to core", "Tmax 6–10 s only", "Tmax ≥ 10 s only",
            "Wake-up stroke only", "Voxels next to CSF excluded", "5 × 5 window", "15 × 15 window", "Depth-matched reference"]
    spec_curve(F, 2.35, 0.45, 4.7, 0.8, 0.85, specs, rows, {"adjustment": (0, 2), "setting": (3, 5), "water definition": (6, 9)}, (0.98, 1.17), [1, 1.05, 1.1, 1.15], "OR per +2%")
    F.t(7.08, 0.45, "red: primary model; band: its 95% CI; eye: sampling distribution", fontsize=4.9, color=INK3, ha="right")
    F.head(0.05, 2.35, "b", "", "Focal swelling: odds ratio per +10 points across ten specifications, each adjusted for water and four perfusion maps")
    R = ["10 mm", "15 mm", "20 mm", "< 10 HU", "< 15 HU", "< 20 HU", "All penumbra", "No hypodensity (NWU < 2%)", "High blood volume (rCBV ≥ 1)", "Cortical, sulcal CSF only",
         "Good midline symmetry only", "Atrophy asymmetry adjusted"]
    specs = [dict(est=1.196, lo=1.104, hi=1.296, rows=[1, 4, 6]),            # K_swelling ref (= J1)
             dict(est=1.197, lo=1.122, hi=1.276, rows=[0, 4, 6]), dict(est=1.212, lo=1.098, hi=1.338, rows=[2, 4, 6]),          # K4
             dict(est=1.224, lo=1.119, hi=1.338, rows=[1, 4, 6, 10]), dict(est=1.195, lo=1.107, hi=1.289, rows=[1, 4, 6, 11]),  # K5, K6
             dict(est=1.131, lo=1.021, hi=1.253, rows=[1, 4, 7]), dict(est=1.177, lo=1.074, hi=1.290, rows=[1, 4, 8]),           # K1, K2
             dict(est=1.137, lo=0.975, hi=1.325, rows=[1, 4, 9]),                                                               # K3
             dict(est=1.350, lo=1.187, hi=1.534, rows=[1, 3, 6]), dict(est=1.056, lo=0.991, hi=1.125, rows=[1, 5, 6])]           # L
    spec_curve(F, 2.35, 2.75, 4.7, 0.95, 1.5, specs, R, {"window": (0, 2), "CSF cut-off": (3, 5), "tissue": (6, 9), "checks": (10, 11)},
               (0.95, 1.6), [1, 1.2, 1.4], "OR per +10", color=SWELL)
    F.t(7.08, 2.75, "red: primary; open circle: 95% CI includes 1", fontsize=4.9, color=INK3, ha="right")
    F.save("FigureS1_robustness_specifications")


import traceback
for fn in [fig1, fig2, fig3, fig4, fig5, fig6, figS1]:
    try:
        fn()
    except Exception:
        print("FAILED", fn.__name__, flush=True); traceback.print_exc()
print("done")
