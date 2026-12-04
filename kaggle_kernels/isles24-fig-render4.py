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
        self.h = h; self.f = plt.figure(figsize=(W, h))

    def ax(self, x, y, w, h, **k):
        return self.f.add_axes([x / W, 1 - (y + h) / self.h, w / W, h / self.h], **k)

    def t(self, x, y, s, **k):
        k.setdefault("fontsize", 6.0); k.setdefault("color", INK); k.setdefault("va", "top")
        return self.f.text(x / W, 1 - y / self.h, s, **k)

    def head(self, x, y, letter, kicker, title, color=INK3):
        self.t(x, y, letter, fontsize=8.5, fontweight="bold")
        self.t(x + 0.16, y + 0.005, kicker.upper(), fontsize=5.1, fontweight="bold", color=color)
        self.t(x + 0.16, y + 0.12, title, fontsize=6.7, fontweight="bold")

    def line(self, xs, ys, **k):
        self.f.lines.append(plt.Line2D([x / W for x in xs], [1 - y / self.h for y in ys], transform=self.f.transFigure, **k))

    def box(self, x, y, w, h, **k):
        self.f.patches.append(FancyBboxPatch((x / W, 1 - (y + h) / self.h), w / W, h / self.h, transform=self.f.transFigure, **k))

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


def ct_rgb(e, b, lo=0, hi=80):
    g = crop(np.where(e["brain"], e["ncct"], np.nan), b); v = np.clip((g - lo) / (hi - lo), 0, 1); v[np.isnan(g)] = 0
    return np.dstack([v, v, v]), np.isfinite(g)


def paint(rgb, mask, color, alpha):
    c = np.array(to_rgb(color)); rgb[mask] = rgb[mask] * (1 - alpha) + c * alpha


def paint_map(rgb, val, cmap, norm, alpha):
    m = np.isfinite(val)
    if m.any():
        rgb[m] = rgb[m] * (1 - alpha) + cmap(norm(val[m]))[:, :3] * alpha


def comp(e, b, kind):
    rgb, br = ct_rgb(e, b); C = lambda k: crop(e[k].astype(float), b, 0) > 0.5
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
    ax.text(x, y, text, transform=ax.transAxes, color=color, fontsize=fs, ha=ha, va=va, fontweight="bold" if bold else None, path_effects=STROKE)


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
        t_.set_color("white"); t_.set_fontweight("bold"); t_.set_path_effects([pe.withStroke(linewidth=1.1, foreground="#00000060")])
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
            F.t(lab_x if lab_x is not None else x - 0.05, y + h * (i + 0.5) / n, r["group"].upper(), fontsize=fs - 1.0, color=r.get("gc", INK3), fontweight="bold", ha="right", va="center")
            continue
        sig = r["lo"] > ref or r["hi"] < ref if ref is not None else True
        c = r.get("color", color); capsule(ax, yy, r["est"], r["lo"], r["hi"], c, sig=sig, ms=r.get("ms", 4.0))
        yi = y + h * (i + 0.5) / n
        F.t(lab_x if lab_x is not None else x - 0.05, yi, r["label"], fontsize=fs, ha="right", va="center", color=INK if sig else INK2, fontweight="bold" if r.get("bold") else None)
        if ci_x is not None:
            d_ = r.get("d", 2); F.t(ci_x, yi, f"{r['est']:.{d_}f}  ({r['lo']:.{d_}f}–{r['hi']:.{d_}f})", fontsize=fs - 0.2, va="center", color=INK if sig else INK2)
        if p_x is not None and "p" in r:
            F.t(p_x, yi, ptxt(r["p"]).replace("P = ", "").replace("P < ", "<"), fontsize=fs - 0.2, va="center", color=INK if sig else INK2)
    if ci_x is not None:
        F.t(ci_x, y - 0.03, unit, fontsize=fs - 0.9, color=INK3, fontweight="bold", va="bottom")
    if p_x is not None:
        F.t(p_x, y - 0.03, "P", fontsize=fs - 0.9, color=INK3, fontweight="bold", va="bottom")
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
    F = Fig(7.55); sid = ROLE("fig1")[0]; d = case(sid); jm = main_slice(d); e = sl(d, jm); b = brainbox(e); I = info(sid)
    F.head(0.05, 0.06, "a", "From admission CT to voxel fate", "Five co-registered admission maps, the follow-up infarct, and the fate of every penumbral voxel")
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
    ad = F.ax(4.3, 0.62, 1.12, 1.12); tile(ad, e, b, "dwi"); cont(ad, e["final"], b, INF, 0.8); lab(ad, "Follow-up DWI", fs=5.3, bold=True); lab(ad, "day 2–9", loc="bl", fs=5.0)
    af = F.ax(5.6, 0.62, 1.5, 1.5); tile(af, e, b, "fate"); lab(af, "Penumbral fate", fs=5.6, bold=True); scalebar(af, e, b)
    F.t(4.3, 1.82, "final infarct", fontsize=5.4, color=INK2, va="center"); F.line([4.85, 5.02], [1.82, 1.82], color=INF, lw=1.0)
    F.t(4.86, 2.0, "penumbra ∩ final infarct\n→ infarcted; otherwise saved", fontsize=5.0, color=INK3, ha="center", linespacing=1.25)
    F.f.patches.append(FancyArrowPatch(((5.44) / W, 1 - 1.18 / F.h), ((5.58) / W, 1 - 1.18 / F.h), transform=F.f.transFigure, arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.7))
    F.key(5.62, 2.3, [(SAVED, "penumbra saved")]); F.key(5.62, 2.45, [(INF, "penumbra infarcted")]); F.key(5.62, 2.6, [(CORE, "ischaemic core")])
    F.t(4.1, 2.95, "Example: eTICI 3, median penumbral water +6.3%, 32% of penumbra infarcted", fontsize=5.1, color=INK3)

    # b: measurement
    F.head(0.05, 3.35, "b", "measurement", "Each voxel is weighed against its mirror")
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
        F.t(2.75, yy + 0.08, f"{nm} 9 × 9 mean", fontsize=5.2, color=c, fontweight="bold"); F.t(2.75, yy + 0.22, f"{hv:.1f}", fontsize=11, fontweight="bold"); F.t(3.2, yy + 0.27, "HU", fontsize=6.0, color=INK2)
    F.box(0.1, 5.45, 2.6, 0.36, boxstyle="round,pad=0,rounding_size=0.02", fc=PAPER, ec="none")
    F.t(0.2, 5.55, f"NWU = 1 − {hu_i:.1f} / {hu_m:.1f} = ", fontsize=6.4, color=INK); F.t(1.3, 5.525, f"{nwu_v:.1f}%", fontsize=8, fontweight="bold", color=WATER)
    F.t(0.2, 5.7, "tissue voxels 15–60 HU only; CSF excluded", fontsize=4.9, color=INK3)

    # c: through the lesion
    F.head(3.75, 3.35, "c", "through the lesion", "Penumbral fate changes slice by slice")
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

    # d: all patients
    F.head(0.05, 5.95, "d", "all 143 patients", "Infarcted penumbra carries more water")
    DF = rd("fd3_density_fate.csv"); ax = F.ax(0.45, 6.38, 3.0, 0.82)
    for f_, c, sg, nm in [(0, SAVED, 1, "saved"), (1, INF, -1, "infarcted")]:
        s = DF[DF.fate == f_].sort_values("x"); cdf = np.cumsum(s.dens.values) / s.dens.sum(); med = float(np.interp(0.5, cdf, s.x.values))
        s = s[s.x.between(-14.6, 19.6)]; y_ = s.dens.values / DF[DF.x.between(-14.6, 19.6)].dens.max()
        ax.fill_between(s.x, 0, sg * y_, color=c, alpha=0.8, lw=0, step="mid"); ax.plot([med, med], [0, sg * 1.08], color=INK, lw=0.7)
        ax.text(med + 0.4, sg * 1.02, f"{nm}: median {med:+.1f}%", fontsize=5.2, color=INK, va="center", ha="left", fontweight="bold")
    ax.axhline(0, color=INK2, lw=0.4); ax.set_xlim(-14.5, 19.5); ax.set_ylim(-1.25, 1.25); ax.set_yticks([]); spine(ax, left=False)
    ax.set_xlabel("Voxel net water uptake (%), each patient weighted equally")

    # e: cohort funnel
    F.head(3.75, 5.95, "e", "cohort", "ISLES'24, two centres")
    for i, (n_, t, c) in enumerate([(149, "patients (Munich 100, Zurich 49)", INK2), (143, "penumbra and water measured · 32.3 M voxels", WATER), (124, "3-month mRS available", MRS7[0]), (97, "eTICI 2c–3 reperfusion", INF)]):
        yy = 6.4 + i * 0.22; wbar = 1.25 * n_ / 149
        F.box(3.8, yy, wbar, 0.15, boxstyle="round,pad=0,rounding_size=0.01", fc=c, ec="none", alpha=0.9)
        F.t(3.8 + 0.05, yy + 0.075, str(n_), fontsize=6.2, fontweight="bold", color="white", va="center"); F.t(3.8 + wbar + 0.07, yy + 0.075, t, fontsize=5.2, color=INK2, va="center")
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
        capsule(at, k, s_["est"], s_["lo"], s_["hi"], c, sig=sig, horizontal=False, ms=4.4 if i == primary else 3.8)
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
        F.t(x - 1.85, yy, g.upper(), fontsize=4.8, color=INK3, fontweight="bold", va="center")
        F.line([x - 1.88, x - 1.88], [y + h_top + 0.06 + h_mat * r0 / len(rows) + 0.02, y + h_top + 0.06 + h_mat * (r1 + 1) / len(rows) - 0.02], color=HAIR, lw=0.6)
    return at


# ================================================================== FIGURE 2
def fig2():
    F = Fig(8.95)
    F.head(0.05, 0.06, "a", "two patients", "Where the penumbra holds water, it infarcts")
    tw = 1.2
    for r_, s_ in enumerate(["sub-stroke0078", "sub-stroke0027"]):
        dd = case(s_); I = info(s_); y_ = 0.5 + r_ * (tw + 0.1); jm = main_slice(dd); oth = [j for j in slice_order(dd) if j != jm]
        jb = max(oth, key=lambda j: dd["pen"][j].sum()) if oth else jm
        for k_, (j, kind, tg) in enumerate([(jm, "nwu", "water · slice A"), (jb, "nwu", "water · slice B"), (jm, "fate", "fate · slice A")]):
            e = sl(dd, j); b = lesionbox(e); ax = F.ax(1.0 + k_ * (tw + 0.04), y_, tw, tw)
            tile(ax, e, b, kind, outline="white" if kind == "nwu" else None); lab(ax, tg, fs=5.0)
            if k_ == 0:
                scalebar(ax, e, b)
        info_col(F, 0.1, y_, f"Patient {r_ + 1}", INK, [("reperfusion", f"eTICI {I.tici}"), ("water", f"{I.im2_nwu_pen_med:+.1f}%"), ("penumbra", f"{I.pen_cov_ml:.0f} mL"), ("infarcted", f"{100 * I.lost:.0f}%")], dx=0.45, dy=0.33)
        sv, iv = fate_vals(dd); ax = F.ax(4.95, y_ + 0.1, 2.15, tw - 0.2)
        split_density(ax, sv, iv, (-20, 25), SAVED, INF)
        for v, sg, nm in [(sv, 1, "saved"), (iv, -1, "infarcted")]:
            ax.text(-19.5, sg * 0.82, f"{nm}", fontsize=5.6, fontweight="bold", color=INK, va="center")
            ax.text(-19.5, sg * 0.55, f"median {np.median(v):+.1f}%", fontsize=5.0, color=INK2, va="center")
        ax.set_xlim(-20, 25); ax.set_ylim(-1.1, 1.1); ax.set_yticks([]); spine(ax, left=False); ax.axvline(0, color=HAIR, lw=0.5, zorder=0)
        if r_ == 0:
            ax.set_xticklabels([]); F.t(4.95, y_ - 0.06, "Voxel water, saved vs infarcted penumbra", fontsize=5.4, color=INK2, fontweight="bold", va="bottom")
        else:
            ax.set_xlabel("Voxel net water uptake (%)")
    F.cbar(NWU_DIV, NWU_NORM, 1.05, 3.1, 1.1, 0.05, "Net water uptake (%)", [-8, 0, 6, 12])
    F.line([2.45, 2.62], [3.12, 3.12], color="white", lw=0.75, path_effects=[pe.withStroke(linewidth=1.9, foreground="black")]); F.t(2.67, 3.12, "final infarct (follow-up DWI)", fontsize=5.4, color=INK2, va="center")
    F.key(3.75, 3.12, [(SAVED, "penumbra saved")]); F.key(3.75, 3.27, [(INF, "penumbra infarcted")])

    yb = 3.6
    F.head(0.05, yb, "b", "water × hypoperfusion", "Infarction rises with water at every Tmax (observed)")
    S1 = rd("fd3_surface_nwu_tmax.csv"); xe = np.arange(-8, 15, 1.0); ye = np.r_[np.arange(6, 20, 1.0), 24]; Z, IW, Wt = surface_grid(S1, xe, ye)
    ax = F.ax(0.5, yb + 0.85, 2.7, 1.95); landscape(ax, Z, xe, ye, np.arange(6, 31, 2), [10, 15, 20, 25])
    ax.set_xlabel("Voxel net water uptake (%)"); ax.set_ylabel("Tmax (s)"); ax.set_xticks([-8, -4, 0, 4, 8, 12]); ax.set_yticks([6, 10, 14, 18, 22]); ax.set_xlim(-7.5, 13.5); ax.set_ylim(6.5, 21.5)
    FC = rd("fd3_curve_fine.csv"); s = FC[(FC.group == "all") & FC.x.between(-7, 13)].sort_values("x")
    at = F.ax(0.5, yb + 0.42, 2.7, 0.36); at.fill_between(s.x, s.lo, s.hi, color=INF, alpha=0.15, lw=0); at.plot(s.x, s.pct, color=INF, lw=1.1)
    at.set_xlim(-7.5, 13.5); at.set_ylim(5, 20); at.set_yticks([10, 20]); at.set_xticks([]); spine(at, bottom=False); at.set_ylabel("% inf.", fontsize=5.0, labelpad=1)
    at.text(13.3, s.pct.values[-1] + 1.5, f"{s.pct.values[-1]:.0f}%", fontsize=5.0, color=INF, ha="right")
    ar = F.ax(3.27, yb + 0.85, 0.4, 1.95); yc = (ye[:-1] + ye[1:]) / 2; rr = 100 * IW.sum(1) / Wt.sum(1)
    ar.fill_betweenx(yc, 0, rr, color=INF, alpha=0.15, lw=0); ar.plot(rr, yc, color=INF, lw=1.1); ar.set_ylim(6.5, 21.5); ar.set_xlim(0, 25); ar.set_xticks([0, 20]); ar.set_yticks([])
    spine(ar, left=False); ar.set_xlabel("% infarcted", fontsize=5.0, labelpad=1)
    F.cbar(RISK, Normalize(6, 30), 3.85, yb + 1.0, 0.06, 1.6, "% of penumbra infarcted", [10, 20, 30], orient="vertical")

    F.head(4.45, yb, "c", "within patients", "Higher-water quintiles infarct more, patient by patient")
    WP = rd("fd_within_patient.csv"); ax = F.ax(4.85, yb + 0.55, 0.72, 2.25); spine(ax, grid="y")
    ax.plot(WP.quintile, WP.pct, color=INK3, lw=0.6, zorder=1)
    for i, r in WP.iterrows():
        capsule(ax, r.quintile, r.pct, r.lo, r.hi, WATER_SEQ(0.3 + 0.17 * i), horizontal=False, ms=4.6)
    ax.set_yticks([0, 5, 10, 15, 20]); ax.set_xlim(0.5, 5.5); ax.set_ylim(0, 22); ax.set_xticks(range(1, 6)); ax.set_xticklabels(["Q1", "", "Q3", "", "Q5"]); ax.set_ylabel("% infarcted, mean of patients")
    ax.text(3, 21, f"×{WP.pct.iloc[-1] / WP.pct.iloc[0]:.1f}", ha="center", fontsize=7, fontweight="bold", color=INK); ax.set_xlabel("water quintile")
    PP = rd("fd3_wp_patient.csv").pivot(index="subject_id", columns="q", values="pct").dropna(); dl = PP[4] - PP[0]; PP = PP.loc[dl.sort_values().index]
    ax = F.ax(5.95, yb + 0.55, 1.15, 2.25); spine(ax, left=False, grid="x"); n = len(PP)
    f = lambda v: np.sqrt(np.clip(v, 0, None))
    for k, (sid_, r) in enumerate(PP.iterrows()):
        dv = r[4] - r[0]; c = INF if dv > 1 else WATER if dv < -1 else HAIR
        ax.plot([f(r[0]), f(r[4])], [k, k], color=c, lw=0.55, alpha=0.9)
        ax.plot(f(r[0]), k, "o", ms=1.3, color=WATER_SEQ(0.35), mew=0); ax.plot(f(r[4]), k, "o", ms=1.6, color=WATER_SEQ(0.95), mew=0)
    tk = [0, 1, 5, 10, 25, 50, 100]; ax.set_xticks(f(np.array(tk))); ax.set_xticklabels([str(t) for t in tk]); ax.set_xlim(0, 10); ax.set_yticks([]); ax.set_ylim(-1, n)
    ax.set_xlabel("% infarcted (Q1 → Q5)"); up, dn = int((dl > 1).sum()), int((dl < -1).sum())
    F.t(5.95, yb + 0.33, f"{up} higher in Q5", fontsize=5.6, color=INF, fontweight="bold", va="bottom"); F.t(5.95, yb + 0.47, f"{dn} lower · {n - up - dn} within ±1 point  (n = {n})", fontsize=5.0, color=INK2, va="bottom")

    F.head(0.05, 6.75, "d", "robustness", "Odds of penumbral infarction per +2% water: each specification changes one choice")
    specs = [dict(label="primary", est=1.0844, lo=1.0534, hi=1.1164, rows=[0]),                        # paper2_imaging_all.csv I2 PRIMARY
             dict(label="within", est=1.0572, lo=1.0288, hi=1.0864, rows=[1]),                         # I2 within-patient
             dict(label="allmaps", est=1.0223, lo=1.0120, hi=1.0328, rows=[2]),                        # K1a
             dict(label="mod", est=1.0769, lo=1.0375, hi=1.1178, rows=[3]), dict(label="sev", est=1.0946, lo=1.0665, hi=1.1235, rows=[4]),   # E2
             dict(label="wake", est=1.0897, lo=1.0274, hi=1.1557, rows=[5]),                           # E3
             dict(label="nocsf", est=1.0965, lo=1.0611, hi=1.1330, rows=[6]), dict(label="w5", est=1.0686, lo=1.0429, hi=1.0949, rows=[7]),  # R
             dict(label="w15", est=1.1069, lo=1.0684, hi=1.1469, rows=[8]), dict(label="depth", est=1.0428, lo=1.0053, hi=1.0817, rows=[9])]
    rows = ["Primary: Tmax + rCBF, 9 × 9 mirror", "Within the same patient", "+ rCBV, MTT, depth, distance to core", "Tmax 6–10 s only", "Tmax ≥ 10 s only",
            "Wake-up stroke only", "Voxels next to CSF excluded", "5 × 5 window", "15 × 15 window", "Depth-matched reference"]
    spec_curve(F, 2.35, 7.15, 4.7, 0.8, 0.92, specs, rows, {"adjustment": (0, 2), "setting": (3, 5), "water definition": (6, 9)}, (0.98, 1.17), [1, 1.05, 1.1, 1.15], "OR per +2%")
    F.t(7.08, 7.15, "shaded: primary 95% CI", fontsize=4.8, color=INF, ha="right")
    F.save("Figure2_water_marks_dying_penumbra")


# ================================================================== FIGURE 3
def pair(F, role, x0, y, color, title, items, glyph):
    s = ROLE(role)[0]; dd = case(s); jm = main_slice(dd); e = sl(dd, jm); b = lesionbox(e); I = info(s); tw = 1.15
    a1 = F.ax(x0, y, tw, tw); tile(a1, e, b, "nwu", outline="white"); lab(a1, "water", fs=5.0); scalebar(a1, e, b)
    a2 = F.ax(x0 + tw + 0.04, y, tw, tw); tile(a2, e, b, "fate"); lab(a2, "fate", fs=5.0)
    info_col(F, x0 + 2 * tw + 0.14, y, title, color, items(I))
    glyph(F, x0 + 2 * tw + 0.14, y + 0.95, I)


def fig3():
    F = Fig(7.2)
    F.head(0.05, 0.06, "a", "two reperfused patients", "Low vs high water-laden penumbra: tissue fate and 3-month outcome")
    it = lambda I: [("water-laden", f"{100 * I.share:.0f}%"), ("water", f"{I.im2_nwu_pen_med:+.1f}%"), ("penumbra", f"{I.pen_cov_ml:.0f} mL"), ("infarcted", f"{100 * I.lost:.0f}%")]
    gl = lambda F, x, y, I: mrs_scale(F, x, y, int(I.mrs90))
    pair(F, "fig3_low", 0.1, 0.5, WATER_SEQ(0.55), "Low water-laden share", it, gl); pair(F, "fig3_high", 3.72, 0.5, WATER_SEQ(0.95), "High water-laden share", it, gl)
    F.cbar(NWU_DIV, NWU_NORM, 0.15, 1.85, 1.0, 0.05, "Net water uptake (%)", [-8, 0, 6, 12])
    F.key(1.6, 1.87, [(SAVED, "saved"), (INF, "infarcted"), (CORE, "core")], dx=0.62); F.t(3.6, 1.87, "water-laden = voxel NWU ≥ 4%", fontsize=5.0, color=INK3, va="center")

    F.head(0.05, 2.3, "b", "disability", "3-month mRS shifts with the water-laden share (eTICI 2c–3, n = 86)")
    T = [("Low", "18–38%", 29, [41.38, 20.69, 6.90, 10.34, 10.34, 3.45, 6.90]), ("Middle", "39–49%", 28, [14.29, 28.57, 7.14, 14.29, 21.43, 3.57, 10.71]),
         ("High", "50–73%", 29, [0.0, 27.59, 17.24, 10.34, 13.79, 3.45, 27.59])]        # paper2_figure_data/fig1C_mrs_by_tertile.csv
    ax = F.ax(1.0, 2.95, 3.2, 1.45); H_ = 0.44; ys = [2, 1, 0]; cums = []
    for i, (lb, rg, n_, m) in enumerate(T):
        y = ys[i]; c0 = np.r_[0, np.cumsum(m)]; cums.append(c0)
        for k, w in enumerate(m):
            if w > 0:
                ax.add_patch(FancyBboxPatch((c0[k] + 0.35, y - H_ / 2), max(w - 0.7, 0.1), H_, boxstyle="round,pad=0,rounding_size=0.6", fc=MRS7[k], ec="none", mutation_aspect=0.02))
            if w >= 7:
                ax.text(c0[k] + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=5.3, color="white" if k in (0, 1, 5, 6) else INK)
        ax.text(-2, y + 0.06, f"{lb}", ha="right", va="bottom", fontsize=6.0, fontweight="bold", color=WATER_SEQ([0.45, 0.7, 0.95][i]))
        ax.text(-2, y + 0.02, f"{rg} · n = {n_}", ha="right", va="top", fontsize=4.9, color=INK3)
    for (ya, ca), (yb_, cb_) in zip(zip(ys[:-1], cums[:-1]), zip(ys[1:], cums[1:])):
        for k in range(7):
            x0a, x1a, x0b, x1b = ca[k] + 0.35, ca[k + 1] - 0.35, cb_[k] + 0.35, cb_[k + 1] - 0.35
            if x1a <= x0a or x1b <= x0b:
                continue
            y0, y1 = ya - H_ / 2, yb_ + H_ / 2; ym = (y0 + y1) / 2
            verts = [(x0a, y0), (x0a, ym), (x0b, ym), (x0b, y1), (x1b, y1), (x1b, ym), (x1a, ym), (x1a, y0), (x0a, y0)]
            codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
            ax.add_patch(PathPatch(Path(verts, codes), fc=MRS7[k], ec="none", alpha=0.22))
    for k in range(7):
        ax.text((k + 0.5) * 100 / 7, 2.62, str(k), ha="center", va="center", fontsize=5.4, color=INK, fontweight="bold")
        ax.add_patch(FancyBboxPatch((k * 100 / 7 + 1.5, 2.43), 100 / 7 - 3, 0.07, boxstyle="round,pad=0,rounding_size=0.5", fc=MRS7[k], ec="none", mutation_aspect=0.02, clip_on=False))
    ax.text(-2, 2.62, "mRS", ha="right", va="center", fontsize=5.4, fontweight="bold", color=INK2)
    ax.set_xlim(0, 100); ax.set_ylim(-0.35, 2.75); ax.set_yticks([]); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xticklabels(["0", "25", "50", "75", "100%"]); spine(ax, left=False)

    F.head(4.55, 2.3, "c", "every patient", "Water-laden share by 3-month mRS")
    B = PATS[PATS.tici.isin(["2c", "3"]) & PATS.mrs90.notna()].copy(); ax = F.ax(4.95, 2.75, 2.15, 1.55); spine(ax, grid="y")
    for m in range(7):
        q = B[B.mrs90 == m]; v = 100 * q.share.values
        if not len(v):
            continue
        o = np.argsort(v); v = v[o]; xs = np.zeros(len(v)); bins = np.round(v / 2.2)
        for bb in np.unique(bins):
            idx = np.where(bins == bb)[0]; xs[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2) * 0.13
        ax.scatter(m + xs, v, s=9, c=q.lost_pct.values[o].clip(0, 60), cmap=RISK, vmin=0, vmax=60, edgecolors=INK3, linewidths=0.25, zorder=3)
        ax.plot([m - 0.32, m + 0.32], [np.median(v)] * 2, color=INK, lw=1.0, zorder=4)
    ax.set_xticks(range(7)); ax.set_xlim(-0.6, 6.6); ax.set_ylim(10, 80); ax.set_xlabel("3-month mRS"); ax.set_ylabel("water-laden share (%)")
    for m in range(7):
        ax.add_patch(Rectangle((m - 0.4, 10), 0.8, 1.6, color=MRS7[m], lw=0, zorder=2))
    F.cbar(RISK, Normalize(0, 60), 5.1, 4.62, 0.9, 0.05, "% of penumbra infarcted", [0, 30, 60]); F.t(6.15, 4.64, "— median", fontsize=5.0, color=INK2, va="center")

    F.head(0.05, 4.95, "d", "association", "Water and a worse 3-month mRS (ordinal models)")
    rows = [{"label": "Per +2% water, adjusted for core and penumbra", "est": 1.3285, "lo": 1.0823, "hi": 1.6307, "p": 0.0066},       # I2-rob
            {"label": "Per +2% water, eTICI 2c–3", "est": 1.6562, "lo": 1.3019, "hi": 2.1068, "p": 4.0e-5},
            {"label": "Water ≥ 4% vs < 4%", "est": 2.2458, "lo": 1.0369, "hi": 4.8640, "p": 0.040},
            {"label": "Per +10% water-laden share, eTICI 2c–3", "est": 2.3738, "lo": 1.5583, "hi": 3.6161, "p": 5.7e-5}]   # N1
    est_axes(F, 2.45, 5.45, 0.95, 1.2, rows, (0.8, 5.5), [1, 2, 4], "common OR", ci_x=3.5, p_x=4.2, lab_x=2.38, color=WATER_SEQ(0.85))

    F.head(4.55, 4.95, "e", "pathway", "About 40% of the effect runs through tissue that dies")
    ax = F.ax(4.6, 5.3, 1.7, 1.55); ax.set_xlim(0, 100); ax.set_ylim(0, 90); ax.set_axis_off()
    nodes = {"w": (15, 22, "Water-laden\npenumbra", WATER), "i": (50, 72, "Penumbral\ninfarction", INF), "m": (85, 22, "3-month\nmRS", MRS7[6])}
    for k_, (x, y, t, c) in nodes.items():
        ax.add_patch(Circle((x, y), 13.5, fc="white", ec=c, lw=1.4)); ax.text(x, y, t, ha="center", va="center", fontsize=5.2, fontweight="bold", color=INK, linespacing=1.05)
    ax.add_patch(FancyArrowPatch((24, 33), (41, 61), arrowstyle="-|>", mutation_scale=7, color=INF, lw=1.6))
    ax.add_patch(FancyArrowPatch((59, 61), (76, 33), arrowstyle="-|>", mutation_scale=7, color=INF, lw=1.6))
    ax.add_patch(FancyArrowPatch((29.5, 22), (70.5, 22), arrowstyle="-|>", mutation_scale=7, color=INK3, lw=0.8, ls=(0, (3, 2))))
    ax.text(50, 25, "direct", ha="center", fontsize=5.0, color=INK3); ax.text(50, 13, "OR 1.31 (0.89–2.15)", ha="center", fontsize=4.9, color=INK3)
    ax.text(50, 0, "total OR 1.55 (1.05–2.64) per +10% share", ha="center", fontsize=5.0, color=INK2)                     # H5
    ad = F.ax(6.35, 5.45, 0.75, 0.75); ad.set_aspect("equal"); ad.set_axis_off()
    ad.pie([39, 61], colors=[INF, PAPER], startangle=90, counterclock=False, wedgeprops=dict(width=0.28, edgecolor="white", lw=0.8))
    ad.text(0, 0.05, "39%", ha="center", va="center", fontsize=8, fontweight="bold", color=INF); ad.text(0, -0.28, "mediated", ha="center", va="center", fontsize=4.8, color=INK2)
    F.t(6.72, 6.3, "95% CI 10% to >100%\nP = 0.002", fontsize=4.9, color=INK3, ha="center", linespacing=1.2)
    F.save("Figure3_water_and_disability")


# ================================================================== FIGURE 4
def fig4():
    F = Fig(6.85)
    F.head(0.05, 0.06, "a", "time vs tissue", "Imaged at the same time after onset, with different tissue")
    it = lambda I: [("onset to CT", f"{I.onset_to_imaging_min / 60:.1f} h"), ("water", f"{I.im2_nwu_pen_med:+.1f}%"), ("penumbra", f"{I.pen_cov_ml:.0f} mL"), ("infarcted", f"{100 * I.lost:.0f}%")]
    def gl(F, x, y, I):
        a = F.ax(x, y - 0.03, 0.3, 0.3); clock(a, I.onset_to_imaging_min / 60); F.t(x + 0.36, y + 0.07, "onset → CT", fontsize=4.9, color=INK3); F.t(x + 0.36, y + 0.18, "on a 6-h dial", fontsize=4.6, color=INK3)
    pair(F, "fig4_low", 0.1, 0.5, WATER_SEQ(0.55), "Low water", it, gl); pair(F, "fig4_high", 3.72, 0.5, WATER_SEQ(0.95), "High water", it, gl)
    F.cbar(NWU_DIV, NWU_NORM, 0.15, 1.85, 1.0, 0.05, "Net water uptake (%)", [-8, 0, 6, 12]); F.key(1.6, 1.87, [(SAVED, "saved"), (INF, "infarcted"), (CORE, "core")], dx=0.62)

    F.head(0.05, 2.3, "b", "water is not a clock", "Penumbral water vs time from onset; colour = % of penumbra infarcted")
    P4 = PATS.dropna(subset=["onset_to_imaging_min"]); P4 = P4[P4.im2_nwu_pen_med.between(-12, 15)]; x = np.log10(P4.onset_to_imaging_min / 60); yv = P4.im2_nwu_pen_med
    ax = F.ax(0.55, 3.15, 2.85, 2.95); spine(ax, grid="both")
    gx, gy = np.meshgrid(np.linspace(-0.4, 1.4, 120), np.linspace(-13, 14, 120)); kd = gaussian_kde(np.vstack([x, yv]))(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
    ax.contour(gx, gy, kd, levels=np.linspace(kd.max() * 0.15, kd.max() * 0.9, 5), colors=[HAIR], linewidths=0.5)
    ax.axhline(4, color=INK3, lw=0.45, ls=(0, (2, 1.5))); ax.text(1.38, 4.4, "water-laden ≥ 4%", fontsize=4.9, color=INK3, ha="right")
    ax.scatter(x, yv, s=5 + P4.pen_cov_ml / 7, c=P4.lost_pct.clip(0, 60), cmap=RISK, vmin=0, vmax=60, edgecolors=INK2, linewidths=0.3, zorder=3)
    tk = [0.5, 1, 2, 4, 8, 16]; ax.set_xticks(np.log10(tk)); ax.set_xticklabels([f"{t:g}" for t in tk]); ax.set_xlim(-0.4, 1.4); ax.set_ylim(-13, 14)
    ax.set_xlabel("onset to CT (h, log scale)"); ax.set_ylabel("median penumbral NWU (%)")
    rho = pd.Series(x.values).rank().corr(pd.Series(yv.values).rank())
    ax.text(1.36, -12.3, f"Spearman ρ = {rho:.2f}  ·  n = {len(P4)}", fontsize=5.2, ha="right", color=INK2)
    at = F.ax(0.55, 2.72, 2.85, 0.36); xs = np.linspace(-0.4, 1.4, 200); k1 = gaussian_kde(x)(xs)
    at.fill_between(xs, 0, k1, color=TIME, alpha=0.35, lw=0); at.plot(xs, k1, color=TIME, lw=0.7); at.set_xlim(-0.4, 1.4); at.set_axis_off()
    ar = F.ax(3.45, 3.15, 0.36, 2.95); ys_ = np.linspace(-13, 14, 200); k2 = gaussian_kde(yv)(ys_)
    ar.fill_betweenx(ys_, 0, k2, color=WATER, alpha=0.3, lw=0); ar.plot(k2, ys_, color=WATER, lw=0.7); ar.set_ylim(-13, 14); ar.set_axis_off()
    F.cbar(RISK, Normalize(0, 60), 0.75, 6.48, 1.0, 0.05, "% of penumbra infarcted", [0, 30, 60]); F.t(2.05, 6.49, "size = penumbra volume", fontsize=5.0, color=INK3, va="center")

    F.head(4.2, 2.3, "c", "information", "Water carries far more prognostic information than time")
    ax = F.ax(5.15, 2.9, 1.9, 1.45); spine(ax, left=False, grid="x")
    data = [("Penumbral infarction", 25.76, 2.97), ("3-month mRS", 14.17, 1.87)]                     # F4
    for i, (nm, w_, t_) in enumerate(data):
        y = 1.6 - i * 1.25
        ax.barh(y + 0.22, w_, height=0.34, color=WATER, lw=0); ax.barh(y - 0.22, t_, height=0.34, color=TIME, lw=0)
        ax.text(w_ + 0.5, y + 0.22, f"{w_:.1f}", va="center", fontsize=5.6, fontweight="bold"); ax.text(max(t_, 3.84) + 0.5, y - 0.22, f"{t_:.1f}", va="center", fontsize=5.6, color=INK2); ax.plot([3.84, 3.84], [y - 0.42, y + 0.42], color=INF, lw=0.5, ls=(0, (2, 1.5)), zorder=3)
        ax.text(-0.8, y + 0.22, "water", ha="right", va="center", fontsize=5.4, color=WATER, fontweight="bold"); ax.text(-0.8, y - 0.22, "time", ha="right", va="center", fontsize=5.4, color=TIME, fontweight="bold")
        ax.text(0, y + 0.55, nm.upper(), fontsize=4.8, color=INK3, fontweight="bold", va="center")
        ax.text(29.5, y - 0.22, f"{w_ / t_:.1f}×", fontsize=7.5, fontweight="bold", color=INK, ha="right", va="center")
    ax.text(4.2, -0.38, "dashed: P = 0.05", fontsize=4.7, color=INF)
    ax.set_xlim(0, 30); ax.set_ylim(-0.5, 2.3); ax.set_yticks([]); ax.set_xlabel("likelihood-ratio χ² (1 df, n = 67)")

    F.head(4.2, 4.75, "d", "mutually adjusted", "Both in one model: odds ratio per SD")
    rows = [{"group": "penumbral infarction"},
            {"label": "Water", "est": 3.013, "lo": 1.907, "hi": 4.760, "color": WATER},
            {"label": "Time from onset", "est": 1.293, "lo": 1.029, "hi": 1.625, "color": TIME},
            {"group": "3-month mRS"},
            {"label": "Water", "est": 3.074, "lo": 1.644, "hi": 5.750, "color": WATER},
            {"label": "Time from onset", "est": 1.268, "lo": 0.817, "hi": 1.970, "color": TIME}]
    est_axes(F, 5.3, 5.2, 0.75, 1.0, rows, (0.7, 6.5), [1, 2, 4], "OR per SD", ci_x=6.15, lab_x=5.25)
    F.t(4.25, 6.6, "Wake-up stroke (onset unknown, n = 40): OR 1.09 per +2% water (1.03–1.16), P = 0.004", fontsize=4.9, color=INK3)
    F.save("Figure4_tissue_clock")


# ================================================================== FIGURE 5
def fig5():
    F = Fig(7.25)
    F.head(0.05, 0.06, "a", "not a write-off", "Water-laden penumbra survives fast, complete reperfusion (eTICI 3, ≤ 2 h; three cases by a fixed rule)")
    tw = 1.05
    for i, s in enumerate(ROLE("fig5")):
        dd = case(s); jm = main_slice(dd); e = sl(dd, jm); b = lesionbox(e); I = info(s); x0 = 0.1 + i * (2 * tw + 0.04 + 0.32)
        a1 = F.ax(x0, 0.5, tw, tw); tile(a1, e, b, "nwu", outline="white"); a2 = F.ax(x0 + tw + 0.04, 0.5, tw, tw); tile(a2, e, b, "fate")
        lab(a1, f"water {I.im2_nwu_pen_med:+.1f}%", fs=5.4, bold=True); lab(a2, f"{100 * I.lost:.0f}% infarcted", fs=5.4, bold=True)
        F.t(x0, 1.62, f"{I.delay_h:.1f} h CT → reperfusion  ·  mRS {int(I.mrs90)}", fontsize=5.1, color=INK2)
    F.cbar(NWU_DIV, NWU_NORM, 0.15, 1.95, 1.0, 0.05, "Net water uptake (%)", [-8, 0, 6, 12]); F.key(1.6, 1.97, [(SAVED, "saved"), (INF, "infarcted"), (CORE, "core")], dx=0.62)

    F.head(0.05, 2.4, "b", "no point of no return", "Of every 100 penumbral voxels, how many survive? (eTICI 3 within 2 h, n = 39)")
    G4 = pd.DataFrame({"lab": ["< −2", "−2 to 0", "0 to 2", "2 to 4", "4 to 8", "≥ 8"],            # paper2_expansion_G.csv G4
                       "pct": [5.54, 6.25, 6.81, 7.38, 8.46, 10.45], "lo": [2.89, 3.39, 3.84, 3.94, 4.52, 5.43], "hi": [9.19, 10.21, 11.17, 12.11, 13.23, 16.04]})
    for i, r in G4.iterrows():
        x0 = 0.12 + i * 0.6; a = F.ax(x0, 2.95, 0.52, 0.52); a.set_xlim(0, 10); a.set_ylim(0, 10); a.set_axis_off(); a.set_aspect("equal")
        ninf = int(round(r.pct))
        for k in range(100):
            rr_, cc_ = divmod(k, 10); a.add_patch(Rectangle((cc_ + 0.08, rr_ + 0.08), 0.84, 0.84, fc=INF if k < ninf else SAVED, ec="none", alpha=1 if k < ninf else 0.85))
        F.t(x0 + 0.26, 3.52, f"{100 - ninf}", fontsize=8, fontweight="bold", ha="center", color=INK)
        F.t(x0 + 0.26, 3.69, "saved", fontsize=4.8, ha="center", color=INK3)
        F.t(x0 + 0.26, 3.82, f"{r.pct:.0f}% ({r.lo:.0f}–{r.hi:.0f})", fontsize=4.7, ha="center", color=INF)
        F.t(x0 + 0.26, 2.9, r.lab, fontsize=5.3, ha="center", va="bottom", fontweight="bold", color=WATER_SEQ(0.35 + 0.12 * i))
    F.t(0.12, 4.0, "columns: voxel net water uptake (%) · each square = 1% of penumbra · red: % infarcted (patient-bootstrap 95% CI)", fontsize=4.8, color=INK3)

    F.head(3.95, 2.4, "c", "time still matters", "Infarction rises with delay at any water level (observed, n = 65)")
    DL = rd("fd_curve_delay.csv"); ax = F.ax(4.35, 2.95, 1.9, 1.45); spine(ax, grid="y")
    for wv, c, lb, dx in [("NWU < 4%", WATER_SEQ(0.45), "water < 4%", -0.06), ("NWU >= 4%", WATER_SEQ(0.95), "water ≥ 4%", 0.06)]:
        s = DL[DL.water == wv].sort_values("bin"); xx = s.bin.values.astype(float) + dx
        ax.plot(xx, s.pct, color=c, lw=1.3, zorder=3)
        for xk, (_, r) in zip(xx, s.iterrows()):
            capsule(ax, xk, r.pct, r.lo, r.hi, c, horizontal=False, ms=4.2)
        ax.text(2.2, s.pct.values[-1], lb, color=c, fontsize=5.5, fontweight="bold", va="center")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["< 1.5", "1.5–2.5", "≥ 2.5"]); ax.set_xlim(-0.3, 2.15); ax.set_ylim(0, 34)
    ax.set_xlabel("CT to reperfusion (h)"); ax.set_ylabel("% of penumbra infarcted")
    for i, (t, c) in enumerate([("adjusted OR per hour", INK2), ("water < 4%   1.54 (1.17–2.02)", WATER_SEQ(0.45)), ("water ≥ 4%   1.44 (1.17–1.78)", WATER_SEQ(0.95)), ("interaction P = 0.42", INK3)]):   # G1
        ax.text(-0.22, 33 - i * 2.6, t, fontsize=5.0, color=c, fontweight="bold" if i in (0,) else None, va="top")

    F.head(0.05, 4.75, "d", "each patient", "Delay and tissue lost (eTICI 2c–3); size = penumbra volume")
    D5 = PATS[PATS.tici.isin(["2c", "3"]) & PATS.delay_h.between(0, 8)]; ax = F.ax(0.5, 5.25, 2.95, 1.45); spine(ax, grid="y")
    f = lambda v: np.sqrt(np.clip(v, 0, None))
    for msk, c, lb in [(D5.im2_nwu_pen_med < 4, WATER_SEQ(0.45), "water < 4%"), (D5.im2_nwu_pen_med >= 4, WATER_SEQ(0.95), "water ≥ 4%")]:
        q = D5[msk]; ax.scatter(q.delay_h, f(q.lost_pct), s=4 + q.pen_cov_ml / 7, color=c, alpha=0.85, edgecolors="white", linewidths=0.4, zorder=3, label=f"{lb} (n = {len(q)})")
    tk = [0, 1, 5, 10, 25, 50, 100]; ax.set_yticks(f(np.array(tk))); ax.set_yticklabels([str(t) for t in tk]); ax.set_ylim(0, 10); ax.set_xlim(0, 6.2)
    ax.set_xlabel("CT to reperfusion (h)"); ax.set_ylabel("% infarcted"); ax.legend(loc="upper right", fontsize=5.0, handletextpad=0.2, markerscale=0.8, borderaxespad=0)

    F.head(3.95, 4.75, "e", "cost of delay", "Penumbra lost per extra 30 min (g-computation)")
    rows = [{"label": "Water < 4%", "est": 1.89, "lo": 0.43, "hi": 4.48, "color": WATER_SEQ(0.45)},             # G1
            {"label": "Water ≥ 4%", "est": 2.29, "lo": 0.59, "hi": 4.43, "color": WATER_SEQ(0.95)}]
    est_axes(F, 4.9, 5.35, 1.4, 0.55, rows, (0, 5), [0, 1, 2, 3, 4, 5], "mL per 100 mL of penumbra", log=False, ref=0, ci_x=6.4, lab_x=4.85, unit="mL (95% CI)")
    F.save("Figure5_not_a_write_off")


# ================================================================== FIGURE 6
def fig6():
    F = Fig(6.95); sid = ROLE("fig6")[0]; dd = case(sid); jm = main_slice(dd); e = sl(dd, jm); b = brainbox(e); I = info(sid)
    F.head(0.05, 0.06, "a", "focal swelling", "CSF squeezed out of the penumbra (illustrative case, chosen by eye)")
    a1 = F.ax(0.1, 0.5, 1.6, 1.6); tile(a1, e, b, "csf"); cont(a1, e["pen"], b, SWELL, 0.8)
    mxl = float(np.atleast_1d(e["midx"])[0]); a1.axvline(mxl - b[2], color="white", lw=0.5, ls=(0, (3, 2))); lab(a1, "NCCT · CSF < 15 HU", fs=5.0); lab(a1, "— penumbra", loc="bl", fs=5.0, color=SWELL)
    hz = 22; sws = smooth_in(e["sw15"], e["pen"], 3.0); dbr = ndi.distance_transform_edt(e["brain"]); okz = e["pen"] & (dbr > 8) & (dbr < 26); sws[~(okz if okz.sum() > 50 else e["pen"])] = np.nan
    iy, ix = np.unravel_index(np.nanargmax(sws), sws.shape); mx = int(round(2 * mxl - ix))
    for k, (zx, c, t, flip, yy) in enumerate([(ix, SWELL, "ischaemic", False, 0.5), (mx, WATER, "mirror (flipped)", True, 1.34)]):
        zz = (iy - hz, iy + hz, zx - hz, zx + hz); az = F.ax(1.95, yy, 0.76, 0.76); img = comp(e, zz, "csf")
        az.imshow(img[:, ::-1] if flip else img, interpolation="bilinear"); az.set_xticks([]); az.set_yticks([])
        for s_ in az.spines.values():
            s_.set_edgecolor(c); s_.set_linewidth(1.3)
        cs_ = crop(e["csf"].astype(float), zz, 0); br_ = crop(e["brain"].astype(float), zz, 0) > 0
        lab(az, f"{t}", fs=4.8); lab(az, f"CSF {100 * cs_[br_].mean():.0f}%", loc="bl", fs=5.4, bold=True)
        a1.add_patch(Rectangle((zx - b[2] - hz, iy - b[0] - hz), 2 * hz, 2 * hz, fill=False, ec=c, lw=0.9))
    F.t(2.83, 0.55, "Swelling score", fontsize=5.8, fontweight="bold", color=SWELL)
    F.t(2.83, 0.72, "CSF % on the mirror\nminus CSF % on the\nischaemic side, in a\n15 mm window.\n\n> 0 = CSF effaced", fontsize=5.1, color=INK2, linespacing=1.3)
    F.t(2.83, 1.85, f"this case: water {I.im2_nwu_pen_med:+.1f}%\n{100 * I.lost:.0f}% of penumbra infarcted", fontsize=4.9, color=INK3, linespacing=1.3)
    a4 = F.ax(3.75, 0.5, 1.6, 1.6); tile(a4, e, b, "sw", outline=INF); lab(a4, "swelling score · final infarct", fs=5.0)
    F.cbar(SW_DIV, SW_NORM, 3.85, 2.25, 1.4, 0.05, "swelling score (points)", [-20, 0, 15, 30])

    F.head(5.5, 0.06, "b", "swelling × water", "Two separate gradients")
    S6 = rd("fd3_surface_sw_nwu.csv"); xe6 = np.arange(-25, 40, 5.0); ye6 = np.arange(-6, 15, 2.0); Z6, _, _ = surface_grid(S6, xe6, ye6, nmin=20)
    ax = F.ax(5.9, 0.5, 1.2, 1.6); landscape(ax, Z6, xe6, ye6, np.arange(6, 37, 3), [10, 15, 20, 25, 30])
    ax.set_xlabel("swelling score"); ax.set_ylabel("voxel NWU (%)"); ax.set_xticks([-20, 0, 20]); ax.set_yticks([-4, 0, 4, 8, 12]); ax.set_xlim(-22.5, 32.5); ax.set_ylim(-5, 13)
    F.cbar(RISK, Normalize(6, 36), 5.95, 2.45, 1.1, 0.05, "% of penumbra infarcted", [10, 20, 30])

    F.head(0.05, 2.95, "c", "robustness", "Swelling OR per +10 points across ten specifications (all adjusted for water and four perfusion maps)")
    R = ["10 mm", "15 mm", "20 mm", "< 10 HU", "< 15 HU", "< 20 HU", "All penumbra", "No hypodensity (NWU < 2%)", "High blood volume (rCBV ≥ 1)", "Cortical, sulcal CSF only",
         "Good midline symmetry only", "Atrophy asymmetry adjusted"]
    specs = [dict(est=1.196, lo=1.104, hi=1.296, rows=[1, 4, 6]),            # K_swelling ref (= J1)
             dict(est=1.197, lo=1.122, hi=1.276, rows=[0, 4, 6]), dict(est=1.212, lo=1.098, hi=1.338, rows=[2, 4, 6]),          # K4
             dict(est=1.224, lo=1.119, hi=1.338, rows=[1, 4, 6, 10]), dict(est=1.195, lo=1.107, hi=1.289, rows=[1, 4, 6, 11]),  # K5, K6
             dict(est=1.131, lo=1.021, hi=1.253, rows=[1, 4, 7]), dict(est=1.177, lo=1.074, hi=1.290, rows=[1, 4, 8]),           # K1, K2
             dict(est=1.137, lo=0.975, hi=1.325, rows=[1, 4, 9]),                                                               # K3
             dict(est=1.350, lo=1.187, hi=1.534, rows=[0 + 1, 3, 6]), dict(est=1.056, lo=0.991, hi=1.125, rows=[1, 5, 6])]       # L
    spec_curve(F, 2.35, 3.35, 2.85, 1.15, 1.55, specs, R, {"window": (0, 2), "CSF cut-off": (3, 5), "tissue": (6, 9), "checks": (10, 11)},
               (0.95, 1.6), [1, 1.2, 1.4], "OR per +10", color=SWELL)
    F.t(5.2, 3.35, "hollow = 95% CI includes 1", fontsize=4.8, color=INK3, ha="right")

    F.head(5.45, 2.95, "d", "regional water", "Neighbourhood water predicts fate")
    ax = F.ax(5.55, 3.4, 1.5, 1.5); bb = lesionbox(e, 20, 150); ax.imshow(comp(e, bb, "nwu"), interpolation="bilinear"); ax.set_xticks([]); ax.set_yticks([]); [s_.set_visible(False) for s_ in ax.spines.values()]
    cy_, cx_ = [int(v) for v in ndi.center_of_mass(e["pen"])]; mm = float(np.atleast_1d(e["zooms"])[0])
    ax.add_patch(Wedge((cx_ - bb[2], cy_ - bb[0]), 20 / mm, 0, 360, width=10 / mm, fc=(1, 1, 1, 0.28), ec="white", lw=0.8))
    ax.add_patch(Rectangle((cx_ - bb[2] - 4.5, cy_ - bb[0] - 4.5), 9, 9, fc="white", ec=INK, lw=0.5)); lab(ax, "spot · 10–20 mm ring", fs=4.9)
    rows = [{"label": "Own 9 × 9 spot", "est": 1.0138, "lo": 1.0067, "hi": 1.0210},      # H_voxel H3
            {"label": "10–20 mm ring", "est": 1.0946, "lo": 1.0401, "hi": 1.1521}]
    est_axes(F, 6.05, 5.35, 0.55, 0.5, rows, (0.98, 1.18), [1, 1.1], "OR per +2% water", lab_x=6.0, fs=5.4)
    F.t(5.45, 6.2, "spot: 1.01 (1.01–1.02)\nring: 1.09 (1.04–1.15)", fontsize=5.0, color=INK2, linespacing=1.4)
    F.t(5.45, 6.55, "both in one model with all\nperfusion maps", fontsize=4.8, color=INK3, linespacing=1.3)
    F.save("Figure6_swelling_and_regional_water")


import traceback
for fn in [fig1, fig2, fig3, fig4, fig5, fig6]:
    try:
        fn()
    except Exception:
        print("FAILED", fn.__name__, flush=True); traceback.print_exc()
print("done")
