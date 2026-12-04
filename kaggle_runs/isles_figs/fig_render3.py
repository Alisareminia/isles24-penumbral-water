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
def forest(ax, rows, lim, ticks, xlabel, colx=1.05, fs=6.2, log=True, zebra=True, ci_col=True, pcol=None, sq=True, zx0=-1.0, zx1=None, ref=1, head="OR (95% CI)"):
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
        ax.text(colx, n - 0.35, head, transform=tr, ha="left", va="bottom", fontsize=fs - 0.4, color=INK3, fontweight="bold")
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


# ================================================================== v3 design layer (inch-based layout)
from matplotlib.patches import Wedge
from scipy.stats import gaussian_kde
RISK = LinearSegmentedColormap.from_list("risk", ["#FBF7F1", "#F7E1C4", "#F2B98C", "#E78560", "#D2503F", "#A42A3A", "#6B1838", "#35102A"])
SKY_L, VERM_XL = "#DCEEF9", "#FBE3DD"
r3 = lambda f: pd.read_csv(find(f)[0])
rs = np.random.default_rng(11)


class Fig:
    def __init__(self, h):
        self.h = h; self.f = plt.figure(figsize=(W, h))

    def ax(self, x, y, w, h):                       # inches from the top-left; y = top edge
        return self.f.add_axes([x / W, 1 - (y + h) / self.h, w / W, h / self.h])

    def t(self, x, y, s, **k):
        k.setdefault("fontsize", 6.0); k.setdefault("color", INK); k.setdefault("va", "top")
        return self.f.text(x / W, 1 - y / self.h, s, **k)

    def panel(self, x, y, letter, title=None, sub=None):
        self.t(x, y - 0.01, letter, fontsize=9, fontweight="bold")
        if title:
            self.t(x + 0.17, y, title, fontsize=6.9, fontweight="bold")
        if sub:
            self.t(x + 0.17, y + 0.13, sub, fontsize=5.7, color=INK3)

    def line(self, xs, ys, **k):
        self.f.lines.append(plt.Line2D([x / W for x in xs], [1 - y / self.h for y in ys], transform=self.f.transFigure, **k))

    def rect(self, x, y, w, h, **k):
        p = FancyBboxPatch((x / W, 1 - (y + h) / self.h), w / W, h / self.h, transform=self.f.transFigure, **k); self.f.patches.append(p)

    def chips(self, x, y, items, dx=1.1, fs=5.7):
        for i, (c, t) in enumerate(items):
            self.rect(x + i * dx, y - 0.035, 0.09, 0.07, boxstyle="square,pad=0", fc=c, ec="none")
            self.t(x + i * dx + 0.12, y, t, fontsize=fs, color=INK2, va="center")

    def cbar(self, im, x, y, w, h, label, ticks=None, orient="horizontal"):
        cax = self.ax(x, y, w, h); cb = self.f.colorbar(im, cax=cax, orientation=orient, ticks=ticks)
        cb.outline.set_linewidth(0.3); cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1, width=0.4)
        cb.set_label(label, fontsize=5.7, labelpad=2); return cb

    def stats(self, x, y, items, dx=0.56, dy=0.36):
        for j, (kk, vv) in enumerate(items):
            xx, yy = x + (j % 2) * dx, y + (j // 2) * dy
            self.t(xx, yy, kk, fontsize=5.5, color=INK3); self.t(xx, yy + 0.11, vv, fontsize=7.2, fontweight="bold")

    def badge(self, x, y, m, w=0.98, h=0.2):
        self.rect(x, y, w, h, boxstyle="round,pad=0,rounding_size=0.004", fc=MRS7[m], ec="none")
        self.t(x + w / 2, y + h / 2, f"mRS {m} at 3 months", fontsize=5.9, fontweight="bold", ha="center", va="center", color="white" if m in (0, 1, 5, 6) else INK)

    def save(self, name):
        save(self.f, name)


def main_slice(d):
    n = d["ncct"].shape[0]; return int(np.argmax([(d["pen"][j] | d["final"][j]).sum() for j in range(n)]))


def slice_order(d):
    n = d["ncct"].shape[0]; return sorted(range(n), key=lambda j: int(d["slices"][j])) if "slices" in d else list(range(n))


def zstep(d):
    z = np.atleast_1d(d["zooms"]); return float(z[2]) if z.size > 2 else None


def fate_pct(e):
    return 100 * (e["pen"] & e["final"]).sum() / max(e["pen"].sum(), 1)


def surface_grid(df, xe, ye, sig=1.0, nmin=15):
    nx, ny = len(xe) - 1, len(ye) - 1; IW = np.zeros((ny, nx)); Wt = np.zeros((ny, nx)); NP = np.zeros((ny, nx))
    for r in df.itertuples():
        IW[int(r.yb), int(r.xb)] = r.iw; Wt[int(r.yb), int(r.xb)] = r.w; NP[int(r.yb), int(r.xb)] = r.n_pat
    Z = 100 * ndi.gaussian_filter(IW, sig) / np.maximum(ndi.gaussian_filter(Wt, sig), 1e-9)
    return np.ma.masked_where(NP < nmin, Z), IW, Wt


def heat(ax, Z, xe, ye, vmin, vmax, levels, fmt="%d%%"):
    im = ax.pcolormesh(xe, ye, Z, cmap=RISK, vmin=vmin, vmax=vmax, shading="flat", rasterized=True, lw=0)
    xc, yc = (np.array(xe[:-1]) + np.array(xe[1:])) / 2, (np.array(ye[:-1]) + np.array(ye[1:])) / 2
    cs = ax.contour(xc, yc, Z, levels=levels, colors="white", linewidths=0.55, alpha=0.95)
    cl = ax.clabel(cs, fmt=fmt, fontsize=5.0, inline=True, inline_spacing=2)
    for t_ in cl:
        t_.set_path_effects([pe.withStroke(linewidth=1.2, foreground="#00000055")]); t_.set_color("white")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=2)
    return im


def rain(ax, groups, xlim, label_x=True):
    for vals, c, lab, y in groups:
        v = np.clip(vals[np.isfinite(vals)], *xlim)
        if len(v) < 10:
            continue
        xs = np.linspace(*xlim, 400); k = gaussian_kde(v, bw_method=0.22)(xs); k = k / k.max() * 0.5
        ax.fill_between(xs, y, y + k, color=c, alpha=0.55, lw=0, zorder=2); ax.plot(xs, y + k, color=c, lw=0.7, zorder=3)
        sub = rs.choice(v, min(len(v), 260), replace=False)
        ax.scatter(sub, y - 0.1 - rs.uniform(0, 0.22, len(sub)), s=1.0, color=c, alpha=0.55, lw=0, zorder=2, rasterized=True)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([q1, q3], [y - 0.02] * 2, color=INK, lw=1.3, solid_capstyle="butt", zorder=4)
        ax.plot(med, y - 0.02, "o", ms=3.2, mfc="white", mec=INK, mew=0.7, zorder=5)
        ax.text(xlim[0] + 0.3, y + 0.42, f"{lab}", ha="left", va="center", fontsize=5.6, color=c, fontweight="bold")
        ax.text(xlim[0] + 0.3, y + 0.27, f"median {med:+.1f}%  ·  {len(v):,} voxels", ha="left", va="center", fontsize=5.0, color=INK3)
    ax.axvline(0, color=HAIR, lw=0.5, zorder=0)
    ax.set_xlim(*xlim); ax.set_yticks([]); ax.spines[["top", "right", "left"]].set_visible(False); ax.spines["bottom"].set_position(("outward", 2))
    if not label_x:
        ax.set_xticklabels([])


def sqrt_y(ax, ticks):
    ax.set_yscale("function", functions=(lambda v: np.sqrt(np.clip(v, 0, None)), lambda v: np.square(v)))
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()


PATS = r3("fd3_patients.csv"); PATS["lost_pct"] = 100 * PATS.lost_frac


# ================================================================== FIGURE 1
F = Fig(6.55); sid = ROLE("fig1")[0]; d = case(sid); jm = main_slice(d); e = sl(d, jm); b = box(e); I = info(sid)
F.panel(0.05, 0.06, "a", "Multimodal admission imaging, follow-up MRI and voxel-wise penumbral fate", "One patient (eTICI 3), same axial slice in every modality")
kinds = [("ct", "Admission NCCT"), ("tmax", "CTP Tmax"), ("rcbf", "CTP rCBF"), ("masks", "Core and penumbra"), ("nwu", "Net water uptake"), ("dwi", "Follow-up DWI"), ("fate", "Penumbral fate")]
tw, gp, x0, yt = 0.97, 0.03, 0.08, 0.72; ims = {}; axs = []
for i, (k, t) in enumerate(kinds):
    ax = F.ax(x0 + i * (tw + gp), yt, tw, tw); axs.append(ax); ims[k] = show(ax, e, b, k)
    F.t(x0 + i * (tw + gp) + tw / 2, yt - 0.04, t, ha="center", va="bottom", fontsize=6.0)
scalebar(axs[0], e, b)
for (i0, i1, lab, c) in [(0, 4, "Admission: NCCT + CT perfusion", NAVY), (5, 5, "Follow-up MRI", INK2), (6, 6, "Outcome map", VERM)]:
    xa, xb_ = x0 + i0 * (tw + gp) + 0.02, x0 + i1 * (tw + gp) + tw - 0.02
    F.line([xa, xb_], [0.5, 0.5], color=c, lw=0.9); F.line([xa, xa], [0.5, 0.55], color=c, lw=0.9); F.line([xb_, xb_], [0.5, 0.55], color=c, lw=0.9)
    F.t((xa + xb_) / 2, 0.47, lab, ha="center", va="bottom", fontsize=5.7, color=c, fontweight="bold")
yl = yt + tw + 0.1
F.cbar(ims["tmax"], x0 + 1 * (tw + gp) + 0.1, yl, tw - 0.2, 0.05, "Tmax (s)", [4, 10, 20])
F.cbar(ims["rcbf"], x0 + 2 * (tw + gp) + 0.1, yl, tw - 0.2, 0.05, "rCBF", [0, 0.3, 0.6, 1.2])
F.cbar(ims["nwu"], x0 + 4 * (tw + gp) + 0.1, yl, tw - 0.2, 0.05, "NWU (%)", [-8, 0, 6, 12])
xm = x0 + 3 * (tw + gp) + 0.06; F.chips(xm, yl + 0.03, [(AMB, "penumbra")]); F.chips(xm, yl + 0.17, [(CORE, "core (rCBF < 30%)")])
xd = x0 + 5 * (tw + gp) + 0.08; F.line([xd, xd + 0.14], [yl + 0.03] * 2, color=VERM, lw=1.0); F.t(xd + 0.18, yl + 0.03, "final infarct", fontsize=5.7, color=INK2, va="center")
xf = x0 + 6 * (tw + gp) + 0.06
for i, it in enumerate(FATE_ITEMS):
    F.chips(xf, yl + 0.03 + i * 0.13, [it])

# b: measuring water
F.panel(0.05, 2.22, "b", "Measuring water: each voxel against its mirror")
mid = float(np.atleast_1d(e["midx"])[0]); hu = e["ncct"]
tis = e["brain"] & ~e["csf"] & (hu >= 15) & (hu <= 60)
pm = lambda cy, cx: (np.nanmean(np.where(tis, hu, np.nan)[cy - 4:cy + 5, cx - 4:cx + 5]), tis[cy - 4:cy + 5, cx - 4:cx + 5].mean())
smw = smooth_in(e["nwu"], e["pen"], 2.0); dist = ndi.distance_transform_edt(e["pen"]); best = None
cand = np.argwhere(e["pen"] & np.isfinite(smw) & (np.abs(smw - 8) < 3) & (dist >= 4))
cand = cand[np.argsort(-dist[tuple(cand.T)])] if len(cand) else cand
for cy, cx in cand[:600]:
    mx_ = int(round(2 * mid - cx))
    if not (6 <= mx_ < hu.shape[1] - 6):
        continue
    hi_, fi = pm(cy, cx); hm_, fm_ = pm(cy, mx_)
    if fi >= 0.85 and fm_ >= 0.85 and hm_ > 0 and 4 <= 100 * (1 - hi_ / hm_) <= 12:
        best = (cy, cx, mx_, hi_, hm_); break
if best is None:
    cy, cx = np.unravel_index(np.nanargmin(np.abs(np.where(e["pen"], smw, np.nan) - 8)), smw.shape); mx_ = int(round(2 * mid - cx)); best = (cy, cx, mx_, pm(cy, cx)[0], pm(cy, mx_)[0])
cy, cx, mx_, hu_i, hu_m = best; nwu_v = 100 * (1 - hu_i / hu_m); print("fig1b voxel", best, nwu_v, flush=True)
ab = F.ax(0.1, 2.52, 1.55, 1.55); under(ab, e, b, 0, 70); hz = 15
ab.axvline(mid - b[2], color="white", lw=0.6, ls=(0, (3, 2)), alpha=0.9)
for (xx, c) in [(cx, VERM), (mx_, NAVY)]:
    ab.add_patch(Rectangle((xx - b[2] - hz, cy - b[0] - hz), 2 * hz, 2 * hz, fill=False, ec=c, lw=1.0))
tag(ab, "midline", loc="bl", fs=5.2)
for k_, (xx, c, lab, hv, yy) in enumerate([(cx, VERM, "Ischaemic side", hu_i, 2.52), (mx_, NAVY, "Mirror side", hu_m, 3.35)]):
    ai = F.ax(1.78, yy, 0.72, 0.72); zb = (cy - hz, cy + hz + 1, xx - hz, xx + hz + 1); under(ai, e, zb, 0, 70)
    ai.add_patch(Rectangle((hz - 4.5, hz - 4.5), 9, 9, fill=False, ec="white", lw=0.9))
    for s_ in ai.spines.values():
        s_.set_visible(True); s_.set_edgecolor(c); s_.set_linewidth(1.4)
    F.t(2.6, yy + 0.12, lab, fontsize=5.9, color=c, fontweight="bold"); F.t(2.6, yy + 0.28, "9 × 9 tissue mean", fontsize=5.4, color=INK3)
    F.t(2.6, yy + 0.4, f"{hv:.1f} HU", fontsize=9.5, fontweight="bold", color=INK)
F.t(0.1, 4.22, f"NWU = 1 − HU(ischaemic) / HU(mirror) = 1 − {hu_i:.1f} / {hu_m:.1f} = {nwu_v:.1f}%", fontsize=6.6, color=INK)
F.t(0.1, 4.4, "Tissue voxels 15–60 HU only (CSF excluded); midline fitted per slice.", fontsize=5.6, color=INK3)

# c: fate across slices
F.panel(3.62, 2.22, "c", "Penumbral fate through the lesion", "Three slices of the same patient; % = share of penumbra infarcted")
oo = slice_order(d); zs = zstep(d); s0 = int(d["slices"][jm]) if "slices" in d else 0
for i, j in enumerate(oo[:3]):
    ej = sl(d, j); ax = F.ax(3.66 + i * 1.18, 2.65, 1.15, 1.15); show(ax, ej, box(ej), "fate")
    dz = (int(d["slices"][j]) - s0) if "slices" in d else 0
    tag(ax, (f"{dz * zs:+.0f} mm" if zs else f"slice {dz:+d}") if dz else "index slice", fs=5.4)
    tag(ax, f"{fate_pct(ej):.0f}% infarcted", loc="bl", fs=5.6, bold=True)
F.chips(3.68, 3.96, FATE_ITEMS, dx=1.18)

# d: pooled water distribution by fate
F.panel(0.05, 4.7, "d", "Infarcted penumbra carries more water", "All 143 patients; each patient weighted equally")
DF = r3("fd3_density_fate.csv"); ax = F.ax(0.45, 5.1, 3.35, 1.05); ax_style(ax)
for f_, c, lab in [(0, SKY, "penumbra saved"), (1, VERM, "penumbra infarcted")]:
    s = DF[DF.fate == f_].sort_values("x"); cdf = np.cumsum(s.dens.values) / s.dens.sum(); med = float(np.interp(0.5, cdf, s.x.values)); s = s[s.x.between(-14.6, 19.6)]; ax.fill_between(s.x, 0, s.dens, color=c, alpha=0.35, lw=0); ax.plot(s.x, s.dens, color=c, lw=1.0)
    ymax = float(s.dens.max())
    ax.plot([med, med], [0, ymax * 1.08], color=c, lw=0.7, ls=(0, (2, 1.5)))
    ax.text(med + (0.4 if f_ else -0.4), ymax * 1.12, f"{lab}\nmedian {med:+.1f}%", fontsize=5.5, color=c, ha="left" if f_ else "right", va="bottom", fontweight="bold", linespacing=1.15)
ax.set_xlim(-14.5, 19.5); ax.set_ylim(0, DF[DF.x.between(-14.6, 19.6)].dens.max() * 1.6); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("Voxel net water uptake (%)")

# e: cohort flow
F.panel(4.15, 4.7, "e", "Cohort (ISLES'24, two centres)")
ax = F.ax(4.2, 4.95, 2.95, 1.5); ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_axis_off()
def node(x, y, w, h, big, small, c):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=3", fc="white", ec=HAIR, lw=0.6))
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), 1.4, h, color=c, lw=0))
    ax.text(x - w / 2 + 4.5, y + 2, big, fontsize=8.5, fontweight="bold", color=c, va="bottom"); ax.text(x - w / 2 + 4.5, y - 1, small, fontsize=5.4, color=INK2, va="top")
node(50, 86, 62, 22, "149", "patients · Munich 100, Zurich 49", INK)
node(50, 52, 62, 22, "143", "penumbra and water measured · 32.3 M voxels", VERM)
node(24, 14, 46, 22, "124", "3-month mRS", NAVY); node(77, 14, 44, 22, "97", "eTICI 2c–3 reperfusion", NAVY)
for (xa, ya, xb2, yb2) in [(50, 75, 50, 63.5), (40, 41, 26, 25.5), (60, 41, 75, 25.5)]:
    ax.add_patch(FancyArrowPatch((xa, ya), (xb2, yb2), arrowstyle="-|>", mutation_scale=6, color=INK3, lw=0.6))
F.save("Figure1_imaging_pipeline")

# ================================================================== FIGURE 2
F = Fig(8.85)
F.panel(0.05, 0.06, "a", "Where the penumbra holds water, it infarcts", "Water map with the final infarct outlined (two slices), fate map and voxel water by fate; illustrative patients")
F.t(4.95, 0.42, "Voxel water in this patient's penumbra", fontsize=6.0, fontweight="bold", color=INK2)
tw = 1.1
for r_, s_ in enumerate(["sub-stroke0078", "sub-stroke0027"]):
    dd = case(s_); I = info(s_); y_ = 0.62 + r_ * (tw + 0.1); jm = main_slice(dd); oth = [j for j in slice_order(dd) if j != jm]
    jb = max(oth, key=lambda j: dd["pen"][j].sum()) if oth else jm
    for k_, (j, kind, lab) in enumerate([(jm, "nwu", "water · slice A"), (jb, "nwu", "water · slice B"), (jm, "fate", "fate · slice A")]):
        e = sl(dd, j); b = box(e); ax = F.ax(1.02 + k_ * (tw + 0.04), y_, tw, tw); im_ = show(ax, e, b, kind, pen_line=False)
        if kind == "nwu":
            imn = im_; contour(ax, e["final"], b, "#111111", 1.7); contour(ax, e["final"], b, "white", 0.7)
        tag(ax, lab, fs=5.3)
    F.t(0.1, y_ + 0.02, f"Patient {r_ + 1}", fontsize=7.0, fontweight="bold")
    for q, (kk, vv) in enumerate([("reperfusion", f"eTICI {I.tici}"), ("median water", f"{I.im2_nwu_pen_med:+.1f}%"), ("penumbra", f"{I.pen_cov_ml:.0f} mL"), ("infarcted", f"{100 * I.lost:.0f}%")]):
        F.t(0.1, y_ + 0.24 + q * 0.21, kk, fontsize=5.4, color=INK3); F.t(0.1, y_ + 0.34 + q * 0.21, vv, fontsize=6.6, fontweight="bold")
    allv = {f: np.concatenate([dd["nwu"][j][dd["pen"][j] & (dd["final"][j] == f) & np.isfinite(dd["nwu"][j])] for j in range(dd["ncct"].shape[0])]) for f in (False, True)}
    ax = F.ax(4.95, y_ + 0.08, 2.15, tw - 0.12)
    rain(ax, [(allv[False], SKY, "saved", 1.0), (allv[True], VERM, "infarcted", 0.0)], (-20, 25), label_x=(r_ == 1)); ax.set_ylim(-0.4, 1.6)
    if r_ == 1:
        ax.set_xlabel("Voxel net water uptake (%)")
yl = 0.62 + 2 * (tw + 0.1) + 0.02
F.cbar(imn, 1.12, yl + 0.02, tw - 0.2, 0.05, "NWU (%)", [-8, 0, 6, 12])
xk = 1.02 + tw + 0.04 + 0.06; F.line([xk, xk + 0.16], [yl + 0.05] * 2, color="white", lw=0.7, path_effects=[pe.withStroke(linewidth=1.9, foreground="#111111")])
F.t(xk + 0.2, yl + 0.05, "final infarct (DWI)", fontsize=5.6, color=INK2, va="center")
F.chips(1.02 + 2 * (tw + 0.04) + 0.06, yl + 0.05, FATE_ITEMS[:1]); F.chips(1.02 + 2 * (tw + 0.04) + 0.06, yl + 0.19, FATE_ITEMS[1:2])

# b: risk surface water x Tmax with marginals
yb0 = 3.45
F.panel(0.05, yb0, "b", "Risk of infarction across water and hypoperfusion", "Observed % of penumbra infarcted (voxel-weighted, lightly smoothed)")
S1 = r3("fd3_surface_nwu_tmax.csv"); xe = np.arange(-8, 15, 1.0); ye = np.r_[np.arange(6, 20, 1.0), 24]
Z, IW, Wt = surface_grid(S1, xe, ye)
axh = F.ax(0.55, yb0 + 0.95, 2.75, 2.0); im = heat(axh, Z, xe, ye, 5, 30, [10, 15, 20, 25])
axh.set_xlabel("Voxel net water uptake (%)"); axh.set_ylabel("Tmax (s)"); axh.set_yticks([6, 10, 14, 18, 24]); axh.set_xticks([-8, -4, 0, 4, 8, 12])
FC = r3("fd3_curve_fine.csv"); s = FC[(FC.group == "all") & FC.x.between(-7, 13)].sort_values("x")
axt = F.ax(0.55, yb0 + 0.42, 2.75, 0.48); ax_style(axt)
axt.fill_between(s.x, s.lo, s.hi, color=VERM, alpha=0.18, lw=0); axt.plot(s.x, s.pct, color=VERM, lw=1.2)
axt.set_xlim(-8, 14); axt.set_xticklabels([]); axt.set_ylim(5, 20); axt.set_yticks([10, 20]); axt.set_ylabel("All (%)", fontsize=5.4, labelpad=1)
axt.spines["bottom"].set_visible(False); axt.tick_params(axis="x", length=0)
axr = F.ax(3.36, yb0 + 0.95, 0.45, 2.0); ax_style(axr)
yc = (ye[:-1] + ye[1:]) / 2; rr = 100 * IW.sum(1) / Wt.sum(1)
axr.plot(rr, yc, color=INK2, lw=1.0); axr.plot(rr, yc, "o", ms=2.2, color=INK2, mec="white", mew=0.4)
axr.set_ylim(6, 24); axr.set_yticklabels([]); axr.set_xlim(0, 30); axr.set_xticks([0, 15, 30]); axr.set_xlabel("All (%)", fontsize=5.6)
axr.spines["left"].set_visible(False); axr.tick_params(axis="y", length=0)
F.cbar(im, 3.93, yb0 + 1.15, 0.06, 1.6, "Penumbra infarcted (%)", [5, 10, 20, 30], orient="vertical")

# c: within-patient dose-response, mean and per patient
F.panel(4.55, yb0, "c", "Within each patient's own penumbra", "Water quintiles defined inside each patient (n = 143)")
WP = rd("fd_within_patient.csv"); cq = [NAVY, "#6f86ad", GREY, "#e88b78", VERM]
ax = F.ax(4.95, yb0 + 0.5, 1.0, 2.2); ax_style(ax, grid=True)
ax.plot(WP.quintile, WP.pct, color=INK3, lw=0.8, zorder=2)
for i, r in WP.iterrows():
    ax.plot([r.quintile] * 2, [r.lo, r.hi], color=cq[i], lw=1.4, zorder=3, solid_capstyle="butt"); ax.plot(r.quintile, r.pct, "o", ms=5.5, color=cq[i], mec="white", mew=0.8, zorder=4)
    ax.text(r.quintile, r.hi + 0.6, f"{r.pct:.1f}", fontsize=5.4, ha="center", va="bottom", color=INK2)
ax.set_xticks(WP.quintile); ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"]); ax.set_xlim(0.5, 5.5); ax.set_ylim(0, 25)
ax.set_ylabel("Penumbra infarcted (%), mean"); ax.set_xlabel("Water quintile")
ax.text(3, 23.8, f"×{WP.pct.iloc[-1] / WP.pct.iloc[0]:.1f} from Q1 to Q5", ha="center", fontsize=5.8, fontweight="bold")
PP = r3("fd3_wp_patient.csv").pivot(index="subject_id", columns="q", values="pct").dropna()
ax = F.ax(6.4, yb0 + 0.5, 0.72, 2.2); ax_style(ax)
dlt = PP[4] - PP[0]; up, dn = (dlt > 1).sum(), (dlt < -1).sum(); eq = len(PP) - up - dn
for sid_, r in PP.iterrows():
    c = VERM if dlt[sid_] > 1 else NAVY if dlt[sid_] < -1 else GREY
    ax.plot([0, 1], [r[0], r[4]], color=c, lw=0.45, alpha=0.45 if c != GREY else 0.3, zorder=2 if c != GREY else 1)
for xx, col in [(0, 0), (1, 4)]:
    q1, md, q3 = np.percentile(PP[col], [25, 50, 75]); ax.plot([xx, xx], [q1, q3], color=INK, lw=2.2, solid_capstyle="butt", zorder=4); ax.plot(xx, md, "o", ms=3.5, mfc="white", mec=INK, mew=0.8, zorder=5)
sqrt_y(ax, [0, 1, 5, 10, 25, 50, 100]); ax.set_ylim(0, 100); ax.set_xlim(-0.25, 1.25); ax.set_xticks([0, 1]); ax.set_xticklabels(["Q1", "Q5"])
ax.set_ylabel("Per patient (%)", labelpad=1)
F.t(6.12, yb0 + 2.95, f"higher in Q5: {up} patients", fontsize=5.4, color=VERM, fontweight="bold"); F.t(6.12, yb0 + 3.07, f"lower: {dn} · within ±1 point: {eq}", fontsize=5.2, color=INK3)

# d: forest
yd = 7.0
F.panel(0.05, yd - 0.15, "d", "Odds of penumbral infarction per +2% water: every adjustment, setting and definition")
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
ax = F.ax(3.0, yd + 0.12, 1.7, 1.4); forest(ax, rows, (0.98, 1.17), [1, 1.05, 1.1, 1.15], "Odds ratio per +2% NWU (log scale)", colx=1.06, pcol=1.72, fs=5.9, zx0=-1.55, zx1=2.0)
F.save("Figure2_water_marks_dying_penumbra")

# ================================================================== FIGURE 3
def pair_row(F, roles, y, title_fn, items_fn, tw=1.08):
    for k, (role, x0, c) in enumerate(roles):
        s = ROLE(role)[0]; dd = case(s); jm = main_slice(dd); e = sl(dd, jm); b = box(e); I = info(s)
        a1 = F.ax(x0, y, tw, tw); im = show(a1, e, b, "nwu"); a2 = F.ax(x0 + tw + 0.04, y, tw, tw); show(a2, e, b, "fate")
        tag(a1, "water", fs=5.4); tag(a2, "fate", fs=5.4); xt = x0 + 2 * tw + 0.14
        F.t(xt, y + 0.0, title_fn(k), fontsize=6.7, fontweight="bold", color=c)
        F.stats(xt, y + 0.25, items_fn(I))
        if pd.notna(I.mrs90):
            F.badge(xt, y + tw - 0.2, int(I.mrs90))
    return im


F = Fig(7.05)
F.panel(0.05, 0.06, "a", "Two reperfused patients: water-laden share, tissue fate and 3-month outcome")
im = pair_row(F, [("fig3_low", 0.1, NAVY), ("fig3_high", 3.72, VERM)], 0.36, lambda k: ["Low water-laden share", "High water-laden share"][k],
              lambda I: [("water-laden", f"{100 * I.share:.0f}%"), ("median water", f"{I.im2_nwu_pen_med:+.1f}%"), ("penumbra", f"{I.pen_cov_ml:.0f} mL"), ("infarcted", f"{100 * I.lost:.0f}%")])
F.chips(0.12, 1.6, FATE_ITEMS, dx=1.1); F.cbar(im, 3.8, 1.56, 0.9, 0.05, "NWU (%)", [-8, 0, 6, 12])

F.panel(0.05, 2.0, "b", "3-month mRS by tertile of water-laden penumbra", "eTICI 2c–3, n = 86; water-laden = NWU ≥ 4%")
T = [("Low", "18–38%", 29, [41.38, 20.69, 6.90, 10.34, 10.34, 3.45, 6.90]), ("Middle", "39–49%", 28, [14.29, 28.57, 7.14, 14.29, 21.43, 3.57, 10.71]),
     ("High", "50–73%", 29, [0.0, 27.59, 17.24, 10.34, 13.79, 3.45, 27.59])]        # paper2_figure_data/fig1C_mrs_by_tertile.csv
ax = F.ax(0.95, 2.45, 3.3, 1.55); cum = []
for i, (lab, rng_, n_, m) in enumerate(T):
    y = 2 - i; left = 0; cc = [0]
    for kk, w in enumerate(m):
        ax.barh(y, w, left=left, height=0.52, color=MRS7[kk], edgecolor="white", lw=0.6)
        if w >= 6:
            ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=5.7, color="white" if kk in (0, 1, 5, 6) else INK)
        left += w; cc.append(left)
    cum.append((y, cc))
    ax.text(-1.5, y + 0.08, f"{lab} water", ha="right", va="center", fontsize=6.2, fontweight="bold", color=[NAVY, INK2, VERM][i])
    ax.text(-1.5, y - 0.18, f"{rng_} · n = {n_}", ha="right", va="center", fontsize=5.3, color=INK3)
for (y0_, c0), (y1_, c1) in zip(cum[:-1], cum[1:]):
    for kk in range(1, 7):
        ax.plot([c0[kk], c1[kk]], [y0_ - 0.26, y1_ + 0.26], color=INK3, lw=0.35, zorder=0)
for kk in range(7):
    ax.add_patch(Rectangle((kk * 100 / 7 + 0.8, 2.5), 100 / 7 - 1.6, 0.09, color=MRS7[kk], clip_on=False))
    ax.text((kk + 0.5) * 100 / 7, 2.7, str(kk), ha="center", va="center", fontsize=5.8)
ax.text(-1.5, 2.7, "mRS", ha="right", va="center", fontsize=5.8, fontweight="bold")
ax.set_xlim(0, 100); ax.set_ylim(-0.4, 2.8); ax.set_yticks([]); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Patients (%)")
ax.spines[["top", "right", "left"]].set_visible(False)

F.panel(4.6, 2.0, "c", "Every patient: share, tissue lost and outcome", "eTICI 2c–3; size = penumbra volume; colour = mRS as in b")
B = PATS[PATS.tici.isin(["2c", "3"]) & PATS.mrs90.notna()].sort_values("pen_cov_ml", ascending=False)
ax = F.ax(5.0, 2.45, 2.05, 1.55); ax_style(ax, grid=True)
ax.scatter(100 * B.share, B.lost_pct.clip(0, 100), s=3 + B.pen_cov_ml / 7, c=[MRS7[int(m)] for m in B.mrs90], edgecolors="white", linewidths=0.4, alpha=0.95, zorder=3)
sqrt_y(ax, [0, 1, 5, 10, 25, 50, 100]); ax.set_ylim(0, 100); ax.set_xlim(15, 75)
ax.set_xlabel("Water-laden share of penumbra (%)"); ax.set_ylabel("Penumbra infarcted (%)")
ax.text(0.02, 0.97, f"n = {len(B)}", transform=ax.transAxes, fontsize=5.5, color=INK3, va="top")
F.t(5.0, 4.47, "size:", fontsize=5.3, color=INK3)
for i, v in enumerate([50, 150, 300]):
    axk = F.ax(5.3 + i * 0.45, 4.37, 0.2, 0.2); axk.set_axis_off(); axk.set_xlim(-1, 1); axk.set_ylim(-1, 1)
    axk.scatter(0, 0, s=3 + v / 7, color=GREY, edgecolors="white", lw=0.4); F.t(5.5 + i * 0.45, 4.47, f"{v} mL", fontsize=5.2, color=INK3)

F.panel(0.05, 4.75, "d", "Water and a worse 3-month mRS")
rows = [{"label": "Per +2% water (+ core, penumbra)", "est": 1.3285, "lo": 1.0823, "hi": 1.6307, "p": 0.0066},       # I2-rob
        {"label": "Per +2% water, eTICI 2c–3", "est": 1.6562, "lo": 1.3019, "hi": 2.1068, "p": 4.0e-5},
        {"label": "Water ≥ 4% vs < 4%", "est": 2.2458, "lo": 1.0369, "hi": 4.8640, "p": 0.040},
        {"label": "Per +10% water-laden share, eTICI 2c–3", "est": 2.3738, "lo": 1.5583, "hi": 3.6161, "p": 5.7e-5}]   # N1
ax = F.ax(2.2, 5.2, 0.9, 1.35); forest(ax, rows, (0.8, 5.5), [1, 2, 4], "Common OR (ordinal mRS)", colx=1.08, pcol=1.98, fs=5.9, zx0=-2.37, zx1=2.35)

F.panel(4.6, 4.75, "e", "About 40% runs through tissue that dies")
ax = F.ax(4.65, 5.05, 2.5, 1.85); ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.set_axis_off()
nodes = {"w": (15, 22, "Water-laden\npenumbra", VERM), "i": (50, 50, "Penumbral\ninfarction", AMB), "m": (85, 22, "3-month\nmRS", NAVY)}
for k_, (x, y, t, c) in nodes.items():
    ax.add_patch(FancyBboxPatch((x - 13, y - 8), 26, 16, boxstyle="round,pad=0,rounding_size=2.2", fc="white", ec=HAIR, lw=0.6))
    ax.add_patch(Rectangle((x - 13, y - 8), 1.8, 16, color=c, lw=0))
    ax.text(x + 0.9, y, t, ha="center", va="center", fontsize=6.0, fontweight="bold", linespacing=1.1)
ax.add_patch(FancyArrowPatch((22, 31), (39, 46), arrowstyle="-|>", mutation_scale=8, color=INK, lw=0.8))
ax.add_patch(FancyArrowPatch((61, 46), (78, 31), arrowstyle="-|>", mutation_scale=8, color=INK, lw=0.8))
ax.add_patch(FancyArrowPatch((28.5, 22), (71.5, 22), arrowstyle="-|>", mutation_scale=8, color=GREY, lw=0.8, ls=(0, (3, 2))))
ax.text(50, 24.5, "direct  OR 1.31 (0.89–2.15)", ha="center", fontsize=5.5, color=INK3)
ax.text(50, 8, "total  OR 1.55 (1.05–2.64) per +10% share", ha="center", fontsize=5.6, color=INK2)
ax.text(50, 0.5, "39% mediated (95% CI 10% to >100%), P = 0.002", ha="center", fontsize=6.1, fontweight="bold")  # H5
F.save("Figure3_water_and_disability")

# ================================================================== FIGURE 4
F = Fig(6.65)
F.panel(0.05, 0.06, "a", "Same clock, different tissue: two patients imaged 1–3 h after onset")
im = pair_row(F, [("fig4_low", 0.1, NAVY), ("fig4_high", 3.72, VERM)], 0.36, lambda k: ["Low water", "High water"][k],
              lambda I: [("onset to CT", f"{I.onset_to_imaging_min / 60:.1f} h"), ("median water", f"{I.im2_nwu_pen_med:+.1f}%"), ("penumbra", f"{I.pen_cov_ml:.0f} mL"), ("infarcted", f"{100 * I.lost:.0f}%")])
F.chips(0.12, 1.6, FATE_ITEMS, dx=1.1); F.cbar(im, 3.8, 1.56, 0.9, 0.05, "NWU (%)", [-8, 0, 6, 12])

F.panel(0.05, 2.0, "b", "Water is not a clock", "Each dot = one patient with known onset; colour = % of penumbra infarcted")
P4 = PATS.dropna(subset=["onset_to_imaging_min"]); P4 = P4[P4.im2_nwu_pen_med.between(-12, 15)]
x = P4.onset_to_imaging_min / 60; yv = P4.im2_nwu_pen_med
ax = F.ax(0.55, 2.95, 2.75, 3.0); ax_style(ax, grid=True)
ax.axhline(4, color=INK3, lw=0.5, ls=(0, (2, 2))); ax.text(17.5, 4.3, "water-laden ≥ 4%", fontsize=5.2, color=INK3, ha="right", va="bottom")
sc = ax.scatter(x, yv, s=4 + P4.pen_cov_ml / 6, c=P4.lost_pct.clip(0, 60), cmap=RISK, vmin=0, vmax=60, edgecolors=INK2, linewidths=0.3, zorder=3)
ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16"]); ax.minorticks_off(); ax.set_xlim(0.45, 22)
ax.set_xlabel("Onset to CT (h, log scale)"); ax.set_ylabel("Median penumbral NWU (%)"); ax.set_ylim(-12.5, 13)
rho = pd.Series(x.values).rank().corr(pd.Series(yv.values).rank())
ax.text(0.97, 0.03, f"Spearman ρ = {rho:.2f}\nn = {len(P4)}", transform=ax.transAxes, fontsize=5.6, ha="right", va="bottom", color=INK2)
axt = F.ax(0.55, 2.45, 2.75, 0.42); axt.hist(np.log10(x), bins=np.linspace(np.log10(0.45), np.log10(22), 22), color=GREY, alpha=0.7, lw=0)
axt.set_xlim(np.log10(0.45), np.log10(22)); axt.set_axis_off()
axr = F.ax(3.35, 2.95, 0.42, 3.0); hb_ = np.linspace(-12.5, 13, 24)
axr.hist(yv[yv < 4], bins=hb_, orientation="horizontal", color=NAVY, alpha=0.75, lw=0); axr.hist(yv[yv >= 4], bins=hb_, orientation="horizontal", color=VERM, alpha=0.85, lw=0)
axr.set_ylim(-12.5, 13); axr.set_axis_off()
F.cbar(sc, 0.75, 6.3, 1.1, 0.05, "Penumbra infarcted (%)", [0, 20, 40, 60])
F.t(2.2, 6.28, "size = penumbra volume", fontsize=5.4, color=INK3)

F.panel(4.15, 2.0, "c", "Information added (LR χ², n = 67)")
ax = F.ax(5.3, 2.45, 1.6, 1.55); ax_style(ax)
ys = [3.2, 2.7, 1.2, 0.7]
for (yy, v, c, nm) in zip(ys, [25.76, 2.97, 14.17, 1.87], [VERM, GREY, VERM, GREY], ["Water", "Time from onset"] * 2):     # F4
    ax.barh(yy, v, height=0.36, color=c, lw=0, alpha=0.95)
    ax.text(v + 0.6, yy, f"{v:.1f}", va="center", fontsize=5.9, path_effects=[pe.withStroke(linewidth=2, foreground="white")], fontweight="bold" if c == VERM else None, color=INK if c == VERM else INK2)
for yy, lab in [(3.75, "PENUMBRAL INFARCTION"), (1.75, "3-MONTH mRS")]:
    ax.text(-0.5, yy, lab, ha="right", va="center", fontsize=5.0, color=INK3, fontweight="bold", transform=ax.get_yaxis_transform() if False else ax.transData)
ax.set_yticks(ys); ax.set_yticklabels(["Water", "Time from onset"] * 2, fontsize=5.9); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.axvline(3.84, color=INK3, lw=0.5, ls=(0, (2, 2))); ax.text(4.3, 4.05, "P = 0.05", fontsize=5.0, color=INK3, va="center")
ax.set_xlim(0, 30); ax.set_ylim(0.3, 4.15); ax.set_xticks([0, 10, 20, 30]); ax.set_xlabel("Likelihood-ratio χ² (1 df)")

F.panel(4.15, 4.45, "d", "Mutually adjusted (OR per SD)")
rows = [{"label": "Penumbral infarction"},
        {"label": "Water", "est": 3.013, "lo": 1.907, "hi": 4.760, "p": 2.3e-6},
        {"label": "Time from onset", "est": 1.293, "lo": 1.029, "hi": 1.625, "p": 0.027, "color": INK2},
        {"label": "3-month mRS"},
        {"label": "Water", "est": 3.074, "lo": 1.644, "hi": 5.750, "p": 0.00044},
        {"label": "Time from onset", "est": 1.268, "lo": 0.817, "hi": 1.970, "p": 0.29}]
ax = F.ax(5.45, 4.8, 0.62, 1.25); forest(ax, rows, (0.7, 6.5), [1, 2, 4], "OR per SD", colx=1.1, fs=5.8, zx0=-1.85, zx1=2.65)
F.t(4.2, 6.42, "Wake-up stroke (onset unknown, n = 40): OR 1.09 per +2% water\n(1.03–1.16), P = 0.004.", fontsize=5.4, color=INK3)
F.save("Figure4_tissue_clock")

# ================================================================== FIGURE 5
F = Fig(7.15)
F.panel(0.05, 0.06, "a", "Water-laden penumbra survives fast complete reperfusion", "eTICI 3, CT to reperfusion ≤ 2 h, median water ≥ 3%; the three with least infarction (rule fixed before rendering)")
tw = 1.05
for i, s in enumerate(ROLE("fig5")):
    dd = case(s); jm = main_slice(dd); e = sl(dd, jm); b = box(e); I = info(s); x0 = 0.1 + i * (2 * tw + 0.04 + 0.27)
    a1 = F.ax(x0, 0.5, tw, tw); im = show(a1, e, b, "nwu"); a2 = F.ax(x0 + tw + 0.04, 0.5, tw, tw); show(a2, e, b, "fate")
    tag(a1, f"water {I.im2_nwu_pen_med:+.1f}%", fs=5.7, bold=True); tag(a1, f"{I.delay_h:.1f} h to reperfusion", loc="bl", fs=5.2)
    tag(a2, f"{100 * I.lost:.0f}% infarcted", loc="bl", fs=5.7, bold=True); tag(a2, f"mRS {int(I.mrs90)}", loc="tr", fs=5.2)
F.cbar(im, 0.2, 1.72, 0.9, 0.05, "NWU (%)", [-8, 0, 6, 12]); F.chips(1.6, 1.75, FATE_ITEMS, dx=1.15)

F.panel(0.05, 2.2, "b", "No point of no return", "eTICI 3 within 2 h (n = 39): fate of penumbra by voxel water")
G4 = pd.DataFrame({"lab": ["<−2", "−2–0", "0–2", "2–4", "4–8", "≥8"],            # paper2_expansion_G.csv G4
                   "pct": [5.54, 6.25, 6.81, 7.38, 8.46, 10.45], "lo": [2.89, 3.39, 3.84, 3.94, 4.52, 5.43], "hi": [9.19, 10.21, 11.17, 12.11, 13.23, 16.04]})
ax = F.ax(0.5, 2.68, 2.85, 1.95); ax_style(ax)
for i, r in G4.iterrows():
    ax.bar(i, 100, width=0.74, color=SKY_L, zorder=1, lw=0); ax.bar(i, r.pct, width=0.74, color=VERM, zorder=2, lw=0)
    ax.plot([i, i], [r.lo, r.hi], color=INK, lw=0.7, zorder=3); ax.plot([i - 0.08, i + 0.08], [r.hi] * 2, color=INK, lw=0.7, zorder=3)
    ax.text(i, 96, f"{100 - r.pct:.0f}%", ha="center", va="top", fontsize=5.8, color=NAVY, fontweight="bold")
    ax.text(i, r.hi + 2, f"{r.pct:.0f}%", ha="center", va="bottom", fontsize=5.5, color=VERM)
ax.set_xticks(range(6)); ax.set_xticklabels(G4.lab); ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_xlim(-0.55, 6.1)
ax.set_xlabel("Voxel net water uptake (%)"); ax.set_ylabel("Penumbra (%)")
ax.text(5.5, 55, "saved", color=NAVY, fontsize=6.0, fontweight="bold", rotation=90, va="center"); ax.text(5.5, 3, "infarcted", color=VERM, fontsize=5.6, fontweight="bold", rotation=90, va="bottom")

F.panel(3.75, 2.2, "c", "Every hour of delay costs tissue, at any water level", "eTICI 2c–3 with known reperfusion time (n = 65); observed")
DL = rd("fd_curve_delay.csv"); ax = F.ax(4.2, 2.68, 2.05, 1.95); ax_style(ax, grid=True)
for wv, c, lab in [("NWU < 4%", NAVY, "water < 4%"), ("NWU >= 4%", VERM, "water ≥ 4%")]:
    s = DL[DL.water == wv].sort_values("bin"); xx = s.bin.values.astype(float) + (0.04 if c == VERM else -0.04)
    ax.fill_between(xx, s.lo, s.hi, color=c, alpha=0.10, lw=0)
    ax.errorbar(xx, s.pct, yerr=[s.pct - s.lo, s.hi - s.pct], fmt="none", ecolor=c, elinewidth=0.8, capsize=0, alpha=0.9, zorder=3)
    ax.plot(xx, s.pct, color=c, lw=1.4, zorder=4); ax.plot(xx, s.pct, "o", ms=4, color=c, mec="white", mew=0.7, zorder=5)
    ax.text(2.14, s.pct.values[-1], lab, color=c, fontsize=6.0, fontweight="bold", va="center")
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["< 1.5", "1.5–2.5", "≥ 2.5"]); ax.set_xlim(-0.2, 2.1); ax.set_ylim(0, 36)
ax.set_xlabel("CT to reperfusion (h)"); ax.set_ylabel("Penumbra infarcted (%)")
ax.text(0.03, 0.97, "Adjusted OR per hour of delay", transform=ax.transAxes, fontsize=5.5, fontweight="bold", color=INK2, va="top")   # G1
ax.text(0.03, 0.885, "water < 4%   1.54 (1.17–2.02)", transform=ax.transAxes, fontsize=5.5, color=NAVY, va="top")
ax.text(0.03, 0.81, "water ≥ 4%   1.44 (1.17–1.78)", transform=ax.transAxes, fontsize=5.5, color=VERM, va="top")
ax.text(0.03, 0.735, "water × time interaction P = 0.42", transform=ax.transAxes, fontsize=5.3, color=INK3, va="top")

F.panel(0.05, 5.15, "d", "Each patient: delay and tissue lost", "eTICI 2c–3; colour = median penumbral water; size = penumbra volume")
D5 = PATS[PATS.tici.isin(["2c", "3"]) & PATS.delay_h.between(0, 8)]
ax = F.ax(0.5, 5.6, 2.85, 1.25); ax_style(ax, grid=True)
for msk, c, lab in [(D5.im2_nwu_pen_med < 4, NAVY, "water < 4%"), (D5.im2_nwu_pen_med >= 4, VERM, "water ≥ 4%")]:
    q = D5[msk]; ax.scatter(q.delay_h, q.lost_pct.clip(0, 100), s=3 + q.pen_cov_ml / 7, color=c, alpha=0.8, edgecolors="white", linewidths=0.4, zorder=3, label=f"{lab} (n = {len(q)})")
sqrt_y(ax, [0, 1, 5, 10, 25, 50, 100]); ax.set_ylim(0, 100); ax.set_xlim(0, 6.2)
ax.set_xlabel("CT to reperfusion (h)"); ax.set_ylabel("Infarcted (%)")
ax.legend(loc="upper right", fontsize=5.3, handletextpad=0.2, borderaxespad=0.1, markerscale=0.7)

F.panel(3.75, 5.15, "e", "Penumbra lost per extra 30 min", "g-computation, eTICI 2c–3 (G1)")
rows = [{"label": "Water < 4%", "est": 1.89, "lo": 0.43, "hi": 4.48, "p": 0.001, "color": NAVY},
        {"label": "Water ≥ 4%", "est": 2.29, "lo": 0.59, "hi": 4.43, "p": 0.001, "color": VERM}]
ax = F.ax(4.65, 5.75, 1.35, 0.6); forest(ax, rows, (0, 5), [0, 1, 2, 3, 4, 5], "mL per 100 mL of penumbra", colx=1.06, fs=5.9, head="mL (95% CI)", log=False, zebra=False, ref=None, sq=False)
for r_ in ax.lines:
    if r_.get_marker() == "o":
        r_.set_markersize(5)
F.save("Figure5_not_a_write_off")

# ================================================================== FIGURE 6
F = Fig(7.0); sid = ROLE("fig6")[0]; dd = case(sid); jm = main_slice(dd); e = sl(dd, jm); b = box(e); I = info(sid)
F.panel(0.05, 0.06, "a", "Focal swelling: CSF squeezed out of the ischaemic penumbra", "Illustrative case chosen by eye")
a1 = F.ax(0.1, 0.42, 1.48, 1.48); under(a1, e, b, 0, 70)
overlay(a1, np.where(e["csf"], 1.0, np.nan), b, ListedColormap([SKY]), vmin=0, vmax=1, alpha=0.85); contour(a1, e["pen"], b, AMB, 0.8)
mxl = float(np.atleast_1d(e["midx"])[0]); a1.axvline(mxl - b[2], color="white", lw=0.5, ls=(0, (3, 2))); tag(a1, "NCCT · CSF < 15 HU", fs=5.4)
hz = 22; sws = smooth_in(e["sw15"], e["pen"], 3.0); dbr = ndi.distance_transform_edt(e["brain"]); okz = e["pen"] & (dbr > 12)
sws[~(okz if okz.sum() > 50 else e["pen"])] = np.nan
iy, ix = np.unravel_index(np.nanargmax(sws), sws.shape); mx = int(round(2 * mxl - ix)); print("fig6 zoom", iy, ix, mx, np.nanmax(sws), flush=True)
for (xx_, zz, t, c, flip) in [(1.68, (iy - hz, iy + hz, ix - hz, ix + hz), "ischaemic side", AMB, False), (2.44, (iy - hz, iy + hz, mx - hz, mx + hz), "mirror (flipped)", NAVY, True)]:
    az = F.ax(xx_, 0.42, 0.72, 0.72)
    base = crop(np.where(e["brain"], e["ncct"], -100), zz); cs_ = crop(np.where(e["csf"], 1.0, np.nan), zz)
    if flip:
        base, cs_ = base[:, ::-1], cs_[:, ::-1]
    az.imshow(base, cmap="gray", vmin=0, vmax=70, interpolation="bilinear"); az.imshow(cs_, cmap=ListedColormap([SKY]), alpha=0.85, interpolation="nearest")
    az.set_xticks([]); az.set_yticks([])
    for s_ in az.spines.values():
        s_.set_edgecolor(c); s_.set_linewidth(1.4)
    csf_pct = 100 * np.nanmean(np.nan_to_num(cs_)[np.isfinite(base) & (base > -50)]); tag(az, f"{t}\nCSF {csf_pct:.0f}%", fs=5.0)
    a1.add_patch(Rectangle((zz[2] - b[2], zz[0] - b[0]), 2 * hz, 2 * hz, fill=False, ec=c, lw=0.8))
F.t(1.7, 1.25, "Swelling score =", fontsize=5.7, fontweight="bold", color=INK2)
F.t(1.7, 1.39, "CSF % (mirror) − CSF % (ischaemic)\nin a 15 mm window; > 0 = CSF effaced", fontsize=5.5, color=INK2, linespacing=1.3)
F.t(1.7, 1.7, f"median water {I.im2_nwu_pen_med:+.1f}% · {100 * I.lost:.0f}% infarcted", fontsize=5.3, color=INK3)
a4 = F.ax(3.25, 0.42, 1.48, 1.48); im = show(a4, e, b, "sw"); tag(a4, "swelling score · final infarct", fs=5.4)
F.cbar(im, 3.4, 2.02, 1.18, 0.05, "Swelling score (points)", [-20, 0, 15, 30])

F.panel(4.95, 0.06, "b", "Swelling and water add risk independently", "% of penumbra infarcted, observed")
S6 = r3("fd3_surface_sw_nwu.csv"); xe6 = np.arange(-25, 40, 5.0); ye6 = np.arange(-6, 15, 2.0)
Z6, _, _ = surface_grid(S6, xe6, ye6, nmin=20)
ax = F.ax(5.38, 0.42, 1.62, 1.48); imh = heat(ax, Z6, xe6, ye6, 5, 35, [10, 15, 20, 25, 30])
ax.set_xlabel("Swelling score (points)"); ax.set_ylabel("Voxel NWU (%)"); ax.set_xticks([-20, 0, 20, 35]); ax.set_yticks([-6, 0, 6, 12])
F.cbar(imh, 5.5, 2.35, 1.35, 0.05, "Penumbra infarcted (%)", [5, 15, 25, 35])

F.panel(0.05, 2.78, "c", "Swelling: OR per +10 points and every robustness check", "Adjusted for water and all four perfusion maps; hollow = 95% CI includes 1")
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
ax = F.ax(2.2, 3.3, 1.25, 3.3); forest(ax, rows, (0.93, 1.6), [1, 1.2, 1.4], "OR per +10 points (log scale)", colx=1.06, pcol=1.75, fs=5.9, zx0=-1.7, zx1=2.05)

F.panel(4.95, 2.78, "d", "Regional water", "Water 10–20 mm around a voxel predicts its fate")
ax = F.ax(5.25, 3.3, 1.45, 1.45); under(ax, e, b)
smr = smooth_in(e["nwu"], e["pen"]); ax.imshow(crop(smr, b), cmap=NWUC, norm=TwoSlopeNorm(0, -8, 12), alpha=0.9, interpolation="bilinear")
cy_, cx_ = [int(v) for v in ndi.center_of_mass(e["pen"])]; mm = float(np.atleast_1d(e["zooms"])[0])
ax.add_patch(Wedge((cx_ - b[2], cy_ - b[0]), 20 / mm, 0, 360, width=10 / mm, fc=(1, 1, 1, 0.22), ec="white", lw=0.7))
ax.add_patch(Rectangle((cx_ - b[2] - 4.5, cy_ - b[0] - 4.5), 9, 9, fc="white", ec=INK, lw=0.4))
tag(ax, "own spot · 10–20 mm ring", fs=5.0)
rows = [{"label": "Own spot (9 × 9)", "est": 1.0138, "lo": 1.0067, "hi": 1.0210, "p": 0.0001},     # H_voxel H3
        {"label": "10–20 mm ring", "est": 1.0946, "lo": 1.0401, "hi": 1.1521, "p": 0.0005}]
ax = F.ax(5.95, 5.3, 0.5, 0.55); forest(ax, rows, (0.98, 1.18), [1, 1.1], "OR per +2% water", colx=1.1, fs=5.7, zebra=False)
F.t(4.98, 6.55, "Both terms in one model with all perfusion maps.", fontsize=5.3, color=INK3)
F.save("Figure6_swelling_and_regional_water")
print("done")
