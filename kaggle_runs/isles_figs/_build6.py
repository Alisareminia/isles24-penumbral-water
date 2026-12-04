"""Build fig_render6.py (third wave) from fig_render5.py. Run locally: text editing only, no data processing."""
import pandas as pd

s = open("fig_render5.py").read()


def sub(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:90]); s = s.replace(a, b)


def between(start, end, new, keep_end=True):
    global s
    i = s.index(start); j = s.index(end, i)
    s = s[:i] + new + (s[j:] if keep_end else s[j + len(end):])


# ---------------------------------------------------------------- embedded aggregate data (no identifiers)
R = pd.read_csv("../../results/paper2_F_roc.csv").round(4)
D = pd.read_csv("../../results/paper2_F_dice.csv").round(4)
emb = ('import io\nROC = pd.read_csv(io.StringIO("""' + R.to_csv(index=False) + '"""))   # results/paper2_F_roc.csv (F1, pooled 10-fold CV)\n'
       'DICE = pd.read_csv(io.StringIO("""' + D.to_csv(index=False) + '"""))   # results/paper2_F_dice.csv (F1, per-patient Dice)\n')
sub('PATS = rd("fd3_patients.csv")', emb + 'PATS = rd("fd3_patients.csv")')

# ---------------------------------------------------------------- new marks: confidence eye, nested fan
sub('''def surface_grid(df, xe, ye, sig=1.0, nmin=15):''', '''def eye(ax, pos, est, lo, hi, color, log=True, horizontal=True, h=0.42, ms=3.6, sig=True, z=3):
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


def surface_grid(df, xe, ye, sig=1.0, nmin=15):''')
sub('''        c = r.get("color", color); capsule(ax, yy, r["est"], r["lo"], r["hi"], c, sig=sig, ms=r.get("ms", 4.0))''',
    '''        c = r.get("color", color); eye(ax, yy, r["est"], r["lo"], r["hi"], c, log=log, sig=sig, ms=r.get("ms", 3.6), h=0.62)''')
sub('''        capsule(at, k, s_["est"], s_["lo"], s_["hi"], c, sig=sig, horizontal=False, ms=4.4 if i == primary else 3.8)''',
    '''        eye(at, k, s_["est"], s_["lo"], s_["hi"], c, log=True, horizontal=False, sig=sig, h=0.72, ms=4.0 if i == primary else 3.4)''')

# ---------------------------------------------------------------- Figure 1 d: ridgelines by Tmax band
sub('    F = Fig(7.6); sid = ROLE("fig1")[0]', '    F = Fig(7.8); sid = ROLE("fig1")[0]')
between("    # d: all patients", "    # e: study flow", '''    # d: ridgelines, voxel water by fate within Tmax bands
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

''')

# ---------------------------------------------------------------- Figure 2: b density contours, c trajectories, d prediction
i = s.index("    yb = 4.95\n"); j = s.index("# ================================================================== FIGURE 3")
s = s[:i] + '''    yb = 4.95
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


''' + s[j:]

# ---------------------------------------------------------------- Figure 3 c: raincloud by mRS
between('''    B = PATS[PATS.tici.isin(["2c", "3"]) & PATS.mrs90.notna()].copy(); ax = F.ax(4.95, 2.75, 2.15, 1.55)''',
        '''    F.head(0.05, 4.95, "d", "",''', '''    B = PATS[PATS.tici.isin(["2c", "3"]) & PATS.mrs90.notna()].copy(); ax = F.ax(4.95, 2.75, 2.15, 1.55); spine(ax, grid="y")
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

''')

# ---------------------------------------------------------------- Figure 5 b, c, d
sub('''        capsule(ax, xc, r.pct, r.lo, r.hi, WATER, horizontal=False, ms=3.6)''', '''        eye(ax, xc, r.pct, r.lo, r.hi, WATER, log=False, horizontal=False, h=1.5, ms=3.4)''')
sub('''    ax.fill_between(s.x, s.lo, s.hi, color=INK3, alpha=0.14, lw=0); ax.plot(s.x, s.pct, color=INK3, lw=0.9)
    ax.text(12.9, s.hi.values[-1] + 1.0''', '''    fan(ax, s.x, s.pct, s.lo, s.hi, INK3, lw=0.9)
    ax.text(12.9, s.hi.values[-1] + 1.0''')
sub('''        ax.plot(xx, s.pct, color=c, lw=1.1, zorder=3)
        for xk, (_, r) in zip(xx, s.iterrows()):
            capsule(ax, xk, r.pct, r.lo, r.hi, c, horizontal=False, ms=4.0)''', '''        fan(ax, xx, s.pct, s.lo, s.hi, c, lw=1.2)
        ax.plot(xx, s.pct, "o", ms=3.6, mfc=c, mec="white", mew=0.7, zorder=6)''')
sub('''        q = D5[msk]; ax.scatter(q.delay_h, f(q.lost_pct), s=4 + q.pen_cov_ml / 7, color=c, alpha=0.85, edgecolors="white", linewidths=0.4, zorder=3, label=f"{lb} (n = {len(q)})")''',
    '''        q = D5[msk]; ax.scatter(q.delay_h, f(q.lost_pct), s=4 + q.pen_cov_ml / 7, color=c, alpha=0.8, edgecolors="white", linewidths=0.4, zorder=3, label=f"{lb} (n = {len(q)})")
        eb = [0, 1.5, 2.5, 3.5, 6.2]; mx, my = [], []
        for lo_, hi_ in zip(eb[:-1], eb[1:]):
            qq = q[(q.delay_h >= lo_) & (q.delay_h < hi_)]
            if len(qq) >= 4:
                mx.append(qq.delay_h.median()); my.append(np.median(f(qq.lost_pct)))
        ax.plot(mx, my, color=c, lw=1.4, zorder=4, path_effects=[pe.withStroke(linewidth=2.6, foreground="white")])''')
sub('''    ax.text(6.1, f(60), "area: penumbra volume", fontsize=4.8, color=INK3, ha="right")''', '''    ax.text(6.1, f(60), "area: penumbra volume; lines: median per delay bin", fontsize=4.8, color=INK3, ha="right")''')

# ---------------------------------------------------------------- Figure 6: c observed swelling curves, d regional; robustness to Fig S1
sub('    F = Fig(6.95); sid = ROLE("fig6")[0]', '    F = Fig(5.75); sid = ROLE("fig6")[0]')
i = s.index('''    F.head(0.05, 2.95, "c", "",'''); j = s.index("import traceback")
s = s[:i] + '''    F.head(0.05, 2.95, "c", "", "Observed infarction by swelling score, within voxel-water strata (all 143 patients)")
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
    F.t(5.9, 4.6, "spot: 1.01 (1.01–1.02)\\nring: 1.09 (1.04–1.15)\\nboth in one model with all\\nfour perfusion maps", fontsize=4.9, color=INK2, linespacing=1.4)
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


''' + s[j:]
sub("for fn in [fig1, fig2, fig3, fig4, fig5, fig6]:", "for fn in [fig1, fig2, fig3, fig4, fig5, fig6, figS1]:")
open("fig_render6.py", "w").write(s); print("built", len(s))
