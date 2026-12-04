"""Build fig_render7.py (fourth wave: restraint) from fig_render6.py. Text editing only."""
s = open("fig_render6.py").read()


def sub(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:100]); s = s.replace(a, b)


def between(start, end, new):
    global s
    i = s.index(start); j = s.index(end, i); s = s[:i] + new + s[j:]


# ---- marks: plain point + CI line; single 95% band
between("def eye(", "def surface_grid(", '''def eye(ax, pos, est, lo, hi, color, log=True, horizontal=True, h=0.42, ms=3.4, sig=True, z=3):
    """Point estimate and 95% CI; open marker when the CI includes the reference."""
    if horizontal:
        ax.plot([lo, hi], [pos, pos], color=color, lw=0.9, zorder=z, solid_capstyle="butt")
        ax.plot(est, pos, "o", ms=ms, mfc=color if sig else "white", mec=color, mew=0.9, zorder=z + 1)
    else:
        ax.plot([pos, pos], [lo, hi], color=color, lw=0.9, zorder=z, solid_capstyle="butt")
        ax.plot(pos, est, "o", ms=ms, mfc=color if sig else "white", mec=color, mew=0.9, zorder=z + 1)


def fan(ax, x, mid, lo, hi, color, lw=1.1, z=2):
    """Line with its 95% CI band."""
    ax.fill_between(x, lo, hi, color=color, alpha=0.14, lw=0, zorder=z); ax.plot(x, mid, color=color, lw=lw, zorder=z + 1)


''')

# ---- Fig 1d: mirrored smooth densities, medians and IQR as text
sub('    F = Fig(7.8); sid = ROLE("fig1")[0]', '    F = Fig(7.7); sid = ROLE("fig1")[0]')
between("    # d: ridgelines, voxel water by fate within Tmax bands", "    # e: study flow", '''    # d: voxel water by fate, mirrored densities
    F.head(0.05, 5.95, "d", "", "Voxel water in saved and infarcted penumbra, all 143 patients")
    DF = rd("fd3_density_fate.csv"); ax = F.ax(0.45, 6.38, 3.0, 0.95)
    for f_, c, ec, sg, nm in [(0, SAVED, "#3E9A86", 1, "saved"), (1, INF, INF, -1, "infarcted")]:
        s0 = DF[DF.fate == f_].sort_values("x"); cdf = np.cumsum(s0.dens.values) / s0.dens.sum()
        med, q1, q3 = [float(np.interp(q, cdf, s0.x.values)) for q in (0.5, 0.25, 0.75)]
        s1 = s0[s0.x.between(-14.6, 19.6)]; y_ = ndi.gaussian_filter1d(s1.dens.values, 1.5); y_ = y_ / 0.036
        ax.fill_between(s1.x, 0, sg * y_, color=c, alpha=0.45, lw=0); ax.plot(s1.x, sg * y_, color=ec, lw=0.8)
        ax.plot([med, med], [0, sg * np.interp(med, s1.x, y_)], color=ec, lw=0.9)
        ax.text(19.4, sg * 0.62, f"{nm} penumbra", ha="right", va="center", fontsize=5.6, color=INK)
        ax.text(19.4, sg * 0.32, f"median {med:+.1f}% (IQR {q1:+.1f} to {q3:+.1f})".replace("-", "−"), ha="right", va="center", fontsize=5.0, color=INK2)
    ax.axhline(0, color=INK2, lw=0.45); ax.axvline(0, color=HAIR, lw=0.5, zorder=0)
    ax.set_xlim(-14.5, 19.5); ax.set_ylim(-1.15, 1.15); ax.set_yticks([]); spine(ax, left=False)
    ax.set_xlabel("Voxel net water uptake (%), each patient weighted equally")

''')

# ---- Fig 2b: no density contours; marginal note
sub('''    xc_, yc_ = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2; ld = ndi.gaussian_filter(np.log10(np.maximum(Wt, 1.0)), 0.9)
    ax.contour(xc_, yc_, ld, levels=np.percentile(ld[Wt > 0], [50, 80]), colors=[INK], linewidths=0.45, linestyles=[(0, (1, 1.3))], alpha=0.75)
''', '')
sub('at.text(-7.3, 19.5, "all Tmax, with 50/80/95% bands", fontsize=5.0, color=INK2, va="top")', 'at.text(-7.3, 19.5, "all Tmax (95% CI)", fontsize=5.0, color=INK2, va="top")')
sub('''    F.t(0.5, yb + 2.67, "dotted lines enclose the densest 50% and 20% of voxel bins", fontsize=4.9, color=INK3)
''', '')

# ---- Fig 2c: quintile means + histogram of each patient's Q5 - Q1 change
between('''    F.head(4.45, yb, "c", "", "Within each patient, higher-water fifths of the penumbra infarct more")''', '''    yd = 7.62''', '''    F.head(4.45, yb, "c", "", "Within patients, higher-water fifths infarct more")
    WP = rd("fd_within_patient.csv"); ax = F.ax(4.88, yb + 0.5, 0.72, 1.88); spine(ax, grid="y")
    ax.plot(WP.quintile, WP.pct, color=WATER, lw=0.8, zorder=2)
    for i_, r in WP.iterrows():
        eye(ax, r.quintile, r.pct, r.lo, r.hi, WATER, log=False, horizontal=False, ms=3.6)
    ax.set_yticks([0, 5, 10, 15, 20]); ax.set_xlim(0.5, 5.5); ax.set_ylim(0, 22); ax.set_xticks(range(1, 6)); ax.set_xticklabels(["Q1", "", "Q3", "", "Q5"])
    ax.set_ylabel("% infarcted (mean of patients, 95% CI)"); ax.set_xlabel("water fifth")
    PW = rd("fd3_wp_patient.csv").pivot(index="subject_id", columns="q", values="pct").dropna(); dl = (PW[4] - PW[0]).values; n = len(dl)
    ax = F.ax(5.95, yb + 0.5, 1.15, 1.88); spine(ax, grid="y"); E_ = np.arange(-20, 52, 3.0); h_, _ = np.histogram(dl.clip(-19.9, 50.9), E_)
    for k_ in range(len(h_)):
        c = INF if E_[k_] >= 1 else WATER if E_[k_ + 1] <= -1 else INK3
        ax.bar(E_[k_] + 1.5, h_[k_], width=2.6, color=c, alpha=0.85, lw=0)
    ax.axvline(0, color=INK2, lw=0.5, ls=(0, (2, 1.5))); ax.set_xlim(-20, 51); ax.set_xticks([-20, 0, 20, 40]); ax.set_xticklabels(["≤ −20", "0", "20", "≥ 40"])
    ax.set_xlabel("Q5 − Q1, % infarcted (points)"); ax.set_ylabel("patients")
    up, dn = int((dl > 1).sum()), int((dl < -1).sum())
    ax.text(50, ax.get_ylim()[1] * 0.97, f"higher in Q5: {up}\\nlower: {dn}\\nwithin ±1: {n - up - dn}", ha="right", va="top", fontsize=5.0, color=INK2, linespacing=1.35)

''')

# ---- Fig 2d: clean ROC, plain forest, uniform Dice points
sub('''    ax.fill_between(fx, ta, tb, where=tb >= ta, color=WATER, alpha=0.3, lw=0, interpolate=True)
''', '')
between('''    ai = ax.inset_axes([0.52, 0.1, 0.44, 0.3])''', '''    rows = [{"group": "10-fold cross-validation by patient (n = 143)"},''', '')
sub('''    ax.scatter(DICE.dice_ctp, DICE.dice_ctp_water, s=2 + 2.2 * np.sqrt(DICE.penumbra_lost_ml), color=np.where(up_, WATER, "#A9AEB8"), alpha=0.85, edgecolors="white", linewidths=0.3, zorder=3)''',
    '''    ax.scatter(DICE.dice_ctp, DICE.dice_ctp_water, s=7, color=np.where(up_, WATER, "#A9AEB8"), alpha=0.9, edgecolors="white", linewidths=0.3, zorder=3)''')
sub('''ax.text(0.93, 0.03, "area: penumbra lost", fontsize=4.6, color=INK3, ha="right")''', '''ax.text(0.93, 0.03, "one dot per patient", fontsize=4.6, color=INK3, ha="right")''')

# ---- Fig 3c: plain dot strip with median bar (no violins)
between('''    ys_ = np.linspace(10, 82, 220)''', '''    F.head(0.05, 4.95, "d", "",''', '''    for m in range(7):
        q = B[B.mrs90 == m]; v = 100 * q.share.values
        if not len(v):
            continue
        o = np.argsort(v); v = v[o]; xs = np.zeros(len(v)); bins = np.round(v / 2.4)
        for bb in np.unique(bins):
            idx = np.where(bins == bb)[0]; xs[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2) * 0.12
        ax.scatter(m + xs, v, s=9, c=q.lost_pct.values[o].clip(0, 60), cmap=RISK, vmin=0, vmax=60, edgecolors=INK3, linewidths=0.25, zorder=3)
        ax.plot([m - 0.3, m + 0.3], [np.median(v)] * 2, color=INK, lw=1.0, zorder=4)
        ax.text(m, 81, f"{len(v)}", ha="center", va="top", fontsize=4.8, color=INK3)
    ax.set_xticks(range(7)); ax.set_xlim(-0.6, 6.6); ax.set_ylim(10, 83); ax.set_xlabel("3-month mRS"); ax.set_ylabel("water-laden share (%)")
    F.cbar(RISK, Normalize(0, 60), 5.1, 4.62, 0.9, 0.05, "colour: % of penumbra infarcted", [0, 30, 60]); F.t(6.15, 4.64, "bar: median; top: n", fontsize=4.8, color=INK3, va="center")

''')

# ---- Fig 5c: lines with point + CI; Fig 5d: no median lines
sub('''        fan(ax, xx, s.pct, s.lo, s.hi, c, lw=1.2)
        ax.plot(xx, s.pct, "o", ms=3.6, mfc=c, mec="white", mew=0.7, zorder=6)''', '''        ax.plot(xx, s.pct, color=c, lw=1.1, zorder=3)
        for xk, (_, r) in zip(xx, s.iterrows()):
            eye(ax, xk, r.pct, r.lo, r.hi, c, log=False, horizontal=False, ms=3.6)''')
between('''        eb = [0, 1.5, 2.5, 3.5, 6.2]; mx, my = [], []''', '''    tk = [0, 1, 5, 10, 25, 50, 100]; ax.set_yticks(f(np.array(tk)))''', '')
sub('''"area: penumbra volume; lines: median per delay bin"''', '''"area: penumbra volume"''')

# ---- Fig 6c: no volume bars
between('''    at = F.ax(0.55, 3.38, 2.55, 0.28); at.bar(SA.bin''', '''    ax = F.ax(0.55, 3.75, 2.55, 1.35); spine(ax, grid="y")''', '')
sub('''        s_ = SW[SW.water == wv].sort_values("bin"); fan(ax, s_.bin, s_.pct, s_.lo, s_.hi, c, lw=1.2)
        ax.plot(s_.bin, s_.pct, "o", ms=3.4, mfc=c, mec="white", mew=0.7, zorder=6)''', '''        s_ = SW[SW.water == wv].sort_values("bin"); fan(ax, s_.bin, s_.pct, s_.lo, s_.hi, c, lw=1.2)
        ax.plot(s_.bin, s_.pct, "o", ms=3.2, mfc=c, mec="white", mew=0.6, zorder=6)''')
sub('''    ax = F.ax(0.55, 3.75, 2.55, 1.35); spine(ax, grid="y")''', '''    ax = F.ax(0.55, 3.45, 2.55, 1.6); spine(ax, grid="y")''')

# ---- Fig S1: key text above the axes
sub('''    F.t(7.08, 0.45, "red: primary model; band: its 95% CI; eye: sampling distribution", fontsize=4.9, color=INK3, ha="right")''',
    '''    F.t(7.08, 0.3, "red: primary model; band: its 95% CI", fontsize=4.9, color=INK3, ha="right")''')
sub('''    F.t(7.08, 2.75, "red: primary; open circle: 95% CI includes 1", fontsize=4.9, color=INK3, ha="right")''',
    '''    F.t(7.08, 2.6, "red: primary; open circle: 95% CI includes 1", fontsize=4.9, color=INK3, ha="right")''')
open("fig_render7.py", "w").write(s); print("built")
