"""Build fig_render9.py: raw data behind every summary, polished ringed marks, meaningful colour."""
s = open("fig_render8.py").read()


def sub(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:100]); s = s.replace(a, b)


def between(start, end, new):
    global s
    i = s.index(start); j = s.index(end, i); s = s[:i] + new + s[j:]


# ringed point + rounded CI line
between("def eye(", "def ruler(", '''def eye(ax, pos, est, lo, hi, color, log=True, horizontal=True, h=0.42, ms=4.6, sig=True, z=3, span=None, fc=None):
    """Estimate: rounded 95% CI line and a white-ringed point; hollow when the CI includes the null."""
    face = (fc if fc is not None else color) if sig else "white"
    xy = ([lo, hi], [pos, pos]) if horizontal else ([pos, pos], [lo, hi]); pt = (est, pos) if horizontal else (pos, est)
    ax.plot(*xy, color=color, lw=1.15, solid_capstyle="round", zorder=z)
    ax.plot(*pt, "o", ms=ms, mfc=face, mec="white" if sig else color, mew=0.9 if sig else 1.0, zorder=z + 1)
    if sig and fc is not None:
        ax.plot(*pt, "o", ms=ms + 1.1, mfc="none", mec=color, mew=0.5, zorder=z + 2)


''')

# ---------------- Fig 2c: quintile points filled with their water colour; waterfall of all patients
between('''    WP = rd("fd_within_patient.csv"); ax = F.ax(4.88, yb + 0.5, 0.72, 1.88); spine(ax, grid="y")''', '''    F.save("Figure2_water_marks_dying_penumbra")''', '''    WP = rd("fd_within_patient.csv"); ax = F.ax(4.88, yb + 0.5, 0.78, 1.88); spine(ax, grid="y")
    qm = rd("fd3_wp_patient.csv").groupby("q").nwu.median().values
    ax.plot(WP.quintile, WP.pct, color=INK3, lw=0.8, zorder=2)
    for i_, r in WP.reset_index(drop=True).iterrows():
        eye(ax, r.quintile, r.pct, r.lo, r.hi, INK2, horizontal=False, ms=6.2, fc=NWU_DIV(NWU_NORM(qm[i_])))
    ax.set_yticks([0, 5, 10, 15, 20]); ax.set_xlim(0.5, 5.5); ax.set_ylim(0, 22); ax.set_xticks(range(1, 6)); ax.set_xticklabels(["Q1", "", "Q3", "", "Q5"])
    ax.set_ylabel("% infarcted (mean of patients, 95% CI)"); ax.set_xlabel("water fifth"); ruler(ax, f=lambda g: np.interp(g, np.arange(1, 6), qm))
    PW = rd("fd3_wp_patient.csv").pivot(index="subject_id", columns="q", values="pct").dropna(); dl = np.sort((PW[4] - PW[0]).values); n = len(dl)
    ax = F.ax(5.98, yb + 0.5, 1.12, 1.88); spine(ax, grid="y")
    col = np.where(dl >= 1.5, INF, np.where(dl <= -1.5, "#8D98AA", "#D3D6DC"))
    ax.bar(np.arange(n), dl, width=1.0, color=col, lw=0)
    ax.axhline(0, color=INK2, lw=0.5); ax.set_xlim(-1, n); ax.set_ylim(-35, 72); ax.set_xticks([]); ax.set_yticks([-25, 0, 25, 50])
    ax.set_ylabel("Q5 − Q1, % infarcted (points)"); ax.set_xlabel(f"each of {n} patients, sorted")
    up, dn = int((dl >= 1.5).sum()), int((dl <= -1.5).sum())
    ax.text(n - 2, 66, f"{up} patients:\\nhigher in Q5", ha="right", va="top", fontsize=5.0, color=INF, linespacing=1.3)
    ax.text(1, -24, f"{dn}: lower", ha="left", va="center", fontsize=5.0, color="#6B7486")

''')

# ---------------- Fig 3: Grotta + patient beeswarm + forest row
sub('    F = Fig(5.85)\n    F.head(0.05, 0.06, "a", "", "Two reperfused', '    F = Fig(8.0)\n    F.head(0.05, 0.06, "a", "", "Two reperfused')
between('''    F.head(3.85, 2.3, "c", "", "Odds of a worse 3-month mRS (ordinal logistic models)")''', '''    F.save("Figure3_water_and_disability")''', '''    F.head(3.85, 2.3, "c", "", "Water-laden share by 3-month mRS, each reperfused patient")
    B = PATS[PATS.tici.isin(["2c", "3"]) & PATS.mrs90.notna()].copy(); ax = F.ax(4.3, 2.75, 2.8, 1.6); spine(ax, grid="y")
    med = []
    for m in range(7):
        q = B[B.mrs90 == m]; v = 100 * q.share.values
        if not len(v):
            med.append(np.nan); continue
        o = np.argsort(v); v = v[o]; xs = np.zeros(len(v)); bins = np.round(v / 2.6)
        for bb in np.unique(bins):
            idx = np.where(bins == bb)[0]; xs[idx] = (np.arange(len(idx)) - (len(idx) - 1) / 2) * 0.12
        ax.scatter(m + xs, v, s=13, c=q.lost_pct.values[o].clip(0, 60), cmap=RISK, vmin=0, vmax=60, edgecolors=INK2, linewidths=0.3, zorder=3)
        med.append(np.median(v)); ax.plot([m - 0.32, m + 0.32], [med[-1]] * 2, color=INK, lw=1.1, zorder=4, solid_capstyle="round")
        ax.text(m, 82, f"{len(v)}", ha="center", va="top", fontsize=4.8, color=INK3)
    ax.set_xticks(range(7)); ax.set_xlim(-0.6, 6.6); ax.set_ylim(10, 84); ax.set_xlabel("3-month mRS"); ax.set_ylabel("water-laden share (%)")
    for k in range(7):
        ax.add_patch(Rectangle((k - 0.4, 10.6), 0.8, 1.3, fc=MRS7[k], ec="none", zorder=1))
    F.cbar(RISK, Normalize(0, 60), 4.45, 4.75, 0.9, 0.05, "dot colour: % of penumbra infarcted", [0, 30, 60]); F.t(5.65, 4.77, "bar: median; top: n", fontsize=4.8, color=INK3, va="center")

    F.head(0.05, 5.2, "d", "", "Odds of a worse 3-month mRS (ordinal logistic models)")
    rows = [{"label": "Per +2% water, adjusted for core and penumbra (all patients with mRS)", "est": 1.3285, "lo": 1.0823, "hi": 1.6307, "p": 0.0066},       # I2-rob
            {"label": "Per +2% water, eTICI 2c–3", "est": 1.6562, "lo": 1.3019, "hi": 2.1068, "p": 4.0e-5},
            {"label": "Water ≥ 4% vs < 4%", "est": 2.2458, "lo": 1.0369, "hi": 4.8640, "p": 0.040},
            {"label": "Per +10% water-laden share, eTICI 2c–3", "est": 2.3738, "lo": 1.5583, "hi": 3.6161, "p": 5.7e-5}]   # N1
    est_axes(F, 3.45, 5.6, 1.9, 1.15, rows, (0.8, 5.5), [1, 2, 4], "common OR, log scale", ci_x=5.6, p_x=6.55, lab_x=3.35, color=WATER, unit="OR (95% CI)")
''')

# ---------------- Fig 4b: water-laden zone
sub('''    ax.axhline(4, color=INK3, lw=0.45, ls=(0, (2, 1.5))); ax.text(-0.38, 4.4, "water-laden threshold, 4%", fontsize=4.9, color=INK3, ha="left")''',
    '''    ax.axhspan(4, 14, color=WATER_SEQ(0.18), alpha=0.55, lw=0, zorder=0); ax.axhline(4, color=WATER_SEQ(0.55), lw=0.6)
    ax.text(-0.38, 13.3, "water-laden penumbra (median NWU ≥ 4%)", fontsize=5.0, color=WATER_SEQ(0.8), ha="left", va="top")''')
sub('ax.scatter(x, yv, s=13, c=P4.lost_pct.clip(0, 60), cmap=RISK, vmin=0, vmax=60, edgecolors=INK2, linewidths=0.35, zorder=3)',
    'ax.scatter(x, yv, s=17, c=P4.lost_pct.clip(0, 60), cmap=RISK, vmin=0, vmax=60, edgecolors=INK2, linewidths=0.35, zorder=3)')

# ---------------- Fig 5b: points on bin centres, joined
sub('''    for _, r in G4.iterrows():
        a_, b_ = max(r.a, -7.3), min(r.b, 13.3); xc = (a_ + b_) / 2
        eye(ax, xc, r.pct, r.lo, r.hi, INF, horizontal=False, span=(a_ + 0.15, b_ - 0.15))''',
'''    xc5 = [(max(a, -7.3) + min(b_, 13.3)) / 2 for a, b_ in zip(G4.a, G4.b)]
    ax.plot(xc5, G4.pct, color=INF, lw=1.2, zorder=3)
    for xc, (_, r) in zip(xc5, G4.iterrows()):
        eye(ax, xc, r.pct, r.lo, r.hi, INF, horizontal=False)''')
sub('ax.set_xlabel("Voxel net water uptake (%); blocks span each bin"); ruler(ax)', 'ax.set_xlabel("Voxel net water uptake (%), bin centres"); ruler(ax)')

# ---------------- Fig 5c, 6b: joined ringed points, small dodge
sub('''        ax.plot(xx, s.pct, color=c, lw=0.7, zorder=2)
        for xk, (_, r) in zip(xx, s.iterrows()):
            eye(ax, xk, r.pct, r.lo, r.hi, c, horizontal=False, h=0.2)''', '''        ax.plot(xx, s.pct, color=c, lw=1.2, zorder=2)
        for xk, (_, r) in zip(xx, s.iterrows()):
            eye(ax, xk, r.pct, r.lo, r.hi, c, horizontal=False)''')
sub('[("NWU < 4%", WATER_SEQ(0.55), "water < 4%", -0.12), ("NWU >= 4%", WATER_SEQ(0.95), "water ≥ 4%", 0.12)]', '[("NWU < 4%", WATER_SEQ(0.55), "water < 4%", -0.06), ("NWU >= 4%", WATER_SEQ(0.95), "water ≥ 4%", 0.06)]')
sub('''        s_ = SW[SW.water == wv].sort_values("bin"); xx = s_.bin.values + dx; ax.plot(xx, s_.pct, color=c, lw=0.7, zorder=2)
        for xk, (_, r) in zip(xx, s_.iterrows()):
            eye(ax, xk, r.pct, r.lo, r.hi, c, horizontal=False, h=0.26)''', '''        s_ = SW[SW.water == wv].sort_values("bin"); xx = s_.bin.values + dx; ax.plot(xx, s_.pct, color=c, lw=1.2, zorder=2)
        for xk, (_, r) in zip(xx, s_.iterrows()):
            eye(ax, xk, r.pct, r.lo, r.hi, c, horizontal=False)''')
sub('[("NWU < 2%", WATER_SEQ(0.55), "voxel NWU < 2%", -0.15), ("NWU >= 2%", WATER_SEQ(0.95), "voxel NWU ≥ 2%", 0.15)]', '[("NWU < 2%", WATER_SEQ(0.55), "voxel NWU < 2%", -0.07), ("NWU >= 2%", WATER_SEQ(0.95), "voxel NWU ≥ 2%", 0.07)]')
open("fig_render9.py", "w").write(s); print("built")
