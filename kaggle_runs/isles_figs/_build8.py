"""Build fig_render8.py: strong findings only, new visual vocabulary (estimate blocks + image rulers)."""
s = open("fig_render7.py").read()


def sub(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:100]); s = s.replace(a, b)


def between(start, end, new):
    global s
    i = s.index(start); j = s.index(end, i); s = s[:i] + new + s[j:]


sub("from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize, to_rgb", "from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize, to_rgb, to_rgba")

# ---------------- vocabulary
between("def eye(", "def fan(", '''def eye(ax, pos, est, lo, hi, color, log=True, horizontal=True, h=0.42, ms=3.4, sig=True, z=3, span=None):
    """Estimate block: the tinted block spans the 95% CI, the dark bar marks the estimate. Outlined only when the CI includes the null."""
    a, b = span if span is not None else (pos - h / 2, pos + h / 2)
    fc, ec = (to_rgba(color, 0.26), "none") if sig else ((1, 1, 1, 0), color)
    if horizontal:
        ax.add_patch(Rectangle((lo, a), hi - lo, b - a, fc=fc, ec=ec, lw=0.5, ls=(0, (2, 1.2)), zorder=z))
        ax.plot([est, est], [a, b], color=color, lw=1.6, solid_capstyle="butt", zorder=z + 1)
    else:
        ax.add_patch(Rectangle((a, lo), b - a, hi - lo, fc=fc, ec=ec, lw=0.5, ls=(0, (2, 1.2)), zorder=z))
        ax.plot([a, b], [est, est], color=color, lw=1.6, solid_capstyle="butt", zorder=z + 1)


def ruler(ax, axis="x", cmap=None, norm=None, f=None, th=0.045):
    """Image ruler: the axis line is drawn in the colour ramp of the CT map it measures, so plots and images share one key."""
    cmap, norm = cmap or NWU_DIV, norm or NWU_NORM
    W, H = ax.figure.get_size_inches(); p = ax.get_position()
    lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim(); g = np.linspace(lo, hi, 256); v = f(g) if f else g
    rgb = cmap(norm(v))[:, :3]
    if axis == "x":
        fr, gp = th / (p.height * H), 0.012 / (p.height * H)
        ia = ax.inset_axes([0, -fr - gp, 1, fr]); ia.imshow(rgb[None], aspect="auto", extent=(lo, hi, 0, 1), interpolation="bilinear")
        ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0, pad=5.5)
    else:
        fr, gp = th / (p.width * W), 0.012 / (p.width * W)
        ia = ax.inset_axes([-fr - gp, 0, fr, 1]); ia.imshow(rgb[:, None], aspect="auto", extent=(0, 1, lo, hi), origin="lower", interpolation="bilinear")
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0, pad=5.5)
    ia.set_axis_off(); return ia


''')
sub('c = r.get("color", color); eye(ax, yy, r["est"], r["lo"], r["hi"], c, log=log, sig=sig, ms=r.get("ms", 3.6), h=0.62)',
    'c = r.get("color", color); eye(ax, yy, r["est"], r["lo"], r["hi"], c, log=log, sig=sig, h=0.5)')

# ---------------- Fig 1d: ruler
sub('''    ax.set_xlim(-14.5, 19.5); ax.set_ylim(-1.58, 1.58); ax.set_yticks([]); spine(ax, left=False)''',
    '''    ax.set_xlim(-14.5, 19.5); ax.set_ylim(-1.58, 1.58); ax.set_yticks([]); spine(ax, left=False); ruler(ax)''')

# ---------------- Fig 2
sub('''        ax.set_xlim(-15, 25); ax.set_ylim(-1.1, 1.1); ax.set_yticks([]); spine(ax, left=False); ax.set_xticks([-10, 0, 10, 20]); ax.tick_params(labelsize=4.7)''',
    '''        ax.set_xlim(-15, 25); ax.set_ylim(-1.1, 1.1); ax.set_yticks([]); spine(ax, left=False); ax.set_xticks([-10, 0, 10, 20]); ruler(ax, th=0.035); ax.tick_params(labelsize=4.7, pad=4.5)''')
sub('ax = F.ax(0.5, yb + 0.78, 2.7, 1.6); landscape(ax, Z, xe, ye, np.arange(6, 31, 2), [10, 15, 20, 25])',
    'ax = F.ax(0.5, yb + 0.45, 3.05, 1.95); landscape(ax, Z, xe, ye, np.arange(6, 31, 2), [10, 15, 20, 25])')
sub('ax.set_xlim(-7.5, 13.5); ax.set_ylim(6.5, 21.5)\n', 'ax.set_xlim(-7.5, 13.5); ax.set_ylim(6.5, 21.5); ruler(ax)\n')
between('    at = F.ax(0.5, yb + 0.38', '    F.cbar(RISK, Normalize(6, 30), 3.85', '')
sub('F.cbar(RISK, Normalize(6, 30), 3.85, yb + 0.9, 0.06, 1.35,', 'F.cbar(RISK, Normalize(6, 30), 3.72, yb + 0.6, 0.06, 1.6,')
sub('''    ax.plot(WP.quintile, WP.pct, color=WATER, lw=0.8, zorder=2)
    for i_, r in WP.iterrows():
        eye(ax, r.quintile, r.pct, r.lo, r.hi, WATER, log=False, horizontal=False, ms=3.6)''',
'''    ax.plot(WP.quintile, WP.pct, color=INF, lw=0.6, alpha=0.7, zorder=2)
    for i_, r in WP.iterrows():
        eye(ax, r.quintile, r.pct, r.lo, r.hi, INF, horizontal=False, h=0.56)''')
sub('''    ax.set_ylabel("% infarcted (mean of patients, 95% CI)"); ax.set_xlabel("water fifth")''',
    '''    ax.set_ylabel("% infarcted (mean of patients, 95% CI)"); ax.set_xlabel("water fifth")
    qm = rd("fd3_wp_patient.csv").groupby("q").nwu.median().values; ruler(ax, f=lambda g: np.interp(g, np.arange(1, 6), qm))''')
sub('c = INF if E_[k_] >= 1.4 else WATER if E_[k_ + 1] <= -1.4 else INK3', 'c = INF if E_[k_] >= 1.4 else "#9AA3B2" if E_[k_ + 1] <= -1.4 else "#C9CDD4"')
sub('ax.bar(E_[k_] + 1.5, h_[k_], width=2.6, color=c, alpha=0.85, lw=0)', 'ax.bar(E_[k_] + 1.5, h_[k_], width=2.5, color=c, lw=0)')
between('    yd = 7.62', '    F.save("Figure2_water_marks_dying_penumbra")', '')
sub('    F = Fig(9.6)\n', '    F = Fig(7.72)\n')

# ---------------- Fig 3: a, b Grotta (no ribbons), c odds; drop beeswarm and mediation
sub('    F = Fig(8.2)\n', '    F = Fig(5.85)\n')
sub('ax = F.ax(1.0, 2.9, 3.2, 1.45); H_ = 0.44; ys = [2, 1, 0]; cums = []', 'ax = F.ax(0.95, 2.9, 2.6, 1.45); H_ = 0.6; ys = [2, 1, 0]; cums = []')
between('    for (ya, ca), (yb_, cb_) in zip(zip(ys[:-1], cums[:-1]), zip(ys[1:], cums[1:])):', '    for k in range(7):\n        ax.text((k + 0.5) * 100 / 7, 2.6', '')
sub('ax.set_ylim(-0.35, 2.75)', 'ax.set_ylim(-0.4, 2.75)')
between('    F.head(4.55, 2.3, "c", "", "Water-laden share by 3-month mRS")', '    F.save("Figure3_water_and_disability")', '''    F.head(3.85, 2.3, "c", "", "Odds of a worse 3-month mRS (ordinal logistic models)")
    rows = [{"label": "Per +2% water, adjusted for core and penumbra", "est": 1.3285, "lo": 1.0823, "hi": 1.6307},       # I2-rob
            {"label": "Per +2% water, eTICI 2c–3", "est": 1.6562, "lo": 1.3019, "hi": 2.1068},
            {"label": "Water ≥ 4% vs < 4%", "est": 2.2458, "lo": 1.0369, "hi": 4.8640},
            {"label": "Per +10% water-laden share, eTICI 2c–3", "est": 2.3738, "lo": 1.5583, "hi": 3.6161}]   # N1
    est_axes(F, 5.55, 2.85, 0.72, 1.3, rows, (0.8, 5.5), [1, 2, 4], "common OR, log scale", ci_x=6.36, lab_x=5.5, color=WATER_SEQ(0.85), unit="OR (95% CI)")
''')

# ---------------- Fig 4: scatter with water ruler, information bars, odds blocks
between('    gx, gy = np.meshgrid(', '    ax.axhline(4, color=INK3', '')
sub('ax.scatter(x, yv, s=5 + P4.pen_cov_ml / 7, c=P4.lost_pct.clip(0, 60), cmap=RISK, vmin=0, vmax=60, edgecolors=INK2, linewidths=0.3, zorder=3)',
    'ax.scatter(x, yv, s=13, c=P4.lost_pct.clip(0, 60), cmap=RISK, vmin=0, vmax=60, edgecolors=INK2, linewidths=0.35, zorder=3)')
sub('''    ax.set_xlabel("onset to CT (h, log scale)"); ax.set_ylabel("median penumbral NWU (%)")''',
    '''    ax.set_xlabel("onset to CT (h, log scale)"); ax.set_ylabel("median penumbral NWU (%)"); ruler(ax, "y")''')
between('    at = F.ax(0.55, 2.72, 2.85, 0.36)', '    F.cbar(RISK, Normalize(0, 60), 0.75, 6.48', '')
sub('''F.cbar(RISK, Normalize(0, 60), 0.75, 6.48, 1.0, 0.05, "colour: % of penumbra infarcted", [0, 30, 60]); F.t(2.05, 6.49, "area: penumbra volume", fontsize=5.0, color=INK3, va="center")''',
    '''F.cbar(RISK, Normalize(0, 60), 0.75, 6.48, 1.0, 0.05, "colour: % of penumbra infarcted", [0, 30, 60])''')
sub('    ax = F.ax(0.55, 3.15, 2.85, 2.95); spine(ax, grid="both")', '    ax = F.ax(0.6, 2.85, 3.0, 3.25); spine(ax, grid="both")')
between('    ax = F.ax(5.0, 2.95, 2.05, 1.25); spine(ax, left=False, grid="x")', '    F.t(5.0, 4.62, "Ratio water/time', '''    ax = F.ax(5.25, 2.9, 1.8, 1.3); spine(ax, left=False, grid="x")
    data = [("Penumbral infarction", 25.76, 2.97), ("3-month mRS", 14.17, 1.87)]                     # F4
    for i, (nm, w_, t_) in enumerate(data):
        y = 1.2 - i * 1.25
        ax.barh(y + 0.19, w_, height=0.34, color=WATER, lw=0); ax.barh(y - 0.19, t_, height=0.34, color=TIME, lw=0)
        ax.text(w_ - 0.6, y + 0.19, f"water {w_:.1f}", ha="right", va="center", fontsize=5.0, color="white")
        ax.text(t_ + 0.6, y - 0.19, f"time from onset {t_:.1f}", ha="left", va="center", fontsize=5.0, color=INK2)
        ax.text(-0.9, y, nm, ha="right", va="center", fontsize=5.6, color=INK)
    ax.set_xlim(0, 30); ax.set_ylim(-0.5, 1.7); ax.set_yticks([]); ax.set_xlabel("likelihood-ratio χ² (1 df, n = 67)")
''')
sub('F.t(5.0, 4.62, "Ratio water/time: 8.7 (infarction), 7.6 (mRS)", fontsize=5.0, color=INK3)', 'F.t(4.25, 4.62, "Water carries 8.7 times the information of time for infarction and 7.6 times for mRS", fontsize=5.0, color=INK2)')
sub('    F.t(4.25, 6.62, "Wake-up stroke (onset unknown, n = 40): OR 1.09 per +2% water (1.03–1.16), P = 0.004", fontsize=4.9, color=INK3)\n', '')
sub('    F = Fig(7.9)\n', '    F = Fig(7.75)\n')

# ---------------- Fig 5: blocks, ruler; drop d, e
sub('''        ax.plot([a_ + 0.15, b_ - 0.15], [r.pct, r.pct], color=WATER, lw=1.1, solid_capstyle="butt", zorder=3)
        eye(ax, xc, r.pct, r.lo, r.hi, WATER, log=False, horizontal=False, h=1.5, ms=3.4)''',
    '''        eye(ax, xc, r.pct, r.lo, r.hi, INF, horizontal=False, span=(a_ + 0.15, b_ - 0.15))''')
sub('ax.text(10.8, G4.lo.iloc[-1] - 0.8, "eTICI 3 ≤ 2 h", fontsize=5.0, color=WATER, ha="center", va="top")',
    'ax.text(10.8, G4.lo.iloc[-1] - 0.8, "eTICI 3 ≤ 2 h", fontsize=5.2, color=INF, ha="center", va="top")')
sub('ax.set_xlabel("Voxel net water uptake (%); bars span each bin")', 'ax.set_xlabel("Voxel net water uptake (%); blocks span each bin"); ruler(ax)')
sub('''        ax.plot(xx, s.pct, color=c, lw=1.1, zorder=3)
        for xk, (_, r) in zip(xx, s.iterrows()):
            eye(ax, xk, r.pct, r.lo, r.hi, c, log=False, horizontal=False, ms=3.6)''', '''        ax.plot(xx, s.pct, color=c, lw=0.7, zorder=2)
        for xk, (_, r) in zip(xx, s.iterrows()):
            eye(ax, xk, r.pct, r.lo, r.hi, c, horizontal=False, h=0.2)''')
sub('[("NWU < 4%", WATER_SEQ(0.45), "water < 4%", -0.06), ("NWU >= 4%", WATER_SEQ(0.95), "water ≥ 4%", 0.06)]', '[("NWU < 4%", WATER_SEQ(0.55), "water < 4%", -0.12), ("NWU >= 4%", WATER_SEQ(0.95), "water ≥ 4%", 0.12)]')
sub('ax.set_xlim(-0.3, 2.15); ax.set_ylim(0, 34)', 'ax.set_xlim(-0.35, 2.2); ax.set_ylim(0, 34)')
sub('ax.text(2.2, s.pct.values[-1], lb, color=c, fontsize=5.4, va="center")', 'ax.text(2.27, s.pct.values[-1], lb, color=c, fontsize=5.4, va="center")')
sub('''[("Adjusted OR per hour:", INK2), ("water < 4%: 1.54 (1.17–2.02)", WATER_SEQ(0.45)), ("water ≥ 4%: 1.44 (1.17–1.78)", WATER_SEQ(0.95)), ("interaction P = 0.42", INK3)]''',
    '''[("Adjusted OR per hour of delay:", INK2), ("water < 4%: 1.54 (1.17–2.02)", WATER_SEQ(0.6)), ("water ≥ 4%: 1.44 (1.17–1.78)", WATER_SEQ(0.95))]''')
between('    F.head(0.05, 4.65, "d", "", "Delay and penumbra lost', '    F.save("Figure5_not_a_write_off")', '')
sub('    F = Fig(8.3)\n', '    F = Fig(5.65)\n')

# ---------------- Fig 6: larger imaging, swelling blocks with swelling ruler
between('    a1 = F.ax(0.1, 0.5, 1.6, 1.6)', '    F.save("Figure6_swelling_and_regional_water")', '''    T = 2.1
    a1 = F.ax(0.1, 0.5, T, T); tile(a1, e, b, "csf"); cont(a1, e["pen"], b, SWELL, 0.8)
    mxl = float(np.atleast_1d(e["midx"])[0]); a1.axvline(mxl - b[2], color="white", lw=0.5, ls=(0, (3, 2))); lab(a1, "NCCT; blue: CSF < 15 HU", fs=5.0); lab(a1, "orange line: penumbra", loc="bl", fs=5.0)
    hz = 22; sws = smooth_in(e["sw15"], e["pen"], 3.0); dbr = ndi.distance_transform_edt(e["brain"]); okz = e["pen"] & (dbr > 8) & (dbr < 26); sws[~(okz if okz.sum() > 50 else e["pen"])] = np.nan
    iy, ix = np.unravel_index(np.nanargmax(sws), sws.shape); mx = int(round(2 * mxl - ix))
    for k, (zx, c, t, flip, yy) in enumerate([(ix, SWELL, "ischaemic", False, 0.5), (mx, WATER, "mirror (flipped)", True, 1.6)]):
        zz = (iy - hz, iy + hz, zx - hz, zx + hz); az = F.ax(2.4, yy, 1.0, 1.0); img = comp(e, zz, "csf")
        az.imshow(img[:, ::-1] if flip else img, interpolation="bilinear"); az.set_xticks([]); az.set_yticks([])
        for s_ in az.spines.values():
            s_.set_edgecolor(c); s_.set_linewidth(1.3)
        cs_ = crop(e["csf"].astype(float), zz, 0); br_ = crop(e["brain"].astype(float), zz, 0) > 0
        lab(az, f"{t}", fs=4.8); lab(az, f"CSF {100 * cs_[br_].mean():.0f}% of window", loc="bl", fs=5.0)
        a1.add_patch(Rectangle((zx - b[2] - hz, iy - b[0] - hz), 2 * hz, 2 * hz, fill=False, ec=c, lw=0.9))
    F.t(3.58, 0.55, "Swelling score", fontsize=6.0, color=INK)
    F.t(3.58, 0.72, "CSF % on the mirror\\nminus CSF % on the\\nischaemic side, in a\\n15 mm window.\\n\\n> 0 = CSF effaced", fontsize=5.1, color=INK2, linespacing=1.3)
    F.t(3.58, 2.25, f"this case: water {sgn(I.im2_nwu_pen_med)}%\\n{100 * I.lost:.0f}% of penumbra infarcted", fontsize=4.9, color=INK3, linespacing=1.3)
    a4 = F.ax(4.95, 0.5, T, T); tile(a4, e, b, "sw", outline=INF); lab(a4, "swelling score; red line: final infarct", fs=5.0)
    F.cbar(SW_DIV, SW_NORM, 5.1, 2.75, 1.8, 0.05, "swelling score (points)", [-20, 0, 15, 30])

    F.head(0.05, 3.25, "b", "", "Observed infarction by swelling score within voxel-water strata, all 143 patients")
    SW = rd("fd_curve_swelling.csv"); SA = rd("fd_curve_swelling_all.csv").sort_values("bin")
    ax = F.ax(0.6, 3.7, 4.25, 1.55); spine(ax, grid="y")
    for wv, c, lb, dx in [("NWU < 2%", WATER_SEQ(0.55), "voxel NWU < 2%", -0.15), ("NWU >= 2%", WATER_SEQ(0.95), "voxel NWU ≥ 2%", 0.15)]:
        s_ = SW[SW.water == wv].sort_values("bin"); xx = s_.bin.values + dx; ax.plot(xx, s_.pct, color=c, lw=0.7, zorder=2)
        for xk, (_, r) in zip(xx, s_.iterrows()):
            eye(ax, xk, r.pct, r.lo, r.hi, c, horizontal=False, h=0.26)
        ax.text(5.42, s_.pct.values[-1], lb, color=c, fontsize=5.4, va="center")
    ax.set_xticks(range(6)); ax.set_xticklabels([t.replace("<=", "≤").replace("-", "−") for t in SA.label], fontsize=5.0); ax.set_xlim(-0.45, 5.35); ax.set_ylim(0, 38)
    ax.set_xlabel("swelling score (points; > 0 = CSF effaced)"); ax.set_ylabel("% of penumbra infarcted")
    ruler(ax, cmap=SW_DIV, norm=SW_NORM, f=lambda g: np.interp(g, np.arange(6), [-15, -6.5, 0, 6.5, 15, 25]))
    F.t(5.75, 4.75, "Adjusted OR per +10 points:\\n1.20 (1.10–1.30), with water\\nand four perfusion maps", fontsize=5.0, color=INK2, linespacing=1.45)
''')
sub('    F = Fig(5.75); sid = ROLE("fig6")[0]', '    F = Fig(5.85); sid = ROLE("fig6")[0]')

sub('for fn in [fig1, fig2, fig3, fig4, fig5, fig6, figS1]:', 'for fn in [fig1, fig2, fig3, fig4, fig5, fig6]:')
open("fig_render8.py", "w").write(s); print("built")
