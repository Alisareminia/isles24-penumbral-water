s = open("fig_render7.py").read()
def sub(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:90]); s = s.replace(a, b)
# signed numbers with true minus
sub('def est_axes(', 'def sgn(v, d=1):\n    return f"{v:+.{d}f}".replace("-", "−")\n\n\ndef est_axes(')
for a in ['f"NWU {I.im2_nwu_pen_med:+.1f}%"', 'f"Median penumbral NWU: {I.im2_nwu_pen_med:+.1f}%"', 'f"Case {i + 1}: median penumbral NWU {I.im2_nwu_pen_med:+.1f}%"', 'f"this case: water {I.im2_nwu_pen_med:+.1f}%']:
    cnt = s.count(a); s = s.replace(a, a.replace("{I.im2_nwu_pen_med:+.1f}", "{sgn(I.im2_nwu_pen_med)}")); assert cnt >= 1, a
sub('''f"{r['est']:.{d_}f}  ({r['lo']:.{d_}f}–{r['hi']:.{d_}f})"''',
    '''(f"{r['est']:.{d_}f}  ({r['lo']:.{d_}f} to {r['hi']:.{d_}f})" if r['lo'] < 0 else f"{r['est']:.{d_}f}  ({r['lo']:.{d_}f}–{r['hi']:.{d_}f})").replace("-", "−")''')
# Fig 1d labels above the curves
sub('''        ax.text(19.4, sg * 0.62, f"{nm} penumbra", ha="right", va="center", fontsize=5.6, color=INK)
        ax.text(19.4, sg * 0.32, f"median {med:+.1f}% (IQR {q1:+.1f} to {q3:+.1f})".replace("-", "−"), ha="right", va="center", fontsize=5.0, color=INK2)''',
'''        ax.text(-14.3, sg * 1.32, f"{nm} penumbra", ha="left", va="center", fontsize=5.6, color=ec)
        ax.text(-14.3 + (4.6 if f_ == 0 else 5.6), sg * 1.32, f"median {sgn(med)}% (IQR {sgn(q1)} to {sgn(q3)})", ha="left", va="center", fontsize=5.0, color=INK2)''')
sub('ax.set_xlim(-14.5, 19.5); ax.set_ylim(-1.15, 1.15)', 'ax.set_xlim(-14.5, 19.5); ax.set_ylim(-1.5, 1.5)')
# Fig 2c bins centred on zero
sub('E_ = np.arange(-20, 52, 3.0); h_, _ = np.histogram(dl.clip(-19.9, 50.9), E_)', 'E_ = np.arange(-19.5, 52, 3.0); h_, _ = np.histogram(dl.clip(-19.4, 49.4), E_)')
sub('c = INF if E_[k_] >= 1 else WATER if E_[k_ + 1] <= -1 else INK3', 'c = INF if E_[k_] >= 1.4 else WATER if E_[k_ + 1] <= -1.4 else INK3')
sub('ax.set_xlim(-20, 51)', 'ax.set_xlim(-20, 50)')
sub('up, dn = int((dl > 1).sum()), int((dl < -1).sum())', 'up, dn = int((dl >= 1.5).sum()), int((dl < -1.5).sum())')
sub('within ±1: {n - up - dn}', 'within ±1.5: {n - up - dn}')
sub('ax.text(50, ax.get_ylim()[1]', 'ax.text(49, ax.get_ylim()[1]')
# Fig 3c title
sub('"Water-laden share by 3-month mRS, each reperfused patient"', '"Water-laden share by 3-month mRS"')
# Fig 4b: no density contours
sub('    ax.contour(gx, gy, kd, levels=np.linspace(kd.max() * 0.15, kd.max() * 0.9, 5), colors=[HAIR], linewidths=0.5)\n', '')
sub('f"Spearman ρ = {rho:.2f}; grey lines: point density"', 'f"Spearman ρ = {rho:.2f}"')
# Fig 6c: point + CI, offset, no overlapping bands
sub('''    for wv, c, lb in [("NWU < 2%", WATER_SEQ(0.45), "voxel NWU < 2%"), ("NWU >= 2%", WATER_SEQ(0.95), "voxel NWU ≥ 2%")]:
        s_ = SW[SW.water == wv].sort_values("bin"); fan(ax, s_.bin, s_.pct, s_.lo, s_.hi, c, lw=1.2)
        ax.plot(s_.bin, s_.pct, "o", ms=3.2, mfc=c, mec="white", mew=0.6, zorder=6); ax.text(5.25, s_.pct.values[-1], lb, color=c, fontsize=5.2, va="center")''',
'''    for wv, c, lb, dx in [("NWU < 2%", WATER_SEQ(0.45), "voxel NWU < 2%", -0.08), ("NWU >= 2%", WATER_SEQ(0.95), "voxel NWU ≥ 2%", 0.08)]:
        s_ = SW[SW.water == wv].sort_values("bin"); xx = s_.bin.values + dx; ax.plot(xx, s_.pct, color=c, lw=1.1, zorder=3)
        for xk, (_, r) in zip(xx, s_.iterrows()):
            eye(ax, xk, r.pct, r.lo, r.hi, c, log=False, horizontal=False, ms=3.4)
        ax.text(5.3, s_.pct.values[-1], lb, color=c, fontsize=5.2, va="center")''')
open("fig_render7.py", "w").write(s); print("ok")
