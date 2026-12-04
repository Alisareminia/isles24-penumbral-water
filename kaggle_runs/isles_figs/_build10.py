"""Build fig_render10.py: replace patient-dot panels (Fig 3c beeswarm, Fig 4b scatter)."""
s = open("fig_render9.py").read()


def between(start, end, new):
    global s
    i = s.index(start); j = s.index(end, i); s = s[:i] + new + s[j:]


between('''    F.head(3.85, 2.3, "c", "", "Water-laden share by 3-month mRS, each reperfused patient")''', '''    F.head(0.05, 5.2, "d"''', '''    F.head(3.85, 2.3, "c", "", "3-month mRS across the water-laden share (eTICI 2c–3, n = 86)")
    B = PATS[PATS.tici.isin(["2c", "3"]) & PATS.mrs90.notna()].copy(); sh = 100 * B.share.values; mr = B.mrs90.values.astype(int)
    g = np.linspace(np.percentile(sh, 4), np.percentile(sh, 96), 200); Wk = np.exp(-0.5 * ((sh[None, :] - g[:, None]) / 6.0) ** 2)
    Pk = np.stack([(Wk * (mr[None, :] == k)).sum(1) / Wk.sum(1) for k in range(7)], 1) * 100; cum = np.c_[np.zeros(len(g)), np.cumsum(Pk, 1)]
    ax = F.ax(4.3, 2.85, 2.5, 1.45)
    for k in range(7):
        ax.fill_between(g, cum[:, k], cum[:, k + 1], color=MRS7[k], lw=0, zorder=2)
        if k < 6:
            ax.plot(g, cum[:, k + 1], color="white", lw=0.7, zorder=3)
        for xi, ha in [(0, "right"), (-1, "left")]:
            if Pk[xi, k] > 4.5:
                ax.text(g[xi] + (0.9 if xi else -0.9), (cum[xi, k] + cum[xi, k + 1]) / 2, str(k), ha=ha, va="center", fontsize=5.0, color=INK2)
    ax.vlines(sh, -7.5, -2.5, color=INK2, lw=0.45, zorder=3)
    ax.set_xlim(g[0], g[-1]); ax.set_ylim(-8, 100); ax.set_yticks([0, 50, 100]); ax.set_yticklabels(["0", "50", "100%"]); spine(ax)
    ax.set_xlabel("water-laden share of penumbra (%)"); ax.set_ylabel("patients by mRS")
    F.t(4.3, 4.82, "Bands: share of patients at each mRS, Gaussian-kernel smoothed (SD 6 points); ticks: individual patients", fontsize=4.8, color=INK3)

''')

between('''    F.head(0.05, 2.3, "b", "", "Penumbral water against time from onset (n = 67 with known onset)")''', '''    F.head(4.2, 2.3, "c"''', '''    P4 = PATS.dropna(subset=["onset_to_imaging_min", "im2_nwu_pen_med", "lost_pct"]).copy(); P4["h"] = P4.onset_to_imaging_min / 60; n4 = len(P4); print("fig4b n", n4)
    F.head(0.05, 2.3, "b", "", f"Penumbral infarction by thirds of penumbral water and of time from onset (n = {n4})")
    rng = np.random.default_rng(0); R4 = {}
    for col in ["im2_nwu_pen_med", "h"]:
        q = pd.qcut(P4[col], 3, labels=False); R4[col] = []
        for k in range(3):
            sub_ = P4[q == k]; v = sub_.lost_pct.values; bs = np.array([rng.choice(v, len(v)).mean() for _ in range(4000)])
            R4[col].append((v.mean(), *np.percentile(bs, [2.5, 97.5]), sub_[col].min(), sub_[col].max(), sub_[col].median(), len(v)))
        print("fig4b", col, [tuple(round(float(z), 2) for z in r) for r in R4[col]])
    top = max(r[2] for rr in R4.values() for r in rr) * 1.12
    spec = [("im2_nwu_pen_med", "thirds of median penumbral water", lambda a, b: f"{sgn(a)} to\\n{sgn(b)}%"),
            ("h", "thirds of time from onset", lambda a, b: f"{a:.1f} to\\n{b:.1f} h")]
    tgrey = ["#D3D6DC", "#A6ACB7", "#7A808C"]
    for j, (col, xl, fmt) in enumerate(spec):
        ax = F.ax(0.65 + j * 1.62, 2.95, 1.32, 2.75); spine(ax, grid="y", left=(j == 0))
        for k, (mu, lo_, hi_, a, b, med, nn) in enumerate(R4[col]):
            c = NWU_DIV(NWU_NORM(med)) if j == 0 else tgrey[k]
            ax.bar(k, mu, width=0.7, color=c, ec=INK3, lw=0.4, zorder=2)
            ax.plot([k, k], [lo_, hi_], color=INK, lw=0.9, solid_capstyle="round", zorder=3)
            ax.text(k, hi_ + top * 0.02, f"{mu:.0f}%", ha="center", va="bottom", fontsize=5.0, color=INK2)
        ax.set_xticks(range(3)); ax.set_xticklabels([fmt(r[3], r[4]) for r in R4[col]], fontsize=4.8, linespacing=1.15); ax.set_xlim(-0.6, 2.6); ax.set_ylim(0, top)
        ax.set_xlabel(xl, labelpad=3)
        if j == 0:
            ax.set_ylabel("% of penumbra infarcted (mean, 95% CI)")
        else:
            ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
    x_ = np.log10(P4.h); rho = pd.Series(x_.values).rank().corr(P4.im2_nwu_pen_med.rank().reset_index(drop=True))
    F.t(0.65, 6.25, f"Bars: water thirds coloured by their median NWU; time thirds in grey. Water and time barely correlate (Spearman ρ = {rho:.2f}).", fontsize=4.8, color=INK3)

''')
open("fig_render10.py", "w").write(s); print("built")
