"""fig_render16: P values inside figures, only where a panel shows a comparison (plan: results/paper2_figure_tests_plan.md).
New tests T1-T4 read from fd5_tests.csv (kernel isles24-fig-stats); registered P values reused unchanged."""
s = open("fig_render15.py").read()


def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:80], s.count(a)); s = s.replace(a, b)


sub('PATS = rd("fd3_patients.csv"); PATS["lost_pct"] = 100 * PATS.lost_frac\n',
    'PATS = rd("fd3_patients.csv"); PATS["lost_pct"] = 100 * PATS.lost_frac\n'
    'TST = rd("fd5_tests.csv")\n'
    'def tst(test, key=""):\n'
    '    r = TST[(TST.test == test) & TST.analysis.str.contains(key, regex=False)].iloc[0]; return float(r.p), int(r.n)\n'
    'pcol = lambda p: ptxt(p).replace("P = ", "").replace("P < ", "<")\n')

# Fig 1d: saved vs infarcted, paired by patient
sub('    ax.set_xlabel("Voxel net water uptake (%), each patient weighted equally")\n',
    '    ax.set_xlabel("Voxel net water uptake (%), each patient weighted equally")\n'
    '    p1, n1 = tst("T1"); ax.text(19.3, 1.32, f"Paired by patient (n = {n1}):\\nWilcoxon signed-rank {ptxt(p1)}", ha="right", va="center", fontsize=5.0, color=INK2, linespacing=1.3)\n')

# Fig 2c: Q5 vs Q1 within patient
sub('    ax.text(1, -24, f"{dn}: lower", ha="left", va="center", fontsize=5.0, color="#6B7486")\n',
    '    ax.text(1, -24, f"{dn}: lower", ha="left", va="center", fontsize=5.0, color="#6B7486")\n'
    '    p2, _ = tst("T2"); ax.text(1, 70, f"Q5 vs Q1: Wilcoxon\\nsigned-rank {ptxt(p2)}", ha="left", va="top", fontsize=5.0, color=INK2, linespacing=1.3)\n')

# Fig 3b: mRS across thirds
sub('    ax.set_xlabel("patients (%)")\n',
    '    ax.set_xlabel("patients (%)")\n    p3, _ = tst("T3"); F.t(0.95, 4.72, f"Kruskal–Wallis test across thirds: {ptxt(p3)}", fontsize=5.0, color=INK2)\n')

# Fig 4b: infarction across thirds of water and of time (headroom for the P line)
sub('    top = max(r[2] for rr in R4.values() for r in rr) * 1.12\n', '    top = max(r[2] for rr in R4.values() for r in rr) * 1.22\n')
sub('        ax.set_xlabel(xl, labelpad=3)\n',
    '        ax.set_xlabel(xl, labelpad=3)\n'
    '        p4, _ = tst("T4", "water" if j == 0 else "time"); ax.text(-0.5, top * 0.995, f"Kruskal–Wallis {ptxt(p4)}", ha="left", va="top", fontsize=5.0, color=INK2)\n')

# Fig 4c: P column for each likelihood-ratio test (F4)
sub('    ax = F.ax(5.25, 2.9, 1.8, 1.3); spine(ax, left=False, grid="x")\n'
    '    data = [("Penumbral infarction", 25.76, 2.97), ("3-month mRS", 14.17, 1.87)]                     # F4\n'
    '    for i, (nm, w_, t_) in enumerate(data):\n',
    '    ax = F.ax(5.25, 2.9, 1.45, 1.3); spine(ax, left=False, grid="x")\n'
    '    data = [("Penumbral infarction", 25.76, 2.97, 3.870e-07, 0.08458), ("3-month mRS", 14.17, 1.87, 1.670e-04, 0.17176)]   # F4 (paper2_novelty_F.csv)\n'
    '    tr_ = ax.get_yaxis_transform(); ax.text(1.05, 1.72, "P", transform=tr_, fontsize=5.2, color=INK3, fontstyle="italic", va="bottom")\n'
    '    for i, (nm, w_, t_, pw_, pt_) in enumerate(data):\n')
sub('        ax.text(-0.9, y, nm, ha="right", va="center", fontsize=5.6, color=INK)\n',
    '        ax.text(-0.9, y, nm, ha="right", va="center", fontsize=5.6, color=INK)\n'
    '        ax.text(1.05, y + 0.19, pcol(pw_), transform=tr_, va="center", fontsize=5.0, color=INK); ax.text(1.05, y - 0.19, pcol(pt_), transform=tr_, va="center", fontsize=5.0, color=INK2)\n')
sub('ax.set_xlabel("likelihood-ratio χ² (1 df, n = 67)")', 'ax.set_xlabel("likelihood-ratio χ² (1 df)")')
sub('    F.t(4.25, 4.62, "Water carries 8.7 times the information of time for infarction and 7.6 times for mRS", fontsize=5.0, color=INK2)\n',
    '    F.t(4.25, 4.53, "Water carries 8.7 times the information of time for infarction and 7.6 times for mRS\\nn = 67 for infarction and 60 for mRS", fontsize=5.0, color=INK2, linespacing=1.35)\n')

# Fig 4d: P column (E3)
sub('"est": 3.013, "lo": 1.907, "hi": 4.760,', '"est": 3.013, "lo": 1.907, "hi": 4.760, "p": 2.276e-06,')
sub('"est": 1.293, "lo": 1.029, "hi": 1.625,', '"est": 1.293, "lo": 1.029, "hi": 1.625, "p": 0.02746,')
sub('"est": 3.074, "lo": 1.644, "hi": 5.750,', '"est": 3.074, "lo": 1.644, "hi": 5.750, "p": 0.0004384,')
sub('"est": 1.268, "lo": 0.817, "hi": 1.970,', '"est": 1.268, "lo": 0.817, "hi": 1.970, "p": 0.28995,')
sub('est_axes(F, 5.35, 5.25, 0.9, 1.0, rows, (0.7, 6.5), [1, 2, 4], "OR per SD, log scale", ci_x=6.35, lab_x=5.3)',
    'est_axes(F, 5.2, 5.25, 0.75, 1.0, rows, (0.7, 6.5), [1, 2, 4], "OR per SD, log scale", ci_x=6.03, p_x=6.84, lab_x=5.15)')

# Fig 5c: P for each adjusted OR per hour (G1)
sub('("water < 4%: 1.54 (1.17–2.02)", WATER_SEQ(0.6)), ("water ≥ 4%: 1.44 (1.17–1.78)", WATER_SEQ(0.95))',
    '("water < 4%: 1.54 (1.17–2.02), P = 0.002", WATER_SEQ(0.6)), ("water ≥ 4%: 1.44 (1.17–1.78), P < 0.001", WATER_SEQ(0.95))')

# Fig 6b: P for the adjusted OR (J1)
sub('"Adjusted OR per +10 points:\\n1.20 (1.10–1.30), with water\\nand four perfusion maps"',
    '"Adjusted OR per +10 points:\\n1.20 (1.10–1.30), P < 0.001,\\nwith water and four\\nperfusion maps"')

open("fig_render16.py", "w").write(s)
print("ok")
