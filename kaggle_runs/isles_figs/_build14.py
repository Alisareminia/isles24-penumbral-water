"""fig_render14: tighten layouts (remove blank bands between titles and plots, and at figure bottoms).
Mechanism: F.oy offsets set per panel row and per panel; figure heights reduced to match."""
s = open("fig_render13.py").read()


def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:80], s.count(a)); s = s.replace(a, b)


# ---------------- Figure 1
sub('F = Fig(7.7); sid = ROLE("fig1")', 'F = Fig(7.14); sid = ROLE("fig1")')
sub('the fate of every penumbral voxel")\n', 'the fate of every penumbral voxel")\n    F.oy = -0.28\n')
sub('1 - 1.18 / F.h), ((5.58) / W, 1 - 1.18 / F.h)', '1 - (1.18 + F.oy) / F.h), ((5.58) / W, 1 - (1.18 + F.oy) / F.h)')
sub('"Net water uptake: each voxel against its mirror")\n', '"Net water uptake: each voxel against its mirror")\n    F.oy = -0.40\n')
sub('    F.head(3.75, 3.35, "c", "", "Penumbral fate on three slices through the lesion")\n',
    '    F.oy = -0.28\n    F.head(3.75, 3.35, "c", "", "Penumbral fate on three slices through the lesion")\n    F.oy = -0.40\n')
sub('    F.head(0.05, 5.95, "d", "", "Voxel water in saved and infarcted penumbra, all 143 patients")\n',
    '    F.oy = -0.40\n    F.head(0.05, 5.95, "d", "", "Voxel water in saved and infarcted penumbra, all 143 patients")\n    F.oy = -0.56\n')
sub('    F.head(3.75, 5.95, "e", "", "Study flow")\n', '    F.oy = -0.40\n    F.head(3.75, 5.95, "e", "", "Study flow")\n    F.oy = -0.50\n')
sub('(x0 / W, 1 - y0 / F.h), (x1 / W, 1 - y1 / F.h)', '(x0 / W, 1 - (y0 + F.oy) / F.h), (x1 / W, 1 - (y1 + F.oy) / F.h)')

# ---------------- Figure 2
sub('    F = Fig(7.72)\n', '    F = Fig(7.46)\n')
sub('ordered by median penumbral water (fixed selection rule)")\n', 'ordered by median penumbral water (fixed selection rule)")\n    F.oy = -0.08\n')
sub('"Observed infarction by voxel water and Tmax, all 143 patients")\n', '"Observed infarction by voxel water and Tmax, all 143 patients")\n    F.oy = -0.26\n')
sub('    F.head(4.45, yb, "c", "", "Within patients, higher-water fifths infarct more")\n',
    '    F.oy = -0.08\n    F.head(4.45, yb, "c", "", "Within patients, higher-water fifths infarct more")\n    F.oy = -0.26\n')

# ---------------- Figure 3
sub('    F = Fig(7.98)\n', '    F = Fig(7.1)\n')
sub('tissue fate and 3-month outcome")\n', 'tissue fate and 3-month outcome")\n    F.oy = -0.08\n')
sub('    legend_row(F, 2.93, "water-laden = voxel NWU ≥ 4%")\n    F.oy = 1.0\n', '    legend_row(F, 2.93, "water-laden = voxel NWU ≥ 4%")\n    F.oy = 0.92\n')
sub('"3-month mRS by thirds of the water-laden share (eTICI 2c–3, n = 86)")\n', '"3-month mRS by thirds of the water-laden share (eTICI 2c–3, n = 86)")\n    F.oy = 0.92 - 0.36\n')
sub('    F.head(3.85, 2.3, "c", "", "3-month mRS across the water-laden share (eTICI 2c–3, n = 86)")\n',
    '    F.oy = 0.92\n    F.head(3.85, 2.3, "c", "", "3-month mRS across the water-laden share (eTICI 2c–3, n = 86)")\n    F.oy = 0.92 - 0.26\n')
sub('F.t(4.3, 4.82, "Bands: share', 'F.t(4.3, 4.68, "Bands: share')
sub('    F.head(0.05, 5.2, "d", "", "Odds of a worse 3-month mRS (ordinal logistic models)")\n',
    '    F.oy = 0.92 - 0.45\n    F.head(0.05, 5.2, "d", "", "Odds of a worse 3-month mRS (ordinal logistic models)")\n    F.oy = 0.92 - 0.53\n')

# ---------------- Figure 4
sub('    F = Fig(7.9)\n', '    F = Fig(7.15)\n')
sub('"Two patients imaged 1–3 h after onset, with low and high penumbral water")\n', '"Two patients imaged 1–3 h after onset, with low and high penumbral water")\n    F.oy = -0.08\n')
sub('    legend_row(F, 2.93)\n    F.oy = 1.05\n', '    legend_row(F, 2.93)\n    F.oy = 0.97\n')
sub('of penumbral water and of time from onset (n = {n4})")\n', 'of penumbral water and of time from onset (n = {n4})")\n    F.oy = 0.97 - 0.36\n')
sub('    F.head(4.2, 2.3, "c", "", "Prognostic information: likelihood-ratio χ² of water and of time")\n',
    '    F.oy = 0.97\n    F.head(4.2, 2.3, "c", "", "Prognostic information: likelihood-ratio χ² of water and of time")\n    F.oy = 0.97 - 0.30\n')
sub('    F.head(4.2, 4.85, "d", "", "Water and time in one model: odds ratio per SD")\n',
    '    F.head(4.2, 4.85, "d", "", "Water and time in one model: odds ratio per SD")\n    F.oy = 0.97 - 0.40\n')
sub('est_axes(F, 5.3, 5.25, 0.75, 1.0, rows, (0.7, 6.5), [1, 2, 4], "OR per SD, log scale", ci_x=6.15, lab_x=5.25)',
    'est_axes(F, 5.35, 5.25, 0.9, 1.0, rows, (0.7, 6.5), [1, 2, 4], "OR per SD, log scale", ci_x=6.35, lab_x=5.3)')

# ---------------- Figure 5
sub('    F = Fig(5.82)\n', '    F = Fig(5.36)\n')
sub('(eTICI 3 ≤ 2 h after CT; three cases by a fixed rule)")\n', '(eTICI 3 ≤ 2 h after CT; three cases by a fixed rule)")\n    F.oy = -0.10\n')
sub('    legend_row(F, 2.98)\n    F.oy = 1.05\n', '    legend_row(F, 2.9)\n    F.oy = 0.87\n')
sub('within 2 h (n = 39), with all patients for reference")\n', 'within 2 h (n = 39), with all patients for reference")\n    F.oy = 0.87 - 0.18\n')
sub('    F.head(3.95, 2.4, "c", "", "Observed infarction by CT-to-reperfusion delay (eTICI 2c–3, n = 65)")\n',
    '    F.oy = 0.87\n    F.head(3.95, 2.4, "c", "", "Observed infarction by CT-to-reperfusion delay (eTICI 2c–3, n = 65)")\n    F.oy = 0.87 - 0.22\n')

# ---------------- Figure 6
sub('    F = Fig(5.85); sid = ROLE("fig6")', '    F = Fig(5.14); sid = ROLE("fig6")')
sub('(illustrative case, chosen by eye)")\n', '(illustrative case, chosen by eye)")\n    F.oy = -0.16\n')
sub('    F.head(0.05, 3.25, "b", "", "Observed infarction by swelling score within voxel-water strata, all 143 patients")\n',
    '    F.oy = -0.26\n    F.head(0.05, 3.25, "b", "", "Observed infarction by swelling score within voxel-water strata, all 143 patients")\n    F.oy = -0.46\n')

open("fig_render14.py", "w").write(s)
print("ok")
