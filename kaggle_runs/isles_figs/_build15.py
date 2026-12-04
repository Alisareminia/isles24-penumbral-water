"""fig_render15: fix Fig 3 clipping, widen Fig 2 gallery to full width, move Fig 6 colour bar into the empty middle column."""
s = open("fig_render14.py").read()
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:80], s.count(a)); s = s.replace(a, b)
# Fig 3: give panel d its axis back
sub('    F = Fig(7.1)\n', '    F = Fig(7.4)\n')
# Fig 2: gallery tiles 1.0 -> 1.06 in (fills the width); everything below moves down 0.18 in
sub('    F = Fig(7.46)\n', '    F = Fig(7.64)\n')
sub('tw, gp, x0, y0 = 1.0, 0.04, 0.5, 0.66', 'tw, gp, x0, y0 = 1.06, 0.04, 0.5, 0.66')
sub('F.t(0.33, 3.98, "Voxel water"', 'F.t(0.33, 4.16, "Voxel water"')
sub('ax = F.ax(xx + 0.03, 3.8, tw - 0.06, 0.36)', 'ax = F.ax(xx + 0.03, 3.98, tw - 0.06, 0.36)')
sub('F.t(x0 + 3 * (tw + gp) - gp / 2, 4.33,', 'F.t(x0 + 3 * (tw + gp) - gp / 2, 4.51,')
sub('    legend_row(F, 4.58)\n\n    yb = 4.95\n', '    legend_row(F, 4.76)\n\n    yb = 5.13\n')
# Fig 6: colour bar under the explanation text in the middle column; panel b moves up 0.35 in
sub('    F = Fig(5.14); sid = ROLE("fig6")', '    F = Fig(4.8); sid = ROLE("fig6")')
sub('F.t(3.58, 2.25, f"this case:', 'F.t(3.58, 1.62, f"this case:')
sub('F.cbar(SW_DIV, SW_NORM, 5.1, 2.75, 1.8, 0.05, "swelling score (points)", [-20, 0, 15, 30])',
    'F.cbar(SW_DIV, SW_NORM, 3.62, 2.28, 1.18, 0.05, "swelling score (points)", [-20, 0, 15, 30])')
sub('    F.oy = -0.26\n    F.head(0.05, 3.25, "b"', '    F.oy = -0.61\n    F.head(0.05, 3.25, "b"')
sub('all 143 patients")\n    F.oy = -0.46\n', 'all 143 patients")\n    F.oy = -0.81\n')
open("fig_render15.py", "w").write(s); print("ok")
