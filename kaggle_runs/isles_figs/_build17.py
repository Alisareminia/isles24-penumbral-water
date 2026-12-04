"""fig_render17: Fig 1a follow-up DWI and penumbral fate tiles at the same size (1.3 in), labels re-placed under each."""
s = open("fig_render16.py").read()
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:80], s.count(a)); s = s.replace(a, b)
sub('ad = F.ax(4.3, 0.62, 1.12, 1.12); tile(ad', 'ad = F.ax(4.3, 0.62, 1.3, 1.3); tile(ad')
sub('af = F.ax(5.6, 0.62, 1.5, 1.5); tile(af', 'af = F.ax(5.82, 0.62, 1.3, 1.3); tile(af')
sub('F.t(4.3, 1.82, "final infarct", fontsize=5.4, color=INK2, va="center"); F.line([4.85, 5.02], [1.82, 1.82], color=INF, lw=1.0)',
    'F.t(4.3, 2.06, "final infarct", fontsize=5.4, color=INK2, va="center"); F.line([4.85, 5.02], [2.06, 2.06], color=INF, lw=1.0)')
sub('F.t(4.86, 2.0, "penumbra ∩ final infarct\\n→ infarcted; otherwise saved"', 'F.t(4.95, 2.22, "penumbra ∩ final infarct\\n→ infarcted; otherwise saved"')
sub('FancyArrowPatch(((5.44) / W, 1 - (1.18 + F.oy) / F.h), ((5.58) / W, 1 - (1.18 + F.oy) / F.h)',
    'FancyArrowPatch(((5.65) / W, 1 - (1.27 + F.oy) / F.h), ((5.79) / W, 1 - (1.27 + F.oy) / F.h)')
sub('F.key(5.62, 2.3, [(SAVED, "penumbra saved")]); F.key(5.62, 2.45, [(INF, "penumbra infarcted")]); F.key(5.62, 2.6, [(CORE, "ischaemic core")])',
    'F.key(5.84, 2.06, [(SAVED, "penumbra saved")]); F.key(5.84, 2.21, [(INF, "penumbra infarcted")]); F.key(5.84, 2.36, [(CORE, "ischaemic core")])')
open("fig_render17.py", "w").write(s); print("ok")
