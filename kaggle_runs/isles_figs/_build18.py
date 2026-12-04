"""fig_render18: Fig 5c on the door clock (n = 86, matches G1 models); Fig 3c redrawn as model-standardised outcome curves (not stacked bands)."""
s = open("fig_render17.py").read()
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:80], s.count(a)); s = s.replace(a, b)
# ---- Fig 5c: door-clock delay
sub('"Observed infarction by CT-to-reperfusion delay (eTICI 2c–3, n = 65)"', '"Observed infarction by CT-to-reperfusion delay (eTICI 2c–3, n = 86)"')
sub('DL = rd("fd_curve_delay.csv")', 'DL = rd("fd4_curve_delay.csv")')
# ---- Fig 3c: replace smoothed stacked bands
a = s.index('    F.head(3.85, 2.3, "c", "", "3-month mRS across the water-laden share')
b = s.index('    F.oy = 0.92 - 0.45\n    F.head(0.05, 5.2, "d"')
new = '''    F.head(3.85, 2.3, "c", "", "Adjusted 3-month outcome by water-laden share (eTICI 2c–3, n = 85)")
    F.oy = 0.92 - 0.26
    g, C = mrs_curves()
    ax = F.ax(4.3, 2.85, 2.5, 1.45); spine(ax, grid="y")
    for key, c, lb, dy in [("good", MRS7[0], "mRS 0–2, independent", 1), ("poor", MRS7[5], "mRS 4–6, dependent or dead", -1)]:
        ax.fill_between(g, C[key + "_lo"], C[key + "_hi"], color=c, alpha=0.16, lw=0, zorder=2)
        ax.plot(g, C[key], color=c, lw=1.3, zorder=3)
        i0 = 2 if dy > 0 else -2; ax.text(g[i0], C[key + "_hi"].values[i0] + 2.5, lb, color=c, fontsize=5.4, ha="left" if dy > 0 else "right", va="bottom")
    sh = 100 * MRSB.share.values
    ax.vlines(sh, -6.5, -2.5, color=INK2, lw=0.45, zorder=3)
    top = 10 * np.ceil((max(C.good_hi.max(), C.poor_hi.max()) + 9) / 10)
    ax.set_xlim(g[0], g[-1]); ax.set_ylim(-7, top); ax.set_yticks(np.arange(0, top + 1, 20)); ax.set_yticklabels([f"{v:.0f}" for v in np.arange(0, top + 1, 20)])
    ax.set_xlabel("water-laden share of penumbra (%)"); ax.set_ylabel("probability at 3 months (%)")
    F.t(4.3, 4.68, "Lines: ordinal logistic model, standardised to the cohort's age, NIHSS, core\\nand penumbra volume; bands: 95% patient-bootstrap CI; ticks: individual patients", fontsize=4.8, color=INK3)

'''
s = s[:a] + new + s[b:]
# ---- helper: g-computation curves from the eTICI 2c-3 ordinal model (as N1: cs10 + age + nihss + log core + log penumbra)
helper = '''
from scipy.special import expit
from statsmodels.miscmodels.ordinal_model import OrderedModel
MRSB = None
def mrs_curves(nb=1000):
    global MRSB
    B = PATS[PATS.tici.isin(["2c", "3"]) & PATS.mrs90.notna() & PATS.age.notna() & PATS.nihss.notna() & PATS.core_ml.notna()].reset_index(drop=True); MRSB = B
    X = pd.DataFrame({"cs10": 10 * B.share, "age": B.age, "nihss": B.nihss, "l_core": np.log1p(B.core_ml), "l_pen": np.log1p(B.pen_cov_ml)}).values
    y = B.mrs90.astype(int).values; g = np.linspace(20, 70, 51)
    def one(Xd, yd):
        lv, yi = np.unique(yd, return_inverse=True)
        m = OrderedModel(yi, Xd, distr="logit"); r = m.fit(method="bfgs", disp=False, maxiter=1000)
        beta = r.params[:Xd.shape[1]]; cut = m.transform_threshold_params(r.params)      # -inf, t1..tK-1, inf
        k2 = np.searchsorted(lv, 2, side="right"); k3 = np.searchsorted(lv, 3, side="right")   # categories <= 2, <= 3
        good, poor = [], []
        for v in g:
            Xs = Xd.copy(); Xs[:, 0] = v / 10; xb = Xs @ beta
            good.append(expit(cut[k2] - xb).mean()); poor.append(1 - expit(cut[k3] - xb).mean())
        return np.array(good), np.array(poor), beta[0]
    G0, P0, b0 = one(X, y); rg = np.random.default_rng(2026); GB, PB = [], []
    for _ in range(nb):
        ix = rg.integers(0, len(y), len(y))
        try:
            gb, pb, _ = one(X[ix], y[ix]); GB.append(gb); PB.append(pb)
        except Exception:
            pass
    GB, PB = np.array(GB), np.array(PB)
    C = pd.DataFrame({"g": g, "good": 100 * G0, "good_lo": 100 * np.percentile(GB, 2.5, 0), "good_hi": 100 * np.percentile(GB, 97.5, 0),
                      "poor": 100 * P0, "poor_lo": 100 * np.percentile(PB, 2.5, 0), "poor_hi": 100 * np.percentile(PB, 97.5, 0)})
    print("Fig3c n", len(y), "OR per 10% share", round(float(np.exp(b0)), 3), "boots", len(GB), flush=True); print(C.iloc[::10].round(1), flush=True)
    C.to_csv("/kaggle/working/fd18_mrs_curves.csv", index=False)
    return g, C

def fig3():'''
sub('\ndef fig3():', helper)
open("fig_render18.py", "w").write(s); print("ok")
