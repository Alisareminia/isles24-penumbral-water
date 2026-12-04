"""FIGURE SIGNIFICANCE TESTS T1-T4 (pre-specified in results/paper2_figure_tests_plan.md, 2026-12-04)."""
import glob, os
import numpy as np, pandas as pd
from scipy import stats

OUT = "/kaggle/working"
find = lambda pat: sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True))
rows = []


def add(test, panel, desc, n, stat, p, note=""):
    rows.append({"test": test, "panel": panel, "analysis": desc, "n": n, "statistic": stat, "p": p, "note": note})
    print(test, panel, desc, n, stat, p, note, flush=True)


# T1: saved vs infarcted voxel water, paired by patient
V = pd.concat([pd.read_parquet(f, columns=["subject_id", "w", "nwu", "inf"]) for f in find("k_voxels.parquet")], ignore_index=True).dropna()


def wmed(x, w):
    o = np.argsort(x); x, w = x[o], w[o]; c = np.cumsum(w); return float(x[np.searchsorted(c, 0.5 * c[-1])])


pr = []
for s, g in V.groupby("subject_id"):
    a, b = g[g.inf == 0], g[g.inf == 1]
    if len(a) >= 50 and len(b) >= 50:
        pr.append((wmed(a.nwu.values, a.w.values), wmed(b.nwu.values, b.w.values)))
pr = np.array(pr); d = pr[:, 1] - pr[:, 0]; r = stats.wilcoxon(d)
add("T1", "Fig 1d", "infarcted minus saved per-patient median NWU (%), Wilcoxon signed-rank", len(d), float(r.statistic), float(r.pvalue),
    f"median difference {np.median(d):.2f}; infarcted higher in {(d > 0).sum()} of {len(d)}")

# T2: within-patient Q5 - Q1
PW = pd.read_csv(find("fd3_wp_patient.csv")[0]).pivot(index="subject_id", columns="q", values="pct").dropna(); d = (PW[4] - PW[0]).values
r = stats.wilcoxon(d)
add("T2", "Fig 2c", "% infarcted Q5 minus Q1 within patient, Wilcoxon signed-rank vs 0", len(d), float(r.statistic), float(r.pvalue),
    f"median difference {np.median(d):.2f}; >= 1.5 higher {(d >= 1.5).sum()}, <= -1.5 lower {(d <= -1.5).sum()}")

# T3: mRS by thirds of the water-laden share (counts as plotted)
cnt = {"low": [12, 6, 2, 3, 3, 1, 2], "middle": [4, 8, 2, 4, 6, 1, 3], "high": [0, 8, 5, 3, 4, 1, 8]}
grp = [np.repeat(np.arange(7), c) for c in cnt.values()]; r = stats.kruskal(*grp)
add("T3", "Fig 3b", "3-month mRS across thirds of the water-laden share, Kruskal-Wallis", sum(len(g) for g in grp), float(r.statistic), float(r.pvalue),
    "n per third " + "/".join(str(len(g)) for g in grp))

# T4: % infarcted across thirds of water and of time (same definitions as the panel)
P = pd.read_csv(find("fd3_patients.csv")[0]); P["lost_pct"] = 100 * P.lost_frac
P4 = P.dropna(subset=["onset_to_imaging_min", "im2_nwu_pen_med", "lost_pct"]).copy(); P4["h"] = P4.onset_to_imaging_min / 60
for col, nm in [("im2_nwu_pen_med", "median penumbral water"), ("h", "onset-to-CT time")]:
    q = pd.qcut(P4[col], 3, labels=False); r = stats.kruskal(*[P4.lost_pct[q == k].values for k in range(3)])
    add("T4", "Fig 4b", f"% penumbra infarcted across thirds of {nm}, Kruskal-Wallis", len(P4), float(r.statistic), float(r.pvalue),
        "means " + "/".join(f"{P4.lost_pct[q == k].mean():.1f}" for k in range(3)))

pd.DataFrame(rows).to_csv(os.path.join(OUT, "fd5_tests.csv"), index=False)
print("done", flush=True)
