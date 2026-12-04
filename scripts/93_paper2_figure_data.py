"""Paper 2 (Tier 1) figure-data package for the plotting-only Kaggle notebook.
Collects, from the existing analysis outputs, every number, case and image slice the three main figures draw, into tidy
figure-ready files. No new statistics: estimates are copied from the result tables; tables for display (mRS by tertile,
scatter points, the descriptive fit line) are derived here so the notebook only draws.
Inputs: results/paper2_*.csv, results/isles_2c3_mi.csv, local_only/paper2_imaging_patient.csv, kaggle/isles_im2 cells,
kaggle/isles_render2/out/*.npz. Output: paper2_figure_data/ (uploaded as a private Kaggle dataset)."""
import glob
import json
import os
import shutil
import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PROJ, "results"); OUT = os.path.join(PROJ, "paper2_figure_data"); os.makedirs(OUT, exist_ok=True)
rd = lambda f: pd.read_csv(os.path.join(RES, f))
rows = []


def put(fig, panel, item, r=None, est=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=np.nan, note=""):
    if r is not None:
        est, lo, hi, p, n = r.estimate, r.lo, r.hi, r.p, r.get("n", r.get("n_patients", np.nan))
    rows.append({"figure": fig, "panel": panel, "item": item, "estimate": est, "lo": lo, "hi": hi, "p": p, "n": n, "note": note})


def one(df, start=None, exact=None):
    m = df[df.analysis == exact] if exact else df[df.analysis.str.startswith(start)]
    assert len(m) == 1, (start or exact, len(m))
    return m.iloc[0]


# ---------------- patients, vulnerable share (share of penumbral voxels with NWU >= 4 %)
P = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv")).set_index("subject_id")
NW = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PROJ, "kaggle", "isles_im2", "full", "c*", "im2_nwu_cells.csv")))], ignore_index=True)
pen = NW[(NW.core == 0) & (NW.tmax_bin >= 2)].groupby(["subject_id", "nwu_bin"]).n_vox.sum().unstack(fill_value=0)
P["vulnerable_share"] = pen[[4, 5]].sum(axis=1) / pen.sum(axis=1)

# ---------------- example cases (illustrative)
CASES = {"sub-stroke0078": ("fig1", "High penumbral water uptake"), "sub-stroke0091": ("fig1", "Low penumbral water uptake"),
         "sub-stroke0070": ("fig3", "eTICI 2c"), "sub-stroke0045": ("fig3", "eTICI 3")}
cs = []
for sid, (fig, lab) in CASES.items():
    pp = P.loc[sid]
    cs.append({"subject_id": sid, "figure": fig, "label": lab, "tici": pp.tici, "age": pp.age, "nihss": pp.nihss, "penumbra_ml": pp.pen_cov_ml,
               "core_ml": pp.core_ml, "vulnerable_share": pp.vulnerable_share, "nwu_pen_median": pp.im2_nwu_pen_med,
               "penumbra_lost_ml": pp.pen_lost_cov_ml, "mrs90": pp.mrs90})
    z = np.load(os.path.join(PROJ, "kaggle", "isles_render2", "out", f"{sid}_v3.npz"))
    j = int(np.argmax([(z["pen"][:, :, k] & z["final"][:, :, k]).sum() + 0.25 * z["pen"][:, :, k].sum() for k in range(z["pen"].shape[2])]))
    keys = ["ncct", "tmax", "dwi", "final", "brain", "hyp", "core", "pen", "nwu"]
    np.savez_compressed(os.path.join(OUT, f"slice_{sid}.npz"), **{k: np.rot90(z[k][:, :, j]) for k in keys})
pd.DataFrame(cs).to_csv(os.path.join(OUT, "cases.csv"), index=False)

# ---------------- Figure 1
ng, ia, rb = rd("paper2_nwu_ghostcore.csv"), rd("paper2_imaging_all.csv"), rd("paper2_nwu_e4_robust.csv")
for x, lab in [(-4, "< −2"), (-1, "−2–0"), (1, "0–2 (ref)"), (3, "2–4"), (6, "4–8"), (10, "≥ 8")]:
    pct = one(ia, exact=f"descriptive: penumbral infarct %, NWU bin {x}%").estimate
    if x == 1:
        put("fig1", "B", lab, est=1.0, lo=1.0, hi=1.0, note=f"pct_infarcted={pct}")
    else:
        put("fig1", "B", lab, one(ng, start=f"within-patient dose-response: OR for NWU bin {x}% vs"), note=f"pct_infarcted={pct}")
Q = P[(P.reperf == "2c3") & P.vulnerable_share.notna() & P.mrs90.notna()].copy()
Q["tertile"] = pd.qcut(Q.vulnerable_share, 3, labels=["Low", "Middle", "High"])
tt = []
for t, s in Q.groupby("tertile", observed=True):
    tt.append({"tertile": t, "share_min": s.vulnerable_share.min(), "share_max": s.vulnerable_share.max(), "n": len(s),
               **{f"mrs{m}_pct": 100 * (s.mrs90 == m).mean() for m in range(7)}})
pd.DataFrame(tt).to_csv(os.path.join(OUT, "fig1C_mrs_by_tertile.csv"), index=False)
for k, lab in [("a9", "Primary (9×9, mirrored)"), ("a9_noCSF", "Excluding tissue near CSF"), ("b5", "Smaller window (5×5)"), ("c15", "Larger window (15×15)"), ("d_ref", "No mirroring (depth-matched)")]:
    put("fig1", "D", lab, one(rb, exact=f"3-month mRS OR per 10% vulnerable share, eTICI 2c-3, definition {k}"))

# ---------------- Figure 2
ex = rd("paper2_waterclock_expansion.csv")
for g, w in [("3", "non-committed"), ("3", "committed"), ("2c", "non-committed"), ("2c", "committed")]:
    put("fig2", "A", f"eTICI {g} | {'low water' if w == 'non-committed' else 'vulnerable'}", one(ex, exact=f"descriptive: penumbral infarct %, eTICI {g}, {w}"))
put("fig2", "A", "2c vs 3 OR | low water", one(ex, start="eTICI 2c vs 3 OR for infarction, non-committed"))
put("fig2", "A", "2c vs 3 OR | vulnerable", one(ex, start="eTICI 2c vs 3 OR for infarction, committed"))
for out_, kn, kt in [("Penumbra infarction", "penumbral infarction OR, penumbral NWU", "penumbral infarction OR, onset-to-imaging time"),
                     ("3-month mRS", "3-month mRS common OR, penumbral NWU", "3-month mRS common OR, onset-to-imaging time")]:
    put("fig2", "B", f"{out_} | Tissue water", one(ex, start=kn)); put("fig2", "B", f"{out_} | Time since onset", one(ex, start=kt))
put("fig2", "B", "Wake-up strokes", one(ex, start="wake-up strokes only"))
put("fig2", "C", "Moderate (Tmax 6–10 s)", one(ex, start="OR per 2% NWU, Tmax 6-10"))
put("fig2", "C", "Severe (Tmax ≥ 10 s)", one(ex, start="OR per 2% NWU, Tmax >= 10"))
put("fig2", "C", "Within the same patient", one(ia, start="within-patient"))
put("fig2", "D", "rCBV per SD (adjusted)", one(ex, exact="predictor of median penumbral NWU (%): rcbv_z"))
Pp = P.dropna(subset=["im2_rcbv_pen_med", "im2_nwu_pen_med"])
Pp[["im2_rcbv_pen_med", "im2_nwu_pen_med"]].rename(columns={"im2_rcbv_pen_med": "penumbral_rcbv", "im2_nwu_pen_med": "penumbral_nwu"}).to_csv(
    os.path.join(OUT, "fig2D_scatter.csv"), index=False)
bb = np.polyfit(Pp.im2_rcbv_pen_med, Pp.im2_nwu_pen_med, 1); xx = np.linspace(Pp.im2_rcbv_pen_med.quantile(.02), Pp.im2_rcbv_pen_med.quantile(.98), 50)
pd.DataFrame({"x": xx, "y": np.polyval(bb, xx)}).to_csv(os.path.join(OUT, "fig2D_line.csv"), index=False)

# ---------------- Figure 3
fp, hs, ci_, mi = rd("paper2_fingerprint.csv"), rd("paper2_headsoar_2c3.csv"), rd("paper2_clinical_ideas.csv"), rd("isles_2c3_mi.csv").iloc[0]
for g in ["3", "2c"]:
    for t, lab in zip([7, 9, 12, 17, 24], ["6–8", "8–10", "10–14", "14–20", "≥ 20"]):
        put("fig3", "B", f"eTICI {g} | {lab}", one(fp, exact=f"descriptive: penumbral infarct %, eTICI {g}, Tmax ~{t} s"))
put("fig3", "B", "Penumbra lost 2c vs 3 (MI)", est=mi.ratio, lo=mi.lo, hi=mi.hi, p=mi.p, n=mi.n)
put("fig3", "C", "90-day mRS (common OR)", one(hs, exact="S6a eTICI 2c vs 3, 90-day mRS common OR (adjusted)"))
put("fig3", "C", "7-day NIHSS (ratio)", one(hs, start="S6b eTICI 2c vs 3, 7-day NIHSS"))
put("fig3", "C", "Symptomatic ICH (OR)", one(ci_, exact="sICH OR eTICI 2c vs 3 (adjusted)"))
put("fig3", "C", "Malignant edema (OR)", one(ci_, exact="MLCEREDE OR eTICI 2c vs 3 (adjusted)"))
put("fig3", "D", "Predicted from tissue (ISLES'24; median, IQR)", one(fp, start="S5 implied common OR"))
put("fig3", "D", "Observed in trial (HeadSOAR; 95% CI)", one(hs, exact="S6a eTICI 2c vs 3, 90-day mRS common OR (adjusted)"))

# ---------------- schematic (Figure 1): cohort and voxel counts
put("schem", "A", "ISLES patients", est=len(P))
for lab, sel in [("ISLES eTICI 3", P.tici == "3"), ("ISLES eTICI 2c", P.tici == "2c"), ("ISLES eTICI 2a-2b", P.tici.isin(["2a", "2b"])), ("ISLES eTICI not recorded", ~P.tici.isin(["2a", "2b", "2c", "3"]))]:
    put("schem", "A", lab, est=int(sel.sum()))
put("schem", "A", "ISLES patients with penumbral NWU", est=int(P.im2_nwu_pen_med.notna().sum()))
hsd = pd.read_excel(os.path.expanduser("~/Downloads/HeadSOAR/HeadSOAR_deidentified_participant_level_dataset.xlsx"))
put("schem", "A", "HeadSOAR randomised", est=len(hsd))
for lab, code_ in [("HeadSOAR eTICI 3", 3), ("HeadSOAR eTICI 2c", 2), ("HeadSOAR eTICI 2b", 1)]:
    put("schem", "A", lab, est=int((hsd.ETICI == code_).sum()))
put("schem", "A", "HeadSOAR analysed 2c vs 3", est=int(one(hs, exact="S6a eTICI 2c vs 3, 90-day mRS common OR (adjusted)").n))
hsm = hsd[hsd.ETICI.isin([2, 3])].dropna(subset=["MRS3M"])
pd.DataFrame([{"grade": "2c" if g_ == 2 else "3", "n": len(x_), **{f"mrs{m}_pct": 100 * (x_.MRS3M == m).mean() for m in range(7)}} for g_, x_ in hsm.groupby("ETICI")]).to_csv(
    os.path.join(OUT, "fig1_headsoar_mrs.csv"), index=False)
put("schem", "B", "penumbral voxels with NWU", est=int(NW[(NW.core == 0) & (NW.tmax_bin >= 2)].n_vox.sum()))
put("schem", "D", "within-patient OR per 2% NWU", one(ia, start="within-patient"))
put("schem", "D", "mRS OR per 10% vulnerable share, eTICI 2c-3", one(rb, exact="3-month mRS OR per 10% vulnerable share, eTICI 2c-3, definition a9"))
# ---------------- novelty analyses (Addendum F): beyond CT perfusion, across centres, water x reperfusion, water vs time
nf = rd("paper2_novelty_F.csv")
put("figF", "A", "AUC difference (CV)", one(nf, start="PRIMARY F1"))
put("figF", "A", "Brier difference", one(nf, start="Brier score difference"))
import re as _re
for k_, st_ in [("F1", "PRIMARY F1"), ("C12", "cross-centre: train centre 1"), ("C21", "cross-centre: train centre 2")]:
    nums = [float(v) for v in _re.findall(r"[0-9]\.[0-9]+", one(nf, start=st_).note)[:2]]
    put("figF", "AUC", f"{k_} | CTP", est=nums[0]); put("figF", "AUC", f"{k_} | CTP + water", est=nums[1])
put("figF", "B", "Dice difference", one(nf, start="per-patient Dice"))
put("figF", "C", "centre 1 -> 2", one(nf, start="cross-centre: train centre 1"))
put("figF", "C", "centre 2 -> 1", one(nf, start="cross-centre: train centre 2"))
for out_ in ["penumbral infarction", "3-month mRS"]:
    for x_ in ["tissue water", "onset-to-imaging time"]:
        k_ = f"penumbral infarction: scaled deviance drop (LR chi2, 1 df) from adding {x_}" if out_ == "penumbral infarction" else f"3-month mRS: LR chi2 (1 df) from adding {x_}"
        put("figF", "D", f"{out_} | {x_}", one(nf, exact=k_))
put("figF", "D", "standardised difference water minus time", one(nf, start="difference in standardised log-OR"))
put("fig4", "A", "water x 2c interaction", one(nf, start="water (per 2%) x eTICI 2c"))
put("fig4", "A", "water OR eTICI 3", one(nf, exact="OR per 2% NWU for penumbral infarction, eTICI 3"))
put("fig4", "A", "water OR eTICI 2c", one(nf, exact="OR per 2% NWU for penumbral infarction, eTICI 2c"))
for f_ in ["paper2_F_roc.csv", "paper2_F_dice.csv", "paper2_F_centre_roc.csv"]:
    shutil.copy(os.path.join(RES, f_), os.path.join(OUT, f_.replace("paper2_", "")))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "figure_numbers.csv"), index=False)
shutil.copy(os.path.join(PROJ, "scripts", "figv7.py"), os.path.join(OUT, "figv7.py"))
json.dump({"title": "Paper 2 (Tier 1) figure data", "id": "alisaremi/paper2-tier1-figure-data", "licenses": [{"name": "CC-BY-NC-SA-4.0"}]},
          open(os.path.join(OUT, "dataset-metadata.json"), "w"), indent=1)
print(len(rows), "numbers;", sorted(os.listdir(OUT)))
