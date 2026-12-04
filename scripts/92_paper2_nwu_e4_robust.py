"""Paper 2 water-clock expansion, part 2 (plan: Addendum E, 2026-12-02): E4 (vulnerable penumbra and distance from core) and
R (robustness of the NWU measurement). E4 restricted to patients with CTP core > 0.3 mL (distance undefined otherwise; fixed
before the data were seen). Input: kaggle/isles_nwu2/full/c*/e_cells_main.csv, e_cells_alt.csv.
Output: results/paper2_nwu_e4_robust.csv"""
import glob
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = os.path.join(PROJ, "kaggle", "isles_nwu2", "full")
CM = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(F, "c*", "e_cells_main.csv")))], ignore_index=True)
CA = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(F, "c*", "e_cells_alt.csv")))], ignore_index=True)
D = pd.read_csv(os.path.join(PROJ, "local_only", "paper2_imaging_patient.csv"))
Z = lambda s: (s - s.mean()) / s.std()
for c in ["age", "nihss", "l_hyp"]:
    D[c + "_z"] = Z(D[c])
D["l_core"] = np.log1p(D.core_ml); D["l_pen"] = np.log1p(D.pen_ml)
NMID = {0: -4, 1: -1, 2: 1, 3: 3, 4: 6, 5: 10}; DMID = {1: 2.5, 2: 7.5, 3: 15, 4: 30}
rows = []


def add(idea, analysis, n, est, lo, hi, p, note=""):
    rows.append({"idea": idea, "analysis": analysis, "n": n, "estimate": est, "lo": lo, "hi": hi, "p": p, "note": note})


def vglm(df, terms):
    df = df.dropna(subset=terms); X = sm.add_constant(df[terms].astype(float)); y = np.column_stack([df.k.values, (df.n - df.k).values])
    return sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df.subject_id)[0]}), df.subject_id.nunique()


ADJ = ["age_z", "nihss_z", "l_hyp_z", "rp_other", "rp_unk"]

# ---------------- E4
pen = CM[(CM.core == 0) & (CM.tmax_bin >= 2) & (CM.dcore_bin >= 1)]
withcore = D[D.core_ml > 0.3].subject_id
a = pen[pen.subject_id.isin(withcore)].groupby(["subject_id", "nwu_bin", "tmax_bin", "rcbf_bin", "dcore_bin"], as_index=False).agg(n=("n_vox", "sum"), k=("n_inf", "sum"))
a = a.merge(D[["subject_id"] + ADJ], on="subject_id")
a["nwu2"] = a.nwu_bin.map(NMID) / 2; a["l2d"] = np.log2(a.dcore_bin.map(DMID)) - np.log2(10); a["ix"] = a.nwu2 * a.l2d
dm = pd.get_dummies(a[["tmax_bin", "rcbf_bin"]].astype(str), drop_first=True).astype(float); a = pd.concat([a, dm], axis=1)
m, n = vglm(a, ["nwu2", "l2d", "ix"] + list(dm.columns) + ADJ)
add("E4", "PRIMARY E4: NWU (per 2%) x distance from core (per doubling), ratio of ORs", n, np.exp(m.params["ix"]), *np.exp(m.conf_int().loc["ix"]).values, m.pvalues["ix"],
    f"OR per 2% NWU at 10 mm {np.exp(m.params['nwu2']):.3f}; distance OR per doubling at NWU 0 {np.exp(m.params['l2d']):.3f}")
for cb, lab in DMID.items():
    s = a[a.dcore_bin == cb]; vul = s[s.nwu_bin >= 4]
    add("E4", f"descriptive: distance {lab} mm band: share vulnerable (NWU >= 4%) / infarct % vulnerable / infarct % not",
        s.subject_id.nunique(), 100 * vul.n.sum() / s.n.sum(), 100 * vul.k.sum() / max(vul.n.sum(), 1), 100 * s[s.nwu_bin < 4].k.sum() / max(s[s.nwu_bin < 4].n.sum(), 1), np.nan)
tot = pen[pen.subject_id.isin(withcore) & (pen.nwu_bin >= 4)]
add("E4", "share of vulnerable penumbra lying within 10 mm of core", tot.subject_id.nunique(), 100 * tot[tot.dcore_bin <= 2].n_vox.sum() / tot.n_vox.sum(), np.nan, np.nan, np.nan)

# ---------------- R robustness across NWU definitions
for var in ["a9", "a9_noCSF", "b5", "c15", "d_ref"]:
    s = CA[(CA.variant == var) & (CA.core == 0) & (CA.tmax_bin >= 2)]
    b = s.groupby(["subject_id", "nwu_bin", "tmax_bin", "rcbf_bin"], as_index=False).agg(n=("n_vox", "sum"), k=("n_inf", "sum")).merge(D[["subject_id"] + ADJ], on="subject_id")
    b["nwu2"] = b.nwu_bin.map(NMID) / 2
    dm = pd.get_dummies(b[["tmax_bin", "rcbf_bin"]].astype(str), drop_first=True).astype(float); b = pd.concat([b, dm], axis=1)
    m, n = vglm(b, ["nwu2"] + list(dm.columns) + ADJ)
    add("R", f"voxel OR per 2% NWU (I2 model), definition {var}", n, np.exp(m.params["nwu2"]), *np.exp(m.conf_int().loc["nwu2"]).values, m.pvalues["nwu2"])
    sh = s.groupby(["subject_id", "nwu_bin"]).n_vox.sum().unstack(fill_value=0)
    vs = (sh[[c for c in [4, 5] if c in sh.columns]].sum(axis=1) / sh.sum(axis=1)).rename("vs").reset_index()
    q = D.merge(vs, on="subject_id"); q = q[q.reperf == "2c3"].dropna(subset=["vs", "mrs90", "age", "nihss", "l_core", "l_pen"]); q["vs10"] = q.vs * 10
    mo = OrderedModel(q.mrs90.astype(int).values, q[["vs10", "age", "nihss", "l_core", "l_pen"]].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=5000)
    add("R", f"3-month mRS OR per 10% vulnerable share, eTICI 2c-3, definition {var}", len(q), np.exp(mo.params["vs10"]),
        np.exp(mo.params["vs10"] - 1.96 * mo.bse["vs10"]), np.exp(mo.params["vs10"] + 1.96 * mo.bse["vs10"]), mo.pvalues["vs10"], f"median vulnerable share {100 * q.vs.median():.0f}%")
res = pd.DataFrame(rows)
res.to_csv(os.path.join(PROJ, "results", "paper2_nwu_e4_robust.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print(res.round(4).to_string(index=False))
