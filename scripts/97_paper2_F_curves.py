"""Paper 2 Addendum F, display outputs: ROC curves and per-patient Dice from the F1 cross-validation and the F2 cross-centre
fits. Uses the same data, seed and patient folds as scripts/96_paper2_novelty_F.py (the first draw of the seeded generator),
so the AUCs reproduce F1/F2 exactly. Outputs: results/paper2_F_roc.csv, results/paper2_F_dice.csv, results/paper2_F_centre_roc.csv"""
import os, sys, runpy
import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(PROJ, "scripts", "96_paper2_novelty_F.py")).read()
src = src.split("da, dbr = boot_diff(P, pb, pn)")[0]          # data prep + F1 cross-validated predictions only (no bootstrap)
g = {"__file__": os.path.join(PROJ, "scripts", "96_paper2_novelty_F.py"), "__name__": "f_curves"}
exec(src, g)
P, pb, pn, folds = g["P"], g["pb"], g["pn"], g["folds"]


def roc(p, n, k):
    o = np.argsort(-p); p, n, k = p[o], n[o], k[o]; up, idx = np.unique(-p, return_index=True)
    tp = np.cumsum(k); fp = np.cumsum(n - k); last = np.r_[idx[1:] - 1, len(p) - 1]
    return np.r_[0, fp[last] / fp[-1]], np.r_[0, tp[last] / tp[-1]]


rows = []
for nm, pr in [("CTP", pb), ("CTP + water", pn)]:
    f, t = roc(pr, P.n.values, P.k.values); sel = np.unique(np.linspace(0, len(f) - 1, min(400, len(f))).astype(int))
    rows += [{"model": nm, "fpr": f[i], "tpr": t[i]} for i in sel]
    print(nm, "AUC", round(np.trapz(t, f), 4))
pd.DataFrame(rows).to_csv(os.path.join(PROJ, "results", "paper2_F_roc.csv"), index=False)
db = pd.concat([g["dice_patient"](P[folds == f], pb[folds == f], g["thr_b"][f]) for f in np.unique(folds)])
dn = pd.concat([g["dice_patient"](P[folds == f], pn[folds == f], g["thr_n"][f]) for f in np.unique(folds)])
lost = g["D"].set_index("subject_id").pen_lost_cov_ml
T = pd.DataFrame({"dice_ctp": db, "dice_ctp_water": dn}); T["penumbra_lost_ml"] = T.index.map(lost)
T = T[(T.penumbra_lost_ml >= 1) & T.notna().all(axis=1)]
T.reset_index(drop=True).to_csv(os.path.join(PROJ, "results", "paper2_F_dice.csv"), index=False); print("dice rows", len(T), "median", T.median().round(3).to_dict())
rows = []
for tr_c, te_c in [(1, 2), (2, 1)]:
    tr, te = P[P.Center == tr_c], P[P.Center == te_c]
    for nm, terms in [("CTP", g["BASE"]), ("CTP + water", g["BASE"] + g["NWUc"])]:
        pr = g["pred"](g["fit"](tr, terms), te, terms).values; f, t = roc(pr, te.n.values, te.k.values)
        sel = np.unique(np.linspace(0, len(f) - 1, min(300, len(f))).astype(int))
        rows += [{"direction": f"{tr_c}->{te_c}", "model": nm, "fpr": f[i], "tpr": t[i]} for i in sel]
        print(tr_c, "->", te_c, nm, "AUC", round(g["auc_cells"](pr, te.n.values, te.k.values), 4))
pd.DataFrame(rows).to_csv(os.path.join(PROJ, "results", "paper2_F_centre_roc.csv"), index=False)
