"""Pre-registered expansion E3 (plan: results/expansions_plan.md; run once).
HIR = Tmax>10 s volume / Tmax>6 s volume (ipsilateral, cleaned; v3 masks); higher = poorer collaterals.
Primary: log penumbra lost ~ 2c x HIR(per 0.1) + log core + log hypoperfusion + age + NIHSS + onset-to-recanalisation,
TICI 2c/3, missing covariates by MICE (50 imputations, seed 2026, as script 52).
Secondary: (1) HIR -> log penumbra lost, same adjustment; (2) HIR -> 3-month mRS (ordinal; age + NIHSS)."""
import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.imputation.mice import MICEData
from statsmodels.miscmodels.ordinal_model import OrderedModel

warnings.filterwarnings("ignore")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LO, RES = os.path.join(PROJ, "local_only"), os.path.join(PROJ, "results")
a = pd.read_csv(os.path.join(LO, "isles_v3_dataset.csv"))
a = a[a.hyp_ml > 0].copy()
a["hir10"] = 10 * a.hyp10_ml / a.hyp_ml          # per 0.1 HIR
print("HIR median (IQR):", a.hyp10_ml.div(a.hyp_ml).quantile([.25, .5, .75]).round(2).tolist(), "| n with HIR:", len(a))
out = []


def mi_pool(D, F, term, V, seed=2026, M=50):
    X = D[V].astype(float).reset_index(drop=True)
    np.random.seed(seed); imp = MICEData(X, k_pmm=5); imp.update_all(20)
    est, var = [], []
    for _ in range(M):
        imp.update_all(1)
        m = smf.ols(F, data=imp.data).fit(cov_type="HC1"); est.append(m.params[term]); var.append(m.bse[term] ** 2)
    est, var = np.array(est), np.array(var); q, W, B = est.mean(), var.mean(), est.var(ddof=1)
    T = W + (1 + 1 / M) * B; r = (1 + 1 / M) * B / W; df = (M - 1) * (1 + 1 / r) ** 2; se = np.sqrt(T); t = stats.t.ppf(.975, df)
    return q, q - t * se, q + t * se, 2 * stats.t.sf(abs(q / se), df), len(X)


k = a[a.tici.astype(str).isin(["2c", "3", "3.0"])].copy(); k["is2c"] = (k.tici == "2c").astype(int)
k["int"] = k.is2c * k.hir10
V = ["l_pen_lost_cov_ml", "is2c", "hir10", "int", "l_core_ml", "l_hyp_ml", "age", "nihss", "onset_to_recan_min", "mrs90"]
F = "l_pen_lost_cov_ml ~ is2c + hir10 + int + l_core_ml + l_hyp_ml + age + nihss + onset_to_recan_min"
q, lo, hi, p, n = mi_pool(k, F, "int", V)
out.append({"analysis": "PRIMARY: 2c x HIR (per 0.1) on penumbra lost (ratio of ratios)", "n": n, "estimate": np.exp(q), "lo": np.exp(lo), "hi": np.exp(hi), "p": p})
F2 = "l_pen_lost_cov_ml ~ hir10 + is2c + l_core_ml + l_hyp_ml + age + nihss + onset_to_recan_min"
q, lo, hi, p, n = mi_pool(k, F2, "hir10", [v for v in V if v != "int"])
out.append({"analysis": "S1: HIR (per 0.1) -> penumbra lost, TICI 2c/3 (ratio)", "n": n, "estimate": np.exp(q), "lo": np.exp(lo), "hi": np.exp(hi), "p": p})
M = a.dropna(subset=["mrs90", "age", "nihss", "hir10"])
om = OrderedModel(M.mrs90.astype(int), M[["hir10", "age", "nihss"]].astype(float), distr="logit").fit(method="bfgs", disp=0, maxiter=5000)
b, se = om.params["hir10"], om.bse["hir10"]
out.append({"analysis": "S2: HIR (per 0.1) -> 3-month mRS (common OR, higher = worse)", "n": len(M), "estimate": np.exp(b),
            "lo": np.exp(b - 1.96 * se), "hi": np.exp(b + 1.96 * se), "p": om.pvalues["hir10"]})
res = pd.DataFrame(out); res.to_csv(os.path.join(RES, "isles_hir.csv"), index=False)
pd.set_option("display.width", 200); print(res.round(3).to_string(index=False))
