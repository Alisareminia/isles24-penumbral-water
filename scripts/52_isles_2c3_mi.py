"""ISLES'24 TICI 2c vs 3 penumbra lost: multiple imputation of missing covariates (plan: results/isles_2c3_mi_plan.md)."""
import os, numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.imputation.mice import MICEData
from scipy import stats
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(PROJ, "local_only", "isles_v3_dataset.csv"))
d = d[d.tici.astype(str).isin(["2c", "3", "3.0"])].copy(); d["is2c"] = (d.tici == "2c").astype(int)
OUTCOMES = {"l_pen_lost_cov_ml": "penumbra lost", "l_final_cov_ml": "final infarct"}
rows = []
for Y, lab in OUTCOMES.items():
  V = [Y, "is2c", "l_core_ml", "l_hyp_ml", "age", "nihss", "onset_to_recan_min", "mrs90"]
  X = d[V].astype(float).reset_index(drop=True)
  np.random.seed(2026)
  imp = MICEData(X, k_pmm=5)
  imp.update_all(20)
  F = f"{Y} ~ is2c + l_core_ml + l_hyp_ml + age + nihss + onset_to_recan_min"
  est, var = [], []
  for _ in range(50):
      imp.update_all(1)
      m = smf.ols(F, data=imp.data).fit(cov_type="HC1")
      est.append(m.params["is2c"]); var.append(m.bse["is2c"] ** 2)
  est, var = np.array(est), np.array(var); M = len(est)
  qbar, W, B = est.mean(), var.mean(), est.var(ddof=1)
  T = W + (1 + 1 / M) * B
  r = (1 + 1 / M) * B / W
  df = (M - 1) * (1 + 1 / r) ** 2
  se = np.sqrt(T); t = stats.t.ppf(0.975, df)
  p = 2 * stats.t.sf(abs(qbar / se), df)
  res = {"analysis": f"TICI 2c vs 3, {lab}, multiple imputation", "n": len(X), "imputations": M,
         "ratio": np.exp(qbar), "lo": np.exp(qbar - t * se), "hi": np.exp(qbar + t * se), "p": p,
         "frac_missing_info": (r + 2 / (df + 3)) / (r + 1)}
  print(res)
  rows.append(res)
pd.DataFrame(rows).to_csv(os.path.join(PROJ, "results", "isles_2c3_mi.csv"), index=False)
