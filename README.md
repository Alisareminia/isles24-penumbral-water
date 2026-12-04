# Water on the admission CT marks the part of the CT-perfusion penumbra that infarcts

Analysis code for:

> Saremi A. *Water on the Admission CT Marks the Part of the CT-Perfusion Penumbra That Infarcts: A Voxel-Level
> Study of the Two-Centre ISLES'24 Cohort.* Manuscript in preparation.

CT perfusion defines the penumbra by blood flow, but it does not show which parts of it will infarct. This study
measured net water uptake (NWU) on the admission non-contrast CT (NCCT) for every penumbral voxel. It asked whether
NWU predicts which penumbra infarcts, beyond perfusion, and whether penumbral water is associated with 3-month
disability. Every analysis was written into a plan before it was run (`results/`), and every registered analysis
is reported in Table 2.

## Main findings

- **Water marks the penumbra that infarcts.** In 143 patients, each 2% of voxel NWU raised the odds of penumbral
  infarction at fixed Tmax and rCBF (OR 1.08, 95% CI 1.05–1.12). The effect held within patients (1.06, 1.03–1.09)
  and after natural splines of all four perfusion maps, depth and distance to the core (1.022, 1.012–1.033).
- **It adds to CT perfusion.** Adding NWU to Tmax and rCBF raised the cross-validated voxel AUC from 0.645 to 0.662.
  It improved Munich-to-Zurich prediction (P = 0.026) but not Zurich-to-Munich (P = 0.10).
- **It is associated with disability.** Penumbral NWU was associated with worse 3-month mRS after adjustment for
  core and penumbra volume (common OR 1.33 per 2%, 1.08–1.63; n = 124). After eTICI 2c–3 reperfusion, the adjusted
  probability of mRS 0–2 fell from 89% at a water-laden share of 20% to 18% at 70% (n = 85).
- **Water-laden penumbra can still be saved.** After complete reperfusion (eTICI 3) within 2 h of CT, penumbra with
  NWU ≥ 8% infarcted in about 10% (n = 39).
- **Where it does not apply.** NWU was not associated with infarction inside the CT-perfusion core
  (OR 1.01, 0.97–1.05).

## Definitions

| Term | Definition |
|---|---|
| Hypoperfused tissue | Ipsilateral Tmax > 6 s |
| Core | Hypoperfused tissue with relative CBF < 30% (CBF divided by the median contralateral non-CSF CBF) |
| Penumbra | Hypoperfused tissue outside the core |
| Penumbral fate | Infarcted if inside the follow-up DWI infarct, otherwise saved |
| NWU | Mean NCCT density in a 9 × 9 window compared with the mirrored window across the fitted midline; CSF excluded |
| Water-laden | Voxel NWU ≥ 4%. *Water-laden share*: the water-laden fraction of a patient's penumbra |
| CT-to-reperfusion delay | Door-to-recanalisation minus door-to-imaging time |

## Table 1. Patient characteristics by thirds of the water-laden share

143 patients in the voxel analyses (`scripts/108_paper2_table1_by_water.py`). Baseline characteristics are similar across thirds, while penumbral infarction, final infarct volume and 3-month death rise with the water-laden share.

| Characteristic | All (n = 143) | Low third, 18–38% (n = 48) | Middle third, 38–48% (n = 47) | High third, 48–72% (n = 48) | P |
|---|---|---|---|---|---|
| ***Clinical*** | | | | | |
| Age, years | 76 (62–82) | 70 (62–79) | 79 (65–84) | 77 (60–83) | 0.16 |
| Female sex | 71/142 (50%) | 20/47 (43%) | 23/47 (49%) | 28/48 (58%) | 0.30 |
| NIHSS at admission | 10 (6–16) | 11 (6–16) | 10 (6–16) | 10 (6–16) | 0.97 |
| Atrial fibrillation | 40/141 (28%) | 12/48 (25%) | 14/46 (30%) | 14/47 (30%) | 0.81 |
| Diabetes | 22/141 (16%) | 11/47 (23%) | 7/47 (15%) | 4/47 (9%) | 0.14 |
| Admission glucose, mg/dL | 108 (90–126) | 108 (90–117) | 110 (90–131) | 108 (90–126) | 0.80 |
| Wake-up stroke | 41/141 (29%) | 13/47 (28%) | 15/47 (32%) | 13/47 (28%) | 0.87 |
| Onset to CT, min | 116 (76–197) | 84 (65–156) | 133 (79–198) | 118 (68–256) | 0.22 |
| Door to CT, min | 15 (8–24) | 15 (7–26) | 18 (10–27) | 15 (9–22) | 0.87 |
| Munich centre | 98/143 (69%) | 31/48 (65%) | 31/47 (66%) | 36/48 (75%) | 0.49 |
| ***Admission imaging*** | | | | | |
| Hypoperfused volume (Tmax > 6 s), mL | 92 (53–163) | 96 (48–154) | 108 (61–168) | 86 (37–163) | 0.61 |
| Core (rCBF < 30%), mL | 2.9 (0.4–9.0) | 2.7 (0.5–5.2) | 2.5 (0.0–8.3) | 4.2 (0.6–12.5) | 0.38 |
| Penumbra, mL | 87 (48–142) | 95 (45–148) | 103 (59–150) | 81 (37–129) | 0.29 |
| Median penumbral NWU, % | 1.8 (−0.3 to 4.5) | −1.1 (−2.2 to −0.3) | 1.8 (1.2–2.7) | 5.8 (4.5–7.4) | <0.001 |
| Median NWU, unaffected tissue, % | −0.2 (−0.8 to 0.5) | −0.4 (−1.0 to 0.4) | −0.3 (−0.9 to 0.0) | 0.5 (−0.2 to 1.0) | <0.001 |
| Water-laden share of penumbra, % | 43 (35–51) | 31 (29–34) | 43 (41–45) | 56 (51–60) | <0.001 |
| ***Reperfusion*** | | | | | |
| eTICI 3 / 2c / 2a–2b / not recorded | 73 / 22 / 2 / 46 | 24 / 7 / 0 / 17 | 26 / 5 / 0 / 16 | 23 / 10 / 2 / 13 | 0.60 |
| CT to reperfusion (eTICI 2c–3), h | 1.9 (1.4–2.4) | 1.8 (1.3–2.3) | 1.8 (1.4–2.4) | 2.0 (1.6–2.7) | 0.29 |
| ***Outcome*** | | | | | |
| Final infarct, mL | 13.5 (4.2–41.5) | 8.5 (3.6–38.8) | 11.0 (4.1–23.0) | 20.9 (8.7–56.5) | 0.04 |
| Penumbra infarcted, % | 5.5 (1.4–15.7) | 2.9 (1.1–7.0) | 5.6 (1.2–18.0) | 11.1 (4.5–29.7) | <0.001 |
| 3-month mRS | 1 (0–4) | 1 (0–2) | 1 (0–3) | 2 (1–4) | 0.009 |
| 3-month mRS 0–2 | 81/125 (65%) | 32/43 (74%) | 25/38 (66%) | 24/44 (55%) | 0.15 |
| Death at 3 months | 14/125 (11%) | 2/43 (5%) | 2/38 (5%) | 10/44 (23%) | 0.01 |

Median (interquartile range) or n/N (%). P values from Kruskal–Wallis (continuous) and χ² (categorical) tests across thirds, descriptive. Recorded in 124 (glucose), 68 (onset, Munich only), 131 (door to CT) and 125 (3-month mRS) patients; CT to reperfusion in 87 patients with eTICI 2c–3. Unaffected tissue: ipsilateral brain with Tmax < 4 s.

## Table 2. Main results, with the code that produced each

ID is the analysis label in the plan (`results/paper2_fingerprint_plan.md`, Addenda A–L). FDR q (Benjamini–Hochberg) is
shown for the primary analysis of each registered family. Patient factors: age, NIHSS, log hypoperfusion volume and
reperfusion category.

| Model | n | Estimate (95% CI) | P | FDR q | ID | Code |
|---|---|---|---|---|---|---|
| ***Penumbral infarction, voxel level: OR per 2% NWU*** | | | | | | |
| Adjusted for Tmax and rCBF bins and patient factors (primary) | 140 | 1.08 (1.05–1.12) | <0.001 | <0.001 | I2 | `scripts/84_paper2_imaging_all.py` |
| Within patient (patient fixed effects) | 143 | 1.06 (1.03–1.09) | <0.001 | | I2 | `scripts/84_paper2_imaging_all.py` |
| Adjusted for splines of all four perfusion maps, depth and distance to core | 143 | 1.022 (1.012–1.033) | <0.001 | 0.010 | K1a | `kaggle_runs/isles_k1an/k1_analysis.py`, `scripts/99_paper2_K1.py` |
| same, within patient | 143 | 1.013 (1.005–1.021) | 0.002 | | K1a | as above |
| Tmax 6–10 s | 140 | 1.08 (1.04–1.12) | <0.001 | | E2 | `scripts/91_paper2_waterclock_expansion.py` |
| Tmax ≥ 10 s (interaction P = 0.31) | 140 | 1.09 (1.07–1.12) | <0.001 | | E2 | as above |
| Penumbra with rCBF ≥ 50% only | 140 | 1.09 (1.06–1.13) | <0.001 | | I2-rob | `scripts/86_paper2_nwu_ghostcore.py` |
| eTICI 2c–3 reperfusion | 93 | 1.08 (1.05–1.12) | <0.001 | | I2 | `scripts/84_paper2_imaging_all.py` |
| Reperfusion grade not recorded | 45 | 1.11 (1.07–1.15) | <0.001 | | I2 | as above |
| Negative control: within the CT-perfusion core | 110 | 1.01 (0.97–1.05) | 0.61 | | I4 | `scripts/86_paper2_nwu_ghostcore.py` |
| ***Prediction of penumbral fate: cross-validated, without → with NWU*** | | | | | | |
| AUC over Tmax and rCBF: 0.645 → 0.662 | 143 | +0.017 (0.010–0.025) | <0.001 | | F1 | `scripts/96_paper2_novelty_F.py` |
| Brier score: 0.0984 → 0.0977 | 143 | −0.0007 (−0.0013 to −0.0001) | 0.01 | | F1 | as above |
| Per-patient Dice: 0.21 → 0.24, better in 71 of 112 | 112 | | 0.001 | | F1 | as above |
| AUC over four perfusion maps and geometry: 0.694 → 0.703 | 143 | +0.009 (0.003–0.015) | 0.002 | | K1a | `kaggle_runs/isles_k1an/k1_analysis.py` |
| AUC, trained in Munich, tested in Zurich: 0.714 → 0.727 | 45 | +0.013 (0.001–0.026) | 0.026 | 0.052 | F2 | `scripts/96_paper2_novelty_F.py` |
| AUC, trained in Zurich, tested in Munich: 0.660 → 0.667 | 98 | +0.007 (−0.001 to 0.018) | 0.10 | 0.12 | F2 | as above |
| U-Net, NCCT image added to perfusion: 0.739 → 0.769 | 143 | +0.030 (0.002–0.059) | 0.036 | 0.063 | H1 | `kaggle_runs/isles_h1/`, `kaggle_runs/isles_final/final_eval.py` |
| ***3-month mRS: common OR for a worse score*** | | | | | | |
| Per 2% penumbral NWU, adjusted for patient factors | 124 | 1.39 (1.14–1.69) | 0.001 | | I2 | `scripts/84_paper2_imaging_all.py` |
| + core and penumbra volume | 124 | 1.33 (1.08–1.63) | 0.007 | | I2-rob | `scripts/86_paper2_nwu_ghostcore.py` |
| + final infarct volume | 124 | 1.26 (1.02–1.55) | 0.029 | | I2-rob | as above |
| share of the association through penumbral infarction | 124 | 39% (10%–172%) | 0.002 | 0.005 | H5 | `scripts/100_paper2_H_patient.py` |
| Per 2% penumbral NWU, eTICI 2c–3 | 85 | 1.66 (1.30–2.11) | <0.001 | | I2-rob | `scripts/86_paper2_nwu_ghostcore.py` |
| Per 10% water-laden share, eTICI 2c–3 | 85 | 2.37 (1.56–3.62) | <0.001 | | N1 | `scripts/88_paper2_n1_n8.py` |
| adjusted probability of mRS 0–2 at a share of 20% vs 70% | 85 | 89% (69–97) vs 18% (7–34) | | | g-comp | `kaggle_runs/isles_figs/fig_render18.py` |
| ordinal C statistic, base model → + share: 0.648 → 0.718 | 85 | +0.070 (0.007–0.135) | 0.029 | | N1 | `scripts/88_paper2_n1_n8.py` |
| Per 2% penumbral NWU, reperfusion grade not recorded | 37 | 0.96 (0.59–1.55) | 0.86 | | I2-rob | `scripts/86_paper2_nwu_ghostcore.py` |
| ***Water, time and reperfusion*** | | | | | | |
| Water vs time from onset, difference in standardised log-OR (OR per SD 3.38 vs 1.30) | 67 | 0.96 (0.33–1.66) | 0.008 | 0.032 | F4 | `scripts/96_paper2_novelty_F.py` |
| Water × CT-to-reperfusion time, ratio of ORs | 86 | 0.99 (0.96–1.02) | 0.42 | 0.64 | G1 | `scripts/98_paper2_expansion_G.py` |
| Penumbra infarcted after eTICI 3 within 2 h of CT, voxel NWU ≥ 8% | 39 | 10.4% (5.4%–16.0%) | | | fig | `kaggle_runs/isles_figs/fig_data3.py` |

## Supplementary Table S1. Other registered analyses

| Analysis | n | Estimate (95% CI) | P | FDR q | ID | Code |
|---|---|---|---|---|---|---|
| ***Penumbral infarction, voxel level*** | | | | | | |
| Neighbourhood water (10–20 mm) beyond own water and perfusion, OR per 2% | 143 | 1.095 (1.040–1.152) | <0.001 | 0.004 | H3 | `kaggle_runs/isles_hvox/h_voxel.py`, `scripts/101_paper2_H_voxel.py` |
| Grey vs white matter, ratio of ORs per 2% | 143 | 1.021 (1.008–1.034) | 0.001 | 0.005 | H4 | as above |
| Adjusted for CT-angiographic filling, OR per 2% | 136 | 1.025 (1.014–1.036) | <0.001 | | H2 | `kaggle_runs/isles_hvox/h_voxel.py` |
| water × CT-angiographic filling, ratio of ORs | 136 | 0.9998 (0.9991–1.0005) | 0.54 | 0.54 | H2 | as above |
| Weakest of five NWU definitions | 143 | | 0.025 | | R | `scripts/92_paper2_nwu_e4_robust.py` |
| Wake-up strokes only, OR per 2% | 40 | 1.09 (1.03–1.16) | 0.004 | | E3 | `scripts/91_paper2_waterclock_expansion.py` |
| Munich / Zurich, OR per 2% | 98 / 45 | 1.08 / 1.11 | | | F2 | `scripts/96_paper2_novelty_F.py` |
| Water × eTICI 2c (vs 3), ratio of ORs | 93 | 1.07 (0.98–1.16) | 0.12 | 0.12 | F3 | as above |
| ***Focal swelling (CSF effacement), OR per +10 points, with water and perfusion*** | | | | | | |
| All penumbra | 143 | 1.20 (1.10–1.30) | <0.001 | <0.001 | J1 | `kaggle_runs/isles_jan/j_analysis.py`, `scripts/105_paper2_J_kernel.py` |
| Cortical penumbra, sulcal effacement only | 143 | 1.14 (0.98–1.33) | 0.10 | | K3 | `kaggle_runs/isles_ksw/k_analysis.py` |
| CSF defined as < 10 HU / < 20 HU | 143 | 1.35 / 1.06 | <0.001 / 0.095 | | L | `kaggle_runs/isles_lhu/l_analysis.py` |
| Swelling and grey–white loss added to perfusion and water, AUC 0.714 → 0.719 | 143 | +0.005 (0.001–0.009) | 0.006 | 0.024 | J5 | `kaggle_runs/isles_jan/j_analysis.py` |
| ***3-month outcome*** | | | | | | |
| Penumbral NWU ≥ 4% vs < 4%, common OR (+ core and penumbra) | 124 | 2.25 (1.04–4.86) | 0.040 | | I2-rob | `scripts/86_paper2_nwu_ghostcore.py` |
| Futile recanalisation (mRS 4–6 despite eTICI 2c–3), OR per 10% share | 85 | 1.70 (1.02–2.83) | 0.040 | | H6 | `scripts/100_paper2_H_patient.py` |
| added to base model, AUC 0.661 → 0.703 | 85 | | 0.23 | 0.32 | H6 | as above |

## Figures and the code behind them

All six figures are drawn by `kaggle_runs/isles_figs/fig_render18.py`. The renderer plots only; the numbers it shows
come from the kernels below (all in `kaggle_runs/isles_figs/`). Image slices of example patients come from
`fig_case.py`, `fig_cases2.py` and `fig_cases3.py`, which pick cases by fixed rules written in the code. Figure tests
T1–T4 were pre-specified in `results/paper2_figure_tests_plan.md` and run by `fig_stats.py`.

| Figure | Content | Data |
|---|---|---|
| 1 | Imaging pipeline, NWU in saved vs infarcted penumbra, study flow | `fig_data3.py` (NWU by fate), `fig_stats.py` (T1) |
| 2 | Water marks the penumbra that infarcts: infarction by NWU and Tmax, within-patient fifths of NWU | `fig_data3.py`, `fig_data.py`, `fig_stats.py` (T2) |
| 3 | Penumbral water and 3-month disability: mRS by thirds of water-laden share, adjusted outcome curves, ORs | `fig_data3.py` (patient table), `fig_stats.py` (T3); g-computation curves computed in `fig_render18.py` |
| 4 | Water and time from onset | `fig_data3.py` (patient table) |
| 5 | Water-laden penumbra can still be saved: infarction by NWU after fast eTICI 3, infarction by CT-to-reperfusion delay | `fig_data3.py`, `fig_data4.py` (door-clock delay, n = 86) |
| 6 | Focal swelling within the penumbra | `fig_data.py` (swelling curves) |

## Repository layout

| Folder | Contents |
|---|---|
| `kaggle_runs/` | Kernel sources as pushed to Kaggle, by stage (`isles_<stage>/`), and `kaggle_api.py`, the push/wait/download helper. The helper reads a token from `~/.kaggle/access_token`; no credential is stored here. |
| `kaggle_kernels/` | The same kernels as downloaded back from Kaggle, and `_kernels_index.json` (inputs and last run of each kernel). |
| `scripts/` | Patient-level and summary analyses run locally on the small tables the kernels produce. Each script names the plan addendum it follows. |
| `results/` | Analysis plans written before the analyses were run: `paper2_fingerprint_plan.md` (Addenda A–L), `paper2_figure_tests_plan.md`, `isles_2c3_mi_plan.md`. |

## Pipeline

1. **Tissue masks** (`isles_tissue`, `isles_v2`, `isles_v3`): core and penumbra from CT perfusion and the final
   infarct from follow-up DWI, with a robust midline and an occlusion-side cross-check.
2. **Water** (`isles_nwu2`, `isles_im2`): voxel NWU on the admission NCCT, plus circle of Willis, CTA collateral
   index and clot measures.
3. **Voxel samples** (`isles_k1`, `isles_k3`, `isles_j`, `isles_ksw`, `isles_lhu`, `isles_swell`, `isles_atlas`,
   `isles_h7`): NWU, the four perfusion maps, depth, distance to core, CTA filling, focal swelling and atlas region
   for each penumbral voxel.
4. **Voxel models**: patient-clustered (GEE) and fixed-effects logistic regression, patient-grouped
   cross-validation and cross-centre validation (`isles_k1an`, `isles_hvox`, `isles_jan`, `isles_ksw`, `isles_lhu`;
   `scripts/84`, `86`, `96`, `99`, `101`). Deep-learning ablation (U-Net, NCCT plus perfusion vs perfusion only) in
   `isles_h1` and `isles_final`.
5. **Patient models**: proportional-odds models for 3-month mRS, mediation, g-computation and leave-one-patient-out
   C statistics (`scripts/86`, `88`, `98`, `100`, `106`).
6. **Figures** (`isles_figs`): data kernels, case kernels, pre-specified tests and the renderer. Each
   `fig_renderN.py` is generated from the previous one by `_buildN.py`, so every visual change is recorded.

## Reproducing

The kernels ran on Kaggle's Python image (numpy, pandas, scipy, statsmodels, scikit-learn, SimpleITK, nibabel,
matplotlib; PyTorch for the U-Net). Each kernel downloads the ISLES'24 data itself.

```bash
KSRC=<comma-separated input kernels> python3 kaggle_runs/kaggle_api.py push <script.py> <kernel-slug>
python3 kaggle_runs/kaggle_api.py wait <kernel-slug>
python3 kaggle_runs/kaggle_api.py output <kernel-slug> <output-folder>
```

The inputs of every kernel are listed in `kaggle_kernels/_kernels_index.json`.

## Data

The ISLES'24 training data (Zenodo record v7; Hugging Face mirror `hugging-science/isles24-stroke`) are released
under CC BY-NC-SA 4.0. Some scripts embed small per-patient tables derived from the public ISLES'24 clinical
variables (for example `kaggle_runs/isles_figs/fig_data4.py` and `kaggle_runs/isles_final/final_eval.py`); these
derived values remain under the ISLES'24 licence. `scripts/93_paper2_figure_data.py` also reads the public HeadSOAR
participant-level dataset (CC0) from a local download, which is not included.

## Licence

Code: MIT (see `LICENSE`). Per-patient values derived from ISLES'24 and embedded in the scripts: CC BY-NC-SA 4.0.
