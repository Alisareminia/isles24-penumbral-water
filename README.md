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

## Table 1. Patient characteristics

ISLES'24 public training set, patients included in the voxel analyses.

| Characteristic | All (n = 143) | Munich (n = 98) | Zurich (n = 45) |
|---|---|---|---|
| Age, years | 76 (62–82) | 78 (64–83) | 68 (61–80) |
| Female sex | 71/142 (50%) | 51/98 (52%) | 20/44 (45%) |
| Hypertension | 83/142 (58%) | 57/97 (59%) | 26/45 (58%) |
| Diabetes | 22/141 (16%) | 14/96 (15%) | 8/45 (18%) |
| Atrial fibrillation | 40/141 (28%) | 28/96 (29%) | 12/45 (27%) |
| Oral anticoagulation | 26/140 (19%) | 22/95 (23%) | 4/45 (9%) |
| Wake-up stroke | 41/141 (29%) | 38/96 (40%) | 3/45 (7%) |
| NIHSS at admission | 10 (6–16) | 11 (6–17) | 10 (5–15) |
| Pre-stroke mRS | 0 (0–2), n = 88 | 0 (0–2), n = 88 | not recorded |
| Onset to CT, min | 116 (76–197), n = 68 | 116 (76–197), n = 68 | not recorded |
| Door to CT, min | 15 (8–24), n = 131 | 10 (5–20), n = 93 | 24 (19–32), n = 38 |
| Core (rCBF < 30%), mL | 2.9 (0.4–9.0) | 2.1 (0.3–5.2) | 4.7 (1.6–11.7) |
| Penumbra, mL | 87 (48–142) | 87 (50–133) | 84 (46–161) |
| Median penumbral NWU, % | 1.8 (−0.3 to 4.5) | 1.9 (−0.1 to 5.4) | 1.4 (−0.3 to 3.6) |
| Median NWU, unaffected tissue, % | −0.2 (−0.8 to 0.5) | −0.2 (−0.8 to 0.5) | −0.2 (−0.8 to 0.5) |
| Water-laden share of penumbra, % | 43 (35–51) | 44 (35–54) | 41 (33–49) |
| Final infarct, mL | 13.5 (4.2–41.5) | 11.4 (3.8–37.1) | 14.5 (5.6–44.2) |
| Penumbra infarcted, % | 5.5 (1.4–15.7) | 5.4 (1.3–16.0) | 5.8 (1.5–13.7) |
| eTICI 3 / 2c / 2a–2b | 73 / 22 / 2 | 73 / 22 / 2 | not recorded |
| Reperfusion grade not recorded | 46 | 1 | 45 |
| 3-month mRS | 1 (0–4), n = 125 | 2 (1–4), n = 88 | 0 (0–1), n = 37 |
| 3-month mRS 0–2 | 81/125 (65%) | 49/88 (56%) | 32/37 (86%) |

Median (interquartile range) or n/N (%). Unaffected tissue: ipsilateral brain with Tmax < 4 s.

## Table 2. Registered analyses and the code that produced each

ID is the analysis label in the plan (`results/paper2_fingerprint_plan.md`, Addenda A–L). FDR q
(Benjamini–Hochberg) is given for analyses that were primary within a registered family; – marks secondary
estimates. Patient factors: age, NIHSS, log hypoperfusion volume and reperfusion category.

| Analysis | n | Estimate (95% CI) | P | FDR q | ID | Code |
|---|---|---|---|---|---|---|
| ***Penumbral infarction, voxel level (OR per 2% NWU)*** | | | | | | |
| Adjusted for Tmax and rCBF bins and patient factors | 140 | 1.08 (1.05–1.12) | <0.001 | <0.001 | I2 | `scripts/84_paper2_imaging_all.py` |
| Within patient (fixed effects) | 143 | 1.06 (1.03–1.09) | <0.001 | – | I2 | `scripts/84_paper2_imaging_all.py` |
| Adjusted for splines of four perfusion maps, depth, distance to core | 143 | 1.022 (1.012–1.033) | <0.001 | 0.010 | K1a | `kaggle_runs/isles_k1an/k1_analysis.py`, `scripts/99_paper2_K1.py` |
| same, within patient | 143 | 1.013 (1.005–1.021) | 0.002 | – | K1a | as above |
| Neighbourhood water (10–20 mm), beyond own water and perfusion | 143 | 1.095 (1.040–1.152) | <0.001 | 0.004 | H3 | `kaggle_runs/isles_hvox/h_voxel.py`, `scripts/101_paper2_H_voxel.py` |
| Grey vs white matter, ratio of ORs | 143 | 1.021 (1.008–1.034) | 0.001 | 0.005 | H4 | as above |
| Focal swelling, per +10 points (with water and perfusion) | 143 | 1.20 (1.10–1.30) | <0.001 | <0.001 | J1 | `kaggle_runs/isles_jan/j_analysis.py`, `scripts/105_paper2_J_kernel.py` |
| cortical penumbra, sulcal effacement only | 143 | 1.14 (0.98–1.33) | 0.10 | – | K3 | `kaggle_runs/isles_ksw/k_analysis.py` |
| CSF defined as < 10 HU / < 20 HU | 143 | 1.35 / 1.06 | <0.001 / 0.095 | – | L | `kaggle_runs/isles_lhu/l_analysis.py` |
| Adjusted for CT-angiographic filling | 136 | 1.025 (1.014–1.036) | <0.001 | – | H2 | `kaggle_runs/isles_hvox/h_voxel.py` |
| water × CT-angiographic filling, ratio of ORs | 136 | 0.9998 (0.9991–1.0005) | 0.54 | 0.54 | H2 | as above |
| Weakest of five NWU definitions | 143 | – | 0.025 | – | R | `scripts/92_paper2_nwu_e4_robust.py` |
| Wake-up strokes only | 40 | 1.09 (1.03–1.16) | 0.004 | – | E3 | `scripts/91_paper2_waterclock_expansion.py` |
| Within the CT-perfusion core (not penumbra) | 110 | 1.01 (0.97–1.05) | 0.61 | – | I4 | `scripts/86_paper2_nwu_ghostcore.py` |
| ***Added predictive value (difference in cross-validated AUC)*** | | | | | | |
| Over Tmax and rCBF | 143 | 0.017 (0.010–0.025) | <0.001 | – | F1 | `scripts/96_paper2_novelty_F.py` |
| Over four perfusion maps and geometry | 143 | 0.009 (0.003–0.015) | 0.002 | – | K1a | `kaggle_runs/isles_k1an/k1_analysis.py` |
| Trained in Munich, tested in Zurich | 45 | 0.013 (0.001–0.026) | 0.026 | 0.052 | F2 | `scripts/96_paper2_novelty_F.py` |
| Trained in Zurich, tested in Munich | 98 | 0.007 (−0.001 to 0.018) | 0.10 | 0.12 | F2 | as above |
| U-Net with raw NCCT vs perfusion only | 143 | 0.030 | 0.036 | 0.063 | H1 | `kaggle_runs/isles_h1/`, `kaggle_runs/isles_final/final_eval.py` |
| ***3-month mRS (common OR)*** | | | | | | |
| Per 2% penumbral NWU, adjusted for core and penumbra | 124 | 1.33 (1.08–1.63) | 0.007 | – | I2-rob | `scripts/86_paper2_nwu_ghostcore.py` |
| Per 2% penumbral NWU, eTICI 2c–3 | 85 | 1.66 (1.30–2.11) | <0.001 | – | I2-rob | as above |
| Per +10% water-laden share, eTICI 2c–3 | 85 | 2.37 (1.56–3.62) | <0.001 | – | N1 | `scripts/88_paper2_n1_n8.py` |
| Per 2% penumbral NWU, reperfusion grade not recorded | 37 | 0.96 (0.59–1.55) | 0.86 | – | I2-rob | `scripts/86_paper2_nwu_ghostcore.py` |
| Per 2% penumbral NWU, + final infarct volume | 124 | 1.26 (1.02–1.55) | 0.029 | – | I2-rob | as above |
| Share of association through penumbral infarction | 124 | 39% (10%–172%) | 0.002 | 0.005 | H5 | `scripts/100_paper2_H_patient.py` |
| Water-laden share added to base model, eTICI 2c–3: ordinal C | 85 | 0.648 to 0.718 | 0.029 | – | N1 | `scripts/88_paper2_n1_n8.py` |
| Futile recanalisation, OR per +10% water-laden share | 85 | 1.70 (1.02–2.83) | 0.040 | – | H6 | `scripts/100_paper2_H_patient.py` |
| added to base model, AUC | 85 | 0.661 to 0.703 | 0.23 | 0.32 | H6 | as above |
| ***Water, time and reperfusion*** | | | | | | |
| Water minus time, difference in standardised log-OR | 67 | 0.96 (0.33–1.66) | 0.008 | 0.032 | F4 | `scripts/96_paper2_novelty_F.py` |
| Water × CT-to-reperfusion time, ratio of ORs | 86 | 0.99 (0.96–1.02) | 0.42 | 0.64 | G1 | `scripts/98_paper2_expansion_G.py` |
| Water × eTICI 2c (vs 3), ratio of ORs | 93 | 1.07 (0.98–1.16) | 0.12 | 0.12 | F3 | `scripts/96_paper2_novelty_F.py` |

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
