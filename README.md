# Water on the admission CT marks the part of the CT-perfusion penumbra that infarcts

Analysis code for the voxel-level study of admission non-contrast CT net water uptake (NWU) and the fate of the
CT-perfusion penumbra in the public two-centre ISLES'24 training cohort (149 patients treated by thrombectomy).

All imaging and voxel-level computation ran in private Kaggle kernels. Patient-level statistical models ran
locally on small derived tables. This repository holds code only: no images, voxel data or result tables.

## Layout

| Folder | Contents |
|---|---|
| `kaggle_runs/` | Kernel sources as pushed to Kaggle, by analysis stage (`isles_<stage>/`). `kaggle_api.py` pushes a script as a private kernel, waits for it and downloads its output; it reads the user's token from `~/.kaggle/access_token`. |
| `kaggle_kernels/` | The same kernels as downloaded back from Kaggle, and `_kernels_index.json` (each kernel's inputs and last run). |
| `scripts/` | Local patient-level analyses (ordinal models, mediation, g-computation, cross-validation) on the tables produced by the kernels. |
| `results/` | Analysis plans written before the analyses were run (`paper2_fingerprint_plan.md`, Addenda A–L; `paper2_figure_tests_plan.md`; `isles_2c3_mi_plan.md`). |

## Pipeline

1. **Tissue masks** (`kaggle_runs/isles_tissue`, `isles_v2`, `isles_v3`): core (rCBF < 30%) and penumbra (Tmax > 6 s outside the core) from CT perfusion, final infarct from follow-up DWI, with midline and occlusion-side checks.
2. **Net water uptake** (`isles_nwu2`, `isles_im2`): voxel NWU on the admission NCCT against the mirrored contralateral hemisphere.
3. **Voxel sample** (`isles_k1`, `isles_k3`, `isles_ksw`, `isles_lhu`, `isles_j`, `isles_swell`, `isles_atlas`, `isles_h7`): NWU, all perfusion maps, focal swelling, CTA filling and atlas regions per penumbral voxel.
4. **Analyses**: voxel-level GEE models and within-patient comparisons (`isles_k1an`, `isles_jan`, `isles_ksw/k_analysis.py`, `isles_lhu/l_analysis.py`, `isles_hvox`); deep-learning ablation (`isles_h1`, `isles_final`); patient-level models in `scripts/82`–`107` (each script names the plan addendum it follows).
5. **Figures** (`kaggle_runs/isles_figs`): data kernels `fig_data.py`, `fig_data3.py`, `fig_data4.py`; case slices `fig_case.py`, `fig_cases2.py`, `fig_cases3.py`; pre-specified figure tests `fig_stats.py`; renderer `fig_render18.py` (Figures 1–6). Each `fig_renderN.py` is generated from the previous one by `_buildN.py`.

## Data

ISLES'24 training data: Zenodo (record v7) and the Hugging Face mirror `hugging-science/isles24-stroke`, released
under CC BY-NC-SA 4.0. The kernels fetch the data themselves. A few scripts inline small per-patient tables derived
from the public ISLES'24 clinical variables (for example `kaggle_runs/isles_figs/fig_data4.py` and
`kaggle_runs/isles_final/final_eval.py`). These derived values remain under the ISLES'24 licence.

`scripts/93_paper2_figure_data.py` also reads the public HeadSOAR participant-level dataset (CC0) from a local
download; it is not included here.

## Running

Python 3 with numpy, pandas, scipy, statsmodels, SimpleITK, nibabel and matplotlib (the Kaggle Python image).
To rerun a kernel: `KSRC=<input kernels> python3 kaggle_runs/kaggle_api.py push <script> <slug>`, then
`wait <slug>` and `output <slug> <folder>`. Input kernels for each kernel are listed in
`kaggle_kernels/_kernels_index.json`.
