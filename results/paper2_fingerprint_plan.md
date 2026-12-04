# Paper 2: tissue fingerprint of near-complete (eTICI 2c) vs complete (eTICI 3) reperfusion: analysis plan

Written 2026-12-02, before any of the analyses below was run. Every result is reported whatever it shows.

## What is already known (and therefore not the claim)
- Final infarcts are larger after eTICI 2c than after 3 (J Stroke 2024, n = 94), and infarcts keep growing after near-complete
  reperfusion. Our own patient-level result (penumbra lost ×2.1, P = 0.005, MI, n = 97) agrees.
- Not found in the literature: which baseline tissue is lost after 2c vs 3 at the voxel level (by severity of ischemia, depth,
  distance from core, time), and a patient-level estimate of the tissue and disability that achieving eTICI 3 instead of 2c
  is worth. This matters because adjunct intra-arterial thrombolysis trials after thrombectomy disagree (CHOICE-2, ANGEL-TNK
  positive; POST-TNK, POST-UK neutral) and there is no tissue-based way to select patients.

## Data
ISLES'24 public training set (149 patients; CT perfusion Tmax/CBF, NCCT, follow-up DWI infarct mask 2-9 days, all co-registered
by the dataset) with per-patient clinical files (mTICI, times, NIHSS, mRS). Analysis set: eTICI 2c or 3 (n = 97), pipeline v3
masks (hypoperfusion Tmax > 6 s ipsilateral non-CSF; core = rCBF < 0.30 inside it; penumbra = rest; DWI-covered slices only).
External: HeadSOAR (Dryad, n = 1,368; eTICI 2b/2c/3 coded separately; no imaging volumes).

## Voxel extraction (Kaggle kernel isles24-fingerprint, private)
Per patient, ipsilateral non-CSF brain on DWI-covered slices, each voxel tabulated by:
Tmax bin (s): <4, 4-6, 6-8, 8-10, 10-14, 14-20, >=20; rCBF bin: <0.30, 0.30-0.50, 0.50-0.70, 0.70-0.90, >=0.90;
depth from brain surface (mm, 3-D distance transform of the brain mask): 0-4, 4-8, 8-16, 16-30, >=30;
distance from core (mm): in core, 0-5, 5-10, 10-20, >=20 (no core: >=20);
and final infarct yes/no. Output = counts (voxels, infarcted voxels) per patient x cell. Also per patient: connected components
of the ipsilateral final infarct (>= 0.05 mL), infarct outside hypoperfusion by depth, and the same tabulation in the
contralateral hemisphere (negative control).

## Primary analysis (P1): does the excess loss after 2c depend on the severity of baseline ischemia?
Unit: penumbral voxels (Tmax > 6 s, rCBF >= 0.30), aggregated to patient x Tmax bin. Binomial GLM (logit), infarcted / total,
with Tmax as log2 of the bin midpoint (6-8 -> 7, 8-10 -> 9, 10-14 -> 12, 14-20 -> 17, >=20 -> 24), is2c, is2c x log2 Tmax,
adjusted for age, NIHSS, log core volume, onset-to-recanalisation time; patient-clustered robust SEs (GEE, independence).
Estimand: ratio of ORs per doubling of Tmax (2c vs 3). Inference: GEE Wald and a patient-level permutation test of TICI
labels (5,000 permutations, adjusted model). Missing onset time: complete case; sensitivity without the time term (n = 97).

## Secondary analyses (BH-FDR across S1-S4; S5-S7 descriptive/predictive)
- S1 depth: same model with depth bin instead of Tmax: 2c x superficial (depth < 8 mm) interaction, adjusted for log2 Tmax.
- S2 distance from core: 2c x distance (log2 midpoint) interaction: does 2c lose tissue far from the core (distal branch
  territories) more than near it?
- S3 fragmentation: number of infarct components and log infarct volume outside the baseline hypoperfusion: 2c vs 3,
  negative binomial / OLS (HC1), adjusted for age, NIHSS, log core, log hypoperfusion, onset time.
- S4 time: 2c x onset-to-recanalisation time on log penumbra lost (patient level, OLS HC1, adjusted as above).
- S5 "value of eTICI 3": binned voxel model (Tmax x rCBF x depth x TICI) fitted leave-one-patient-out; for each 2c patient,
  predicted loss under 2c minus predicted loss under 3 = mL attributable to the residual 10%. Validation: LOPO error of
  predicted vs observed final infarct-in-hypoperfusion volume, TICI-specific vs TICI-agnostic model (paired bootstrap).
  Disability: proportional-odds model of 3-month mRS on log final infarct (n = 127, adjusted for age and NIHSS) converts
  the mL difference to an expected common OR / mRS shift.
- S6 external clinical (HeadSOAR): eTICI 2c vs 3, ordinal 90-day mRS, adjusted for age, sex, NIHSS, ASPECTS, IVT, occlusion
  site, anaesthesia, onset-to-reperfusion time, randomised group; also 7-day NIHSS (log), sICH. Interaction 2c x
  onset-to-reperfusion time (tests the tissue clock clinically). Triangulation: compare the HeadSOAR 2c-vs-3 common OR with
  the S5 tissue-predicted common OR.
- S7 negative control: contralateral-hemisphere infarct proportion, 2c vs 3 (expected null).

## Sensitivity (P1 and S1)
Exclude QC flags (bilateral, LVO/Tmax side conflict, >50% contralateral infarct); continuous Tmax restricted to 6-20 s;
alternative core definition rCBF < 0.20 / < 0.38 (via rCBF bins); leave-one-patient-out influence (range of the estimate);
mixed binomial model with a patient random intercept (if it converges); E-value for the main 2c effect.

## Interpretation rules (fixed now)
The tissue fingerprint is claimed only if P1 or S1/S2 survive their tests; otherwise the paper reports that the 2c excess loss
is uniform across tissue classes. The "value of eTICI 3" model is reported with its LOPO validation regardless of size.
Small numbers (22 eTICI 2c) are stated as the main limitation.

## Addendum A (2026-12-02, written before running; added after S4/S6 were seen, so these are secondary/exploratory)
Literature check: no study gives a time-equivalent for eTICI 3 vs 2c; no study tests glucose x 2c vs 3; HeadSOAR's own paper
reported head position x eTICI only for 90-day mRS.
- A1 exchange rate (HeadSOAR): adjusted proportional-odds mRS model with is2c and onset-to-reperfusion hours (same adjustment
  as S6a). Break-even minutes = 60 x log(OR 2c vs 3) / log(OR per hour). 95% CI by patient bootstrap (2,000; fast PO fitter).
  Also 2b vs 3. ISLES tissue analogue: OLS log penumbra lost ~ is2c + hours + adjustment; minutes = 60 x b_2c / b_hour
  (reported only if the hour coefficient is > 0, i.e. tissue loss rises with delay).
- A2 sICH after 2c (HeadSOAR): logistic sICH ~ is2c (+ is2b) with S6 adjustment, then + admission SBP, glucose, AF;
  interaction is2c x IVT. Any ICH and malignant edema as secondary outcomes.
- A3 glucose x 2c: HeadSOAR ordinal mRS ~ is2c x glucose (per 18 mg/dL = 1 mmol/L) + adjustment, LR test; 7-day NIHSS.
  ISLES: log penumbra lost ~ is2c x glucose + adjustment (n with glucose).
- A4 head position (randomised, flat vs elevated) x reperfusion (2b-2c incomplete vs 3 complete) on 7-day NIHSS (log),
  malignant edema, sICH; interaction tests. 90-day mRS shown only for completeness (already published).
Multiplicity: BH-FDR across the A1-A4 interaction/primary tests; all labelled exploratory.

## Addendum B (2026-12-02, written before running): imaging analyses using all 149 ISLES'24 patients
Literature check: CoW configuration has been related to clinical outcome after thrombectomy in small series, but not to
penumbral tissue fate; voxel-wise penumbral net water uptake (NWU) has not been tested as a predictor of infarction.
Extraction (Kaggle kernel isles24-imaging2, private; v3 masks unchanged): CTA and CoW segmentation resampled to the NCCT grid.
- CoW: per label volume and centroid; ipsilateral/contralateral assigned by world-x relative to the hypoperfusion centroid;
  communicating segments present if >= 10 voxels (Acom, ipsilateral Pcom, contralateral Pcom) and ACA symmetry
  (ipsilateral/contralateral ACA volume). Label IDs follow TopCoW (verified from centroid geometry before use).
- CTA leptomeningeal index: contrast-filled vessel voxels (CTA > 150 HU, brain, non-bone) in the ipsilateral hypoperfused
  region / the same count in its mirror image across the fitted midline.
- NWU: voxel NWU = 100 x (1 - HU_ipsi / HU_mirror), NCCT 3x3 median filtered, both HU in 20-60; tabulated by NWU bin
  (<-2, -2-0, 0-2, 2-4, 4-8, >=8 %) x Tmax bin x rCBF bin x final infarct; per patient median NWU of core and penumbra.
- Clot: LVO-mask volume (mL) and length (largest principal extent, mm).
Analyses (all 149 unless the variable is missing; adjustment: age, NIHSS, log hypoperfusion, reperfusion category
2c/3 vs 2b-or-less vs unknown, onset-to-imaging time where stated):
- I1 collateral hierarchy: penumbral infarction (voxel binomial, patient-clustered SEs) and 3-month mRS (proportional odds) on
  (a) CoW communicating segments, (b) CTA leptomeningeal index (log2), (c) HIR and penumbral rCBV; each alone, then jointly.
  Primary: CTA leptomeningeal index -> penumbral infarction.
- I2 penumbral water clock: penumbral voxel infarction ~ NWU bin + Tmax bin + rCBF bin (+ patient adjustment); primary =
  trend across NWU bins (per 2% NWU); LOPO check whether NWU improves patient-level prediction of penumbra lost; correlation
  of penumbral NWU with onset-to-imaging time.
- I3 clot: log clot volume / length -> log hypoperfusion and -> eTICI 3 vs less (logistic).
BH-FDR across the I1-I3 primary tests. All results reported whatever they show.

## Addendum B2 (2026-12-02, written after the 5-patient smoke tests and before the full imaging run)
- CTA is a separate acquisition in its own scanner space: rigid CTA -> NCCT registration (SimpleITK, Mattes MI; vertex-anchored
  start, moments fallback). CTA leptomeningeal index used only if skull (HU > 400) Dice >= 0.70 AND >= 50% of CoW voxels lie on
  CTA > 150 HU after registration. Patients failing QC are excluded from the CTA analysis only; numbers reported.
- NWU computed on locally averaged tissue HU (9x9 in-plane window, CSF excluded) because single-voxel mirrored HU mixes grey and
  white matter and is quantised (smoke test). NWU bin midpoints for the trend: -4, -1, 1, 3, 6, 10 %.
- I3 (clot burden) dropped: the LVO masks are occlusion-site markers (~16 voxels, ~1.6 mm), not clot segmentations. The CoW
  label touched by the marker (ICA vs MCA vs ACA) is used only as a descriptive occlusion-site variable.
- I1 penumbral infarction is analysed at patient level (penumbra lost / penumbra, quasi-binomial GLM), adjustment: age, NIHSS,
  log hypoperfusion, reperfusion category (eTICI 2c-3 / 2a-2b / not recorded). CoW ipsilateral side = side of the hypoperfusion,
  assigned by the mean ipsilateral fraction of the paired right/left labels (TopCoW IDs: 2/3 PCA, 4/6 ICA, 5/7 MCA, 8/9 Pcom,
  10 Acom, 11/12 ACA); a segment is present if >= 10 voxels.

## Addendum C (2026-12-02 ~08:00, written before running): atlas-space imaging on all 149 patients, and ghost core
Extraction (Kaggle kernels isles24-atlas-*, private): v3 masks unchanged; NCCT brain registered to MNI152 (nilearn 2 mm T1
template; SimpleITK affine then B-spline, Mattes MI on brain-only images); QC = Dice(warped NCCT brain, MNI brain mask) >= 0.80.
Masks warped to MNI (nearest neighbour); Harvard-Oxford cortical + subcortical (maxprob thr25) regions, ipsilateral/contra-
lateral by MNI x relative to the warped hypoperfusion centroid. Per region: hypoperfusion, core, penumbra, final infarct,
penumbra lost (mL). Frailty: CSF fraction of brain (native space) and contralateral cerebral white-matter HU minus contralateral
cortex HU (warped NCCT, HU 15-60). Follow-up ADC: rADC = median ADC in the final infarct / median ADC in contralateral
non-infarcted tissue (DWI-covered).
- C1 (primary C): does infarct location add to volume for 3-month mRS? LOPO cross-validated ridge proportional-odds models:
  base (age, NIHSS, log final infarct) vs base + regional infarct volumes (log1p, ipsilateral regions with infarct in >= 10
  patients). Metric: ordinal concordance (Harrell's C over all pairs with different mRS); paired bootstrap of the difference.
- C2: admission penumbra weighted by the (nested, LOPO) regional weights from C1 vs total penumbra volume for mRS (same metric).
- C3: rADC (per 0.1): eTICI 2c vs 3 (OLS, adjusted as S-analyses) and -> mRS adjusted for log final infarct.
- C4: frailty (CSF fraction per 5%, WM-cortex HU difference per 1 HU) -> penumbral infarction fraction (quasi-binomial,
  adjusted for age, NIHSS, log hypoperfusion, reperfusion category) and -> mRS.
- I4 ghost core (from the imaging-2 NWU table): within CTP core voxels, infarction OR per 2% NWU (adjusted for Tmax and rCBF
  bins and patient factors, patient-clustered); patient level: share of core not infarcted vs median core NWU (Spearman).
BH-FDR across C1, C2, C3 (2c vs 3), C4 (penumbra), I4 primaries. Reported whatever they show.

## Addendum D (2026-12-02 ~08:45, written before running)
- N1 water-corrected mismatch: penumbra split by NWU >= 4% ('committed') vs < 4% ('salvageable'), as the share of NWU-valid
  penumbral voxels x native penumbra volume. Primary: LOPO ordinal C for 3-month mRS, base (age, NIHSS, log core, log penumbra,
  reperfusion category) vs base + committed-penumbra share; paired bootstrap. Secondary: committed share -> penumbral infarction
  (quasi-binomial) and -> mRS (proportional odds), all patients and eTICI 2c-3 only.
- N8 contralateral (unaffected-hemisphere) CBF: v3 reference CBF (median CBF of contralateral non-CSF tissue with Tmax < 4 s),
  log2, with centre fixed effects (scanner calibration): -> penumbral infarction and -> mRS, adjusted as N1.
- N6 follow-up swelling (Kaggle, 4 worker processes per session): follow-up DWI brain volume ipsilateral / contralateral
  hemisphere (NCCT-space midline), minus the same ratio on admission NCCT ('swelling index'); maximum midline displacement of the
  DWI brain centroid per slice. Tests: penumbral NWU -> swelling index (OLS, adjusted for log final infarct, age, NIHSS);
  eTICI 2c vs 3 -> swelling index; swelling index -> mRS adjusted for log final infarct.
BH-FDR across N1, N8, N6 primaries.
- N6 validity gate (added 2026-12-02 09:00 after the 4-patient smoke test, before the full run): the follow-up DWI is supplied
  registered to NCCT, possibly non-rigidly, which could erase swelling (smoke: a 170 mL infarct showed ipsilateral shrinkage).
  The swelling index is analysed only if it correlates positively with log final infarct volume (Spearman rho > 0.2, P < 0.05)
  across all patients; otherwise N6 is reported as not measurable in this dataset and no outcome test is run.

## Addendum E (2026-12-02 ~10:15, written before running): expansion of the penumbral water clock
Committed penumbra = penumbral voxels with NWU >= 4 % (as in N1); NWU as in I2 (9x9 local mean, mirrored).
- E1 PRIMARY (integrative): in eTICI 2c-3 patients, penumbral voxel infarction ~ is2c x committed + Tmax bin + rCBF bin + age,
  NIHSS, log core (binomial, patient-clustered SEs). Hypothesis: the 2c excess is concentrated in non-committed penumbra
  (interaction ratio of ORs < 1). Inference: Wald and patient-level permutation of TICI labels (5,000). Reported: 2c OR in
  committed and in non-committed tissue; infarct % in the four cells.
- E2: NWU (per 2 %) x Tmax stratum (6-10 s vs >= 10 s) on penumbral infarction, all patients; OR per 2 % in each stratum.
- E3: tissue clock vs wall clock (patients with onset-to-imaging time): penumbral infarction fraction ~ penumbral NWU (z) +
  onset-to-imaging time (z) + adjustment (quasi-binomial); compare standardised coefficients; mRS likewise. Wake-up vs known
  onset: penumbral NWU (Mann-Whitney) and NWU effect within wake-up strokes.
- E4: committed voxels by distance from core (from the new kernel): NWU (per 2 %) x distance-from-core (log2) interaction on
  infarction; share of committed tissue within 10 mm of core.
- E5: predictors of median penumbral NWU (OLS, standardised): age, glucose, AF, NIHSS, onset-to-imaging, HIR, penumbral rCBV,
  log core, occlusion site (ICA vs MCA from the CoW label touched by the occlusion marker).
- E6: decision curve for mRS 0-2 (eTICI 2c-3), LOPO logistic predictions, base (age, NIHSS, log core, log penumbra) vs base +
  committed share; net benefit at thresholds 0.2-0.7.
- R robustness (new kernel): NWU recomputed with 5x5 and 15x15 windows; non-mirror reference (median HU of contralateral
  non-CSF tissue in the same 4 slices and the same depth bin); exclusion of voxels within 3 mm of CSF. For each: I2 primary
  voxel OR per 2 % (same model) and patient-level mRS OR per 10 % committed share in eTICI 2c-3.
BH-FDR across E2-E6 primary tests; E1 tested at 0.05. Reported whatever they show.

## Addendum F (2026-12-02, written before running): analyses requested by an external novelty review
Context: CT hypodensity in the penumbra (Vandewalle 2025), the water "tissue clock" (Broocks 2016/2019), collaterals-water
(Winkelmeier 2024) and MRI markers of regional penumbral fate (Scheldeman 2025 FLAIR; Naegele 2025 BBB leakage) are published.
The claim tested here is narrower: NCCT water predicts the fate of individual penumbral regions beyond CT perfusion, across
centres, and in relation to reperfusion completeness. Unit: penumbral voxels (CTP Tmax > 6 s, not core) with valid NWU,
aggregated as patient x NWU bin x Tmax bin x rCBF bin cells (I2 data).
- F1 PRIMARY F: incremental prediction. Binomial GLM, imaging only: base = Tmax bin + rCBF bin (CT perfusion) vs base + NWU bin.
  10-fold cross-validation with folds by patient (seed 2026); pooled voxel AUC and Brier score of out-of-fold predictions;
  difference (base+NWU minus base) with 2,000 patient-cluster bootstrap CIs. Per-patient Dice of the predicted infarct in the
  penumbra (threshold chosen in each training fold to maximise mean Dice), patients with >= 1 mL penumbra lost; paired Wilcoxon.
- F2: cross-centre validation of F1 (train on ISLES centre 1, test on centre 2 and the reverse); AUC difference with patient
  bootstrap in the test centre.
- F3: water x reperfusion completeness (eTICI 2c-3 patients): voxel infarction ~ NWU (continuous, per 2 %) x is2c + Tmax + rCBF
  + age, NIHSS, log core; patient-clustered SEs and 5,000-permutation test of TICI labels; and the same interaction with patient
  fixed effects (within-patient). OR per 2 % NWU reported in eTICI 3 and in 2c.
- F4: water vs time on a common scale (patients with onset-to-imaging time): likelihood-ratio chi-square of adding each to a
  base model (age, NIHSS, log hypoperfusion, reperfusion category) for penumbral infarction fraction (quasi-binomial deviance)
  and 3-month mRS (ordinal); LOPO ordinal C for base + time vs base + water; bootstrap CI for the difference in standardised
  log-ORs (1,000 patient bootstraps).
Reported whatever they show; F2-F4 secondary (BH-FDR across F2-F4).

## Addendum G (2026-12-02, written before running): expansion toward clinically actionable, novel questions
Novelty check (web): no prior quantification of water x time-to-reperfusion for penumbral fate; no water-corrected mismatch
reclassification; voxel-level CT permeability -> penumbral fate untested (patient-level PS did not predict penumbral change,
Songsaeng 2020); water in Tmax 4-6 s "benign oligaemia" not studied.
Local (I2 voxel cells; patient covariates; ISLES clinical times):
- G1 PRIMARY G: water x imaging-to-reperfusion time (door-to-recanalisation minus door-to-imaging, hours), eTICI 2c-3 patients:
  penumbral voxel infarction ~ NWU (per 2%) x time + Tmax bin + rCBF bin + age, NIHSS, log core, is2c; patient-clustered SEs and
  the same interaction with patient fixed effects. Clinical translation by g-computation: predicted mL of penumbra lost per
  +30 min (and per 100 mL of penumbra) in low-water (< 4%) vs water-laden (>= 4%) tissue; 2,000 patient bootstraps.
- G2: water x admission glucose (per mmol/L), same model (glucose perturbed +/-5% in the public data; secondary).
- G3: water-corrected mismatch: salvageable = CTP penumbra x (1 - water-laden share). Target-mismatch class (core < 70 mL,
  mismatch ratio >= 1.8, mismatch volume >= 15 mL) with CTP penumbra vs corrected penumbra; number reclassified; LOPO ordinal C
  for 3-month mRS: standard penumbra vs corrected salvageable volume (with age, NIHSS, log core).
- G4: point of no return: in eTICI 3 patients with imaging-to-reperfusion <= median, infarct % by NWU bin; does any water level
  exceed 50% infarction? (descriptive, Wilson CIs).
Kaggle (4 workers per session, parallel kernels):
- K1: per-voxel sample (up to 30,000 per patient per region) of penumbra, core and the Tmax 4-6 s ring with NWU, Tmax, rCBF,
  rCBV, relative MTT, depth, distance to core, infarct. Analyses: (a) water beyond all four perfusion maps + geometry
  (patient-grouped 10-fold CV, logistic with natural splines; AUC difference, patient bootstrap); (b) water in the Tmax 4-6 s
  ring: infarction OR per 2% NWU, clustered; share of ring infarction occurring in water-laden ring tissue.
- K2: CT leakage index from raw 4D CTP (if registrable): late-phase residual enhancement = mean of the last 3 frames minus
  pre-contrast baseline, relative to contralateral normal tissue, in penumbral voxels; tested for penumbral infarction
  (clustered, adjusted for Tmax and rCBF) alone and with NWU. Feasibility gate first: CTP frames must register to NCCT with
  skull Dice >= 0.7 in >= 80% of patients.
BH-FDR across G1-G4, K1a, K1b, K2 primaries. Everything reported whatever it shows.

### Addendum G, K2 feasibility result (2026-12-02, recorded before any leakage analysis)
Diagnostic kernel isles24-k2-diag (subjects 0001-0003): raw CTP is 220 x 220 x 16 x 44-55 frames, 1 x 1 x 5 mm, 16 slices
(covers ~96% of brain). Rigid MI registration of the early-frame mean to NCCT gave skull Dice 0.63, 0.69, 0.69: 0/3 >= 0.7.
Gate failed -> K2 is NOT run (the threshold is not relaxed after seeing the result). Reported as not feasible on these data.

### Addendum G results (2026-12-02; all pre-specified analyses reported)
Files: results/paper2_expansion_G.csv, paper2_expansion_K1.csv, paper2_expansion_FDR.csv; scripts 98, 99 (K1 analysis run on
Kaggle kernel isles24-k1-analysis, memory-limited deviations: models fit on <= 10,000 voxels per patient; fixed effects on
<= 3,000 per patient with a numpy IRLS + cluster sandwich; full-data clustered OR identical, 1.022).
- K1a (q = 0.010): water adds to ALL four perfusion maps + depth + distance to core. Clustered OR 1.022 per 2% (1.012-1.033),
  P = 2e-5; within-patient 1.013 (1.005-1.021), P = 0.0015; CV AUC 0.694 -> 0.703, delta +0.009 (0.003-0.015), P = 0.002.
  Per-patient AUC improved in 74/138 (P = 0.10). Effect is about one quarter of the Tmax/rCBF-only estimate (1.08).
- G1 (q = 0.71): no water x time interaction (ratio 0.99, P = 0.42; within-patient P = 0.58). Each hour from imaging to
  reperfusion raised penumbral infarction odds similarly in low-water (OR 1.54/h) and water-laden tissue (1.44/h);
  g-computed loss ~1.9 vs 2.3 mL per 100 mL penumbra per +30 min (difference P = 0.48).
- G2 (q = 0.88): no water x glucose interaction.
- G3 (q = 0.25): water correction moved 12/131 patients out of target mismatch; LOPO ordinal C 0.638 -> 0.650 (P = 0.10).
- G4 (descriptive): after fast eTICI 3, penumbral infarction rose from 5.5% (NWU < -2%) to 10.4% (NWU >= 8%); no water level
  approached 50% -> no point of no return.
- K1b (q = 0.88): in the Tmax 4-6 s ring, water did not predict infarction once Tmax/rCBF were modelled (OR 1.001, P = 0.88);
  ring infarction 5.9% vs 4.7% (water-laden vs low-water).
- K2: not run (feasibility gate failed).

## Addendum H (2026-12-02 evening, written before running): overnight Tier-1 expansion, image analysis
Aim: test, on all ISLES'24 patients, image-analysis questions in the same direction (admission-CT water and the fate of the
CT-perfusion penumbra) that were not covered by addenda B-G. Every analysis below is reported whatever it shows.
Preprocessing kernel K3 (CPU, 4 chunks): tissue pipeline v3 masks unchanged; NWU (9x9 mirrored) unchanged; plus
 (i) CTA -> NCCT rigid registration (SimpleITK, moments init, Mattes MI, 3 levels; CTA first resampled to 1 mm); QC gate:
     skull (> 300 HU) Dice >= 0.75 in NCCT space; patients failing the gate are excluded from H2 only; H2 is run only if
     >= 80% of patients pass (gate fixed after a 6-patient probe showed CTA is in native space, before any CTA analysis);
 (ii) CTA filling = CTA - NCCT in non-vessel tissue (CTA < 100 HU), 9x9 in-plane mean, ratio ipsilateral / mirror;
 (iii) neighbourhood water = mean NWU in an in-plane annulus 10-20 mm around each voxel (tissue voxels with valid NWU);
 (iv) grey/white class: mirrored (contralateral) 5x5 mean HU above vs below the patient's Otsu threshold of contralateral
      tissue HU (20-50 HU);
 (v) deep-learning arrays: DWI-covered slices, affected hemisphere flipped to image-left, 192 x 192 in-plane resampling;
      channels Tmax, rCBF, rCBV, rMTT, NCCT, mirrored NCCT, NWU map; masks brain, ipsilateral hypoperfusion, core, penumbra;
      label final infarct.
 (vi) voxel sample (<= 15,000 per patient, penumbra) with NWU, perfusion, depth, dcore, neighbourhood water, CTA filling, GM.
- H1 PRIMARY H (GPU): deep-learning ablation. 2D U-Net (4 levels, 16-128 channels), loss BCE + soft Dice restricted to the
  ipsilateral hypoperfused tissue, 60 epochs, Adam 1e-3, flips up-down only + small rotations/intensity jitter, 5-fold
  patient-grouped CV (same folds for all arms), 3 seeds per arm averaged. Arms: A perfusion (4 maps); B = A + NCCT + mirrored
  NCCT (raw image); C = A + NWU map. Primary: penumbral-voxel AUC, B minus A (out-of-fold, pooled), 1,000 patient bootstraps.
  Secondary: C minus A; B minus C (does the network find more than NWU?); per-patient Dice of predicted (p >= 0.5) vs final
  infarct within the hypoperfused tissue; absolute error of predicted final volume (sum of probabilities, mL); LOPO ordinal C
  for 3-month mRS of predicted final volume (+ age, NIHSS), arm B vs A.
- H2 (if the gate passes): voxel CTA filling. (a) penumbral infarction ~ NWU (per 2%) x CTA filling (per 0.1, centred) + Tmax
  bin + rCBF bin, patient-clustered: interaction = primary H2 (hypothesis: water is more lethal where filling is poor);
  (b) NWU OR adjusted for CTA filling (does water survive collateral filling?).
- H3: field effect: neighbourhood water (per 2%) added to own NWU + perfusion splines (as K1a): clustered OR (primary H3) and
  patient-grouped 10-fold CV AUC difference.
- H4: grey vs white matter: NWU (per 2%) x GM interaction on penumbral infarction (clustered, perfusion bins); OR in each class.
- H5: mediation (patient level, local): proportional-odds 3-month mRS on penumbral water-laden share (per 10%) + age, NIHSS,
  log core, log penumbra, is2c/other; then + log penumbra lost (mL). Proportion explained = 1 - beta_adjusted / beta_total;
  2,000 patient bootstraps. Interpretation: share of water's outcome association that runs through penumbral infarction.
- H6: futile recanalisation (eTICI 2c-3, mRS 4-6): logistic on penumbral water-laden share (per 10%) + age, NIHSS, log core,
  log penumbra; LOPO AUC with vs without water.
- H7 (EXPLORATORY, re-specification after the K2 gate failed; labelled as such): CT leakage from raw 4D CTP with a new
  registration (temporal-maximum CTP image to NCCT, moments init, MI, 3 levels) and a gate based on head-mask Dice >= 0.85
  (skull Dice is limited by the 5-mm CTP slices). Leakage = mean of last 3 frames minus mean of first 3 frames (9x9 mean),
  ratio to mirror; tested as K2 planned. Reported as exploratory whatever it shows, outside the FDR family.
BH-FDR across H1, H2 (interaction), H3, H4, H5 (P of the mediator-adjusted change), H6 (AUC difference).
If a pipeline step fails (code error, gate), the fix and the reason are recorded here before results are inspected.
- H8 (added 2026-12-02 before running, after noticing 24-h NIHSS in the patient table, n = 84): early clinical course:
  log(1 + 24-h NIHSS) ~ penumbral water-laden share (per 10%) + age, log(1 + admission NIHSS), log core, log penumbra,
  reperfusion category (OLS, HC3). In the FDR family.
- H pipeline fix (before any H2 analysis): the K3 smoke test showed CTA and NCCT are in different scanner spaces (identity
  skull Dice ~0; MI from identity failed in 4/6). K3 now uses the CTA registration already validated in the imaging-2 kernel
  (vertex-anchored centroid start, moments fallback, Mattes MI, 3 levels; median bone Dice 0.90 across 149 patients). The
  H2 gate (skull > 300 HU Dice >= 0.75; >= 80% of patients) is unchanged.
- H7 fix (before any leakage analysis): the K2 diagnostic computed skull Dice over the whole NCCT skull although raw CTP covers
  only a 16 x 5 mm slab, which caps Dice (~0.65) regardless of alignment. H7 computes skull Dice (> 400 HU) and head-mask
  Dice (> -200 HU) inside the CTP field of view. Gate: FOV skull Dice >= 0.7 (the original K2 threshold) in >= 80% of
  patients; head-mask Dice >= 0.85 reported. Leakage contrast = ipsilateral minus mirror (HU) as primary because the mirror
  ratio has near-zero denominators; ratio reported too. H7 stays EXPLORATORY (fix made after the K2 gate failure was seen).

### Addendum H interim results (2026-12-03, before H1; all pre-specified analyses reported)
Files: results/paper2_expansion_H_patient.csv, paper2_expansion_H_voxel.csv, paper2_expansion_H7.csv.
- Operational note: an H2-H4 kernel and an H1 arm-A run were launched before K3 chunk 5 finished (120/149 patients); both
  were discarded unread and relaunched on all patients.
- H3 (primary): neighbourhood water (10-20 mm annulus) OR 1.095 per 2% (1.040-1.152), P = 0.0005, beyond own NWU (1.014) and
  splines of all four perfusion maps + depth + distance to core; CV AUC 0.714 -> 0.725 (+0.011, -0.000 to 0.023, P = 0.054).
- H4 (primary): water x grey matter ratio 1.021 (1.008-1.034), P = 0.0013; water OR 1.039 per 2% in grey vs 1.023 in white
  matter penumbra.
- H2 (primary): CTA gate passed (136/143, 95%). Water x CTA filling interaction null (P = 0.54). CTA filling independently
  protective (OR 0.982 per +0.1, P = 0.013); water unchanged after adjusting for filling (1.025), in every filling tertile.
- H5: 39% (10%-172%) of the water-mRS association explained by penumbral infarction (P = 0.002); direct OR 1.31 (P = 0.16).
- H6: water-laden share -> futile recanalisation OR 1.70 per 10% (P = 0.04); LOPO AUC gain +0.042 (P = 0.23).
- H8: 24-h NIHSS null (P = 0.43).
- H7 (exploratory): CTP registration gate passed (138/149, FOV skull Dice median 0.86). Leakage contrast not associated with
  penumbral infarction (OR 1.05 per 5 HU, P = 0.23); water unchanged after adjusting for leakage (1.024, P < 0.0001);
  leakage-water correlation r = -0.05.

## Addendum J (2026-12-03 ~05:00, written before running): Tier-1 expansion while the H1 GPU runs
Scope: every question is about the same claim (admission NCCT shows which part of the CT-perfusion penumbra dies), extended
to (a) the two other early ischaemic CT signs besides hypodensity, quantified voxel-wise, (b) whether the predictive water is
below visual detection, (c) end-arterial deep grey matter, and (d) "one-scan" water measured on the CT-perfusion acquisition
itself. Unit: penumbral voxels (v3 masks, DWI-covered slices) with valid NWU; final infarct label. Adjustment set "PERF" =
natural splines (df 4) of Tmax, log rCBF, log rCBV, rMTT, depth, distance to core (as K1a/H3). Models: binomial GLM,
patient-clustered SEs, <= 8,000 voxels per patient with weights rescaled. Reported whatever they show.
Kernel J (CPU, 4 chunks, private; tissue pipeline v3 + K3 code for perfusion/geometry, no CTA):
 (i) focal swelling = local CSF effacement: CSF (3x3-median NCCT < 15 HU inside brain) fraction in a 15 x 15 mm in-plane window
     over brain voxels, mirror minus ipsilateral (percentage points; positive = less CSF = swelling);
 (ii) loss of grey-white differentiation = 100 x (1 - SD_ipsi / SD_mirror) of tissue HU in a 9 x 9 in-plane window;
 (iii) CTP-baseline water: raw 4D CTP registered to NCCT exactly as H7 (GEOMETRY init + Mattes MI); baseline image = mean of
     the frames before contrast arrival (arrival = first frame whose FOV-brain mean exceeds the mean of frames 1-2 by > 2 HU;
     at least 2, at most 8 frames); NWU_CTP computed like NWU (9 x 9 tissue mean, mirror, 15-60 HU). Gate as H7: FOV skull
     Dice >= 0.7 (patients failing excluded from J6 only).
- J1 PRIMARY: swelling per +10 percentage points of CSF effacement -> penumbral infarction, + NWU (per 2%) + PERF. Two-sided;
  prior expectation (isolated swelling without hypodensity reflects compensatory vasodilation and is often reversible) = OR < 1.
  Secondary: swelling OR without NWU; swelling x NWU interaction.
- J2 PRIMARY: grey-white differentiation loss per +10% -> penumbral infarction, + NWU + PERF.
- J3 PRIMARY (K3 voxels, local): sub-visual water: NWU OR per 2% + PERF restricted to voxels with NWU < 4% (below the
  committed threshold, usually not visible). Secondary: share of the water-attributable excess infarction (g-computation:
  predicted minus predicted with NWU > 0 set to 0) that lies in voxels with 0 <= NWU < 4%.
- J4 PRIMARY (K3 voxels, local): end-arterial deep grey matter: tissue class = cortical GM (GM & depth < 10 mm), deep GM
  (GM & depth >= 20 mm), WM (not GM); model NWU (per 2%) x class + Tmax bins + rCBF bins (as H4); primary = ratio of the water
  OR deep GM vs cortical GM. OR per 2% in each class reported.
- J5: full quantitative NCCT early-sign profile: patient-grouped 10-fold CV (seed 2026), logistic: PERF + spline(NWU) vs
  PERF + spline(NWU) + spline(swelling) + spline(GWD loss); pooled weighted AUC difference, 1,000 patient bootstraps.
- J6 PRIMARY: one-scan water: NWU_CTP (per 2%) -> penumbral infarction + PERF (clustered OR). Secondary: voxel and patient-level
  (median penumbral) agreement of NWU_CTP with NCCT NWU (Pearson r, Bland-Altman bias and limits); CV AUC gain over PERF of
  NWU_CTP and of NCCT NWU in the same patients and voxels (difference of the two gains, patient bootstrap).
BH-FDR across J1, J2, J3, J4, J5, J6 primaries. If a pipeline step fails, the fix is recorded here before results are read.
- J6b (added 2026-12-03 ~05:40, after the 3-patient smoke test of kernel J and before any full-run result): patient-level
  translation of one-scan water: CTP-baseline water-laden share (penumbral voxels with NWU_CTP >= 4%, voxel-weighted, per 10%)
  -> 3-month mRS, proportional odds adjusted as H5 (age, NIHSS, log core, log penumbra, reperfusion category); the same model
  with the NCCT water-laden share for comparison; LOPO ordinal C of base vs base + CTP share. Secondary (outside the FDR family).
- Smoke-test note (kernel J, 3 patients): CTP contrast arrived at frames 11-19, so the baseline used the 8-frame cap in all
  three; FOV skull Dice 0.89-0.92. No change to the plan.
- J3 result recorded early (local run finished first): sub-visual water OR 1.001 per 2% (0.988-1.014), P = 0.85. Additional
  J ideas below were written after seeing only this J3 primary.
- J7 (local, K3 voxels; patient level): water topography. Per patient: heterogeneity = IQR of penumbral NWU (voxel-weighted);
  gradient = slope of NWU on log2(distance to core) (patients with core). Outcome: penumbral infarction fraction (quasi-binomial,
  weights = penumbral mL), adjusted for median penumbral NWU, age, NIHSS, log hypoperfusion, reperfusion category. Primary J7 =
  heterogeneity per 1 SD; gradient per 1 SD secondary.
- J8 (local, K3 voxels + atlas-kernel contralateral HU): water x leukoaraiosis. Patient WM rarefaction = contralateral WM minus
  cortex HU (atlas kernel, MNI QC pass). Voxel model NWU (per 2%) x WM rarefaction (per 1 HU, centred) + Tmax bins + rCBF bins,
  clustered; primary = interaction; water OR by tertile of rarefaction. Question: is mirrored water still informative in
  patients with small-vessel disease?
BH-FDR family for Addendum J extended to J1-J8 primaries (J6b outside).
- J operational note (2026-12-03 ~11:45, before any J1/J2/J5/J6 result was seen): the first run of the J1/J2/J5/J6 analysis was
  started on the laptop by mistake, exhausted memory and was stopped with no output. It is rerun as a private Kaggle kernel
  (isles24-j-analysis, sources = the four J extraction kernels) with <= 5,000 voxels per patient instead of 8,000 (memory).
- H1 operational note (2026-12-03 ~12:10): arm C (version 1, T4) sat in the Kaggle GPU queue for ~50 min after the laptop
  slept overnight; resubmitted unchanged as version 2 on a P100 accelerator. Same code, folds and seeds; only the GPU type
  differs from arms A and B (T4). Arm A and B results were already final.
- Correction to the H1 operational note: the resubmitted arm C ran on a Tesla T4 (kernel log), as did arms A and B (the P100
  request was not applied), so all three arms used the same GPU type. 143 patients, 183 min.

### Addendum H final + Addendum J results (2026-12-04; all pre-specified analyses reported)
Files: results/paper2_expansion_H1.csv, paper2_expansion_J_local.csv, paper2_expansion_J_kernel.csv, paper2_expansion_J78.csv,
paper2_expansion_J6b.csv, paper2_expansion_FDR_HJ.csv. All J1/J2/J5/J6, H1 and J6b computations ran as private Kaggle kernels
(isles24-j-analysis, isles24-final-eval); J3/J4/J7/J8 ran locally before the compute-on-Kaggle rule.
- H1 (primary, q = 0.063): U-Net penumbral AUC 0.739 (perfusion) -> 0.769 (+ NCCT image), +0.031 (0.002-0.059), P = 0.036;
  + NWU map 0.757 (+0.018, P = 0.22); image vs NWU map +0.012 (P = 0.27). Dice median 0.084 -> 0.147 (P = 0.03); volume error
  and mRS C n.s. Nominally positive, does not survive FDR across the H family.
- H family BH-FDR: H3 q = 0.0035, H4 q = 0.0046, H5 q = 0.0047 survive; H1 0.063, H6 0.32, H8 0.50, H2 0.54 do not.
- J1 (primary, q = 0.0001): focal swelling (local CSF effacement) predicted penumbral infarction beyond NWU and all perfusion
  splines, OR 1.20 per +10 points (1.10-1.30), P = 1.2e-5; OPPOSITE to the stated prior (OR < 1). NWU unchanged (1.027);
  no swelling x NWU interaction (P = 0.42); r(swelling, NWU) = -0.23.
- J5 (primary, q = 0.024): swelling + grey-white loss add to perfusion + NWU in CV, AUC 0.714 -> 0.719 (+0.005, P = 0.006).
- J6 (primary, q = 0.11): CTP-baseline water predicts penumbral fate (OR 1.014 per 2%, P = 0.040) but less than NCCT water
  (1.023); adds nothing beyond NCCT water (P = 0.73); NCCT beats CTP-baseline water in CV (+0.006, P = 0.016). Agreement:
  voxel r = 0.57, patient median r = 0.79, bias -0.9% (limits -7.2 to 5.3). J6b: CTP water-laden share -> mRS OR 1.41 per
  10% (P = 0.034), NCCT 1.53 (P = 0.058); LOPO C gains n.s.
- Nulls: J2 grey-white loss (P = 0.49), J3 sub-visual water (P = 0.85; within 0-4% OR 1.065, P = 0.003, secondary),
  J4 deep vs cortical GM (P = 0.27), J7 heterogeneity (P = 0.076; gradient P = 0.03 secondary), J8 leukoaraiosis (P = 0.17;
  water OR 1.02-1.04 in every tertile).

## Addendum K (2026-12-04, written before running): robustness of the J1 swelling result (opposite to the stated prior)
Kernel K (CPU, 4 chunks, private; J pipeline without CTP) adds per penumbral voxel: CSF effacement in 10, 15 and 20 mm windows;
sulcal-only effacement (15 mm window, CSF voxels within 10 mm of the brain surface, i.e. ventricles excluded); per patient:
midline symmetry = Dice(brain, mirrored brain) and global CSF asymmetry = ipsilateral minus mirror CSF fraction of brain outside
the hypoperfusion dilated by 10 mm (atrophy asymmetry). Analysis (same model as J1: PERF splines + NWU per 2%, clustered):
- K1 swelling without hypodensity: J1 OR restricted to voxels with NWU < 2% (the definition used in the CT literature).
- K2 rCBV: OR in voxels with rCBV >= 1 vs < 1 and the interaction (vasodilation hypothesis).
- K3 sulcal-only effacement in cortical voxels (depth < 10 mm).
- K4 window size 10 and 20 mm.
- K5 exclude patients with midline symmetry Dice < 0.90.
- K6 adjust for global CSF asymmetry (patient level).
J1 is called robust if the OR stays > 1 with P < 0.05 in K3-K6; K1/K2 are interpretive (where, if anywhere, swelling is
protective). All reported whatever they show; no FDR (sensitivity analyses of one result).
- K fix (after the 2-patient smoke test, before the full run): global CSF asymmetry was exactly 0 because the mask covered both
  hemispheres; it is now restricted to ipsilateral voxels (and their mirror). Midline symmetry Dice in the smoke test: 0.94-0.95.

### Addendum K results (2026-12-04; file results/paper2_expansion_K_swelling.csv; Kaggle kernels isles24-ksw-*)
- Replication: J1 OR 1.196 per +10 points (P = 1.2e-5).
- K1 swelling without hypodensity: NWU < 2% OR 1.13 (P = 0.019); NWU < 0% 1.13 (P = 0.022).
- K2 rCBV: OR 1.18 (rCBV >= 1) and 1.21 (rCBV < 1); interaction P = 0.37. Classic reversible profile (NWU < 2% and
  rCBV >= 1): OR 1.16 (P = 0.017). No subgroup in which swelling was protective.
- K3 sulcal-only effacement in cortical voxels: OR 1.14 (0.98-1.33), P = 0.10 (all-CSF in the same voxels 1.11, P = 0.13).
- K4 windows: 10 mm OR 1.20 (P = 5e-8); 20 mm 1.21 (P = 0.0001).
- K5 excluding 9 patients with midline symmetry Dice < 0.90: OR 1.22 (P = 9e-6).
- K6 adjusted for atrophy asymmetry: OR 1.20 (P = 4e-6); asymmetry itself null.
Pre-specified robustness rule (OR > 1, P < 0.05 in K3-K6): met in K4, K5, K6, NOT met in K3 (same direction, P = 0.10).
J1 is therefore reported as robust to window size, midline fit and atrophy asymmetry, but not confirmed in the cortical,
sulcal-only subset.

## Addendum L (2026-12-04, written before running): CSF-threshold robustness of the J1 swelling result
Reason: the CSF mask behind the swelling score uses one cut-off (median-filtered NCCT < 15 HU) that was never varied; partial
volume on thin cortex could push voxels across it. Kernel L = kernel K unchanged except that it also computes the swelling
score with CSF defined as < 10 HU and < 20 HU. The 15 HU CSF mask still defines brain tissue, core and penumbra, so the voxel
sample is identical and only the swelling score changes. Model as J1/K (PERF splines + NWU per 2%, clustered, <= 5,000 voxels
per patient, same seed).
- L1 (robustness test): swelling, 15 mm window, all CSF, at 10 HU and at 20 HU, all penumbral voxels.
- L2 (secondary): sulcal-only swelling (CSF within 10 mm of the brain surface) in cortical voxels (depth < 10 mm) at 10 and
  20 HU (the K3 setting, which was not significant at 15 HU).
- Also reported: replication at 15 HU; Pearson r of the 10/20 HU scores with the 15 HU score; median brain CSF share per cut-off.
Rule (fixed now): J1 is threshold-robust if OR > 1 with P < 0.05 at both 10 and 20 HU in L1. L2 is descriptive. No FDR
(sensitivity analyses of one result). Reported whatever they show.
- L smoke note (2 patients, before the full run; analysis unchanged): the 15 HU score correlates r = 0.84 with the 10 HU score
  and r = 0.46 with the 20 HU score. At 20 HU the penumbral side shows on average MORE "CSF" than the mirror (mean score -7.8),
  i.e. hypodense ischaemic tissue starts to fall below 20 HU. The 20 HU score is therefore partly a water measure with the
  opposite sign; interpret L1 at 20 HU with this in mind (NWU is in the model).

### Addendum L results (2026-12-04; file results/paper2_expansion_L_csf_threshold.csv; Kaggle kernels isles24-lhu-*)
- Replication at 15 HU: OR 1.196 per +10 points (P = 1.2e-5); median brain CSF share 6.3%.
- L1 CSF < 10 HU (stricter, purer CSF; median share 2.7%): OR 1.35 (1.19-1.53), P < 0.0001.
- L1 CSF < 20 HU (looser; median share 12.5%): OR 1.06 (0.99-1.12), P = 0.095.
- L2 sulcal-only, cortical voxels: 10 HU OR 1.33 (0.99-1.78), P = 0.055; 15 HU 1.14 (P = 0.10); 20 HU 1.05 (P = 0.39).
- The r of the 10/20 HU scores with the 15 HU score came out NaN in the kernel (missing values not dropped before corrcoef);
  smoke values were r = 0.84 and 0.46.
Pre-specified rule (OR > 1, P < 0.05 at both 10 and 20 HU): NOT met. It holds at 10 HU (stronger) but not at 20 HU (same
direction, P = 0.095). The effect weakens monotonically as the CSF cut-off loosens (1.35 -> 1.20 -> 1.06), consistent with the
smoke note that a 20 HU cut-off counts hypodense ischaemic tissue as CSF and dilutes the score; this is an interpretation
recorded after seeing the result, not a rescue of the pre-specified rule.
