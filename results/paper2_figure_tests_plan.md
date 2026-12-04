# Figure significance tests: pre-specified before running (2026-12-04)

The user asked for a P value inside a figure only where the panel shows a comparison. Panels that are descriptive
(maps, cases, surfaces, flow, curves shown for reference) get none. Where a registered model already tests the
comparison, its P is reused unchanged. Four comparisons have no registered test yet; they are fixed here and will be
reported whatever they show (output: results/paper2_figure_tests.csv, kernel isles24-fig-stats).

## Reused (already in results files)
- Fig 3d: ordinal ORs and P (already printed in the panel).
- Fig 4c: likelihood-ratio χ² (1 df) P for water and for time (paper2_novelty_F.csv, F4).
- Fig 4d: mutually adjusted OR per SD P (paper2_waterclock_expansion.csv, E3).
- Fig 5c: OR per hour of delay P by water stratum (paper2_expansion_G.csv, G1).
- Fig 6b: OR per +10 swelling points P (paper2_expansion_K_swelling.csv, J1 replication).

## New, pre-specified
T1 (Fig 1d, saved vs infarcted voxel water): per patient, the voxel-weighted median NWU of saved and of infarcted
   penumbra (patients with >= 50 voxels of each fate); two-sided Wilcoxon signed-rank test on the paired medians.
T2 (Fig 2c, within-patient fifths): per patient, % infarcted in the highest minus the lowest NWU fifth (fd3_wp_patient);
   two-sided Wilcoxon signed-rank test against 0.
T3 (Fig 3b, mRS by thirds of the water-laden share, eTICI 2c-3, n = 86): Kruskal-Wallis test of 3-month mRS across the
   three thirds, using the exact counts plotted in the panel.
T4 (Fig 4b, thirds of median penumbral water and thirds of onset-to-CT time, n = 68): Kruskal-Wallis test of % penumbra
   infarcted across thirds, separately for water and for time, using the same thirds as the panel.
