"""Builds paper2_figures_notebook.ipynb: plotting only (no analysis). Reads the figure-data package (Kaggle dataset
alisaremi/paper2-tier1-figure-data, or the local paper2_figure_data/ folder). One cell per figure; each cell's code lives in
scripts/paper2_fig_cells/ so it can be edited directly."""
import os
import nbformat as nbf

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELLS = os.path.join(PROJ, "scripts", "paper2_fig_cells")
rd = lambda f: open(os.path.join(CELLS, f)).read()
C = []
md = lambda t: C.append(nbf.v4.new_markdown_cell(t))
code = lambda t: C.append(nbf.v4.new_code_cell(t))

md("""# Paper 2 (Tier 1) figures: plotting only

This notebook **draws** the figures and does no analysis. Every estimate, curve, case and image slice comes from the
figure-data package (`figure_numbers.csv` and the display tables), built by the analysis scripts
(`scripts/93_paper2_figure_data.py`). To change a figure, edit its cell and re-run only that cell; to change a *number*,
re-run the analysis and rebuild the package.

* **Figure 1** · Pathophysiology schematic
* **Figure 2** · Water on admission CT marks the penumbra that dies (cases, within-patient dose-response, outcome, robustness)
* **Figure 3** · Beyond CT perfusion and clock time (cross-validated prediction, per-patient Dice, cross-centre validation, water vs time)
* **Figure 4** · Reperfusion context: eTICI 2c vs 3 in tissue and in the HeadSOAR trial
* **Supplementary Figure S1** · Context: signal across the penumbra, collaterals, perfusion severity

Data: ISLES'24 derivatives (CC BY-NC-SA 4.0) and HeadSOAR (CC0). Example patients are illustrative.""")
code(rd("00_setup.py"))
for title, f in [("Figure 1 · Pathophysiology schematic", "01_schematic.py"),
                 ("Figure 2 · Water marks the penumbra that dies", "02_water_marks_dying_penumbra.py"),
                 ("Figure 3 · Beyond CT perfusion and clock time", "03_beyond_ctp_and_clock.py"),
                 ("Figure 4 · Reperfusion context", "04_reperfusion_context.py"),
                 ("Supplementary Figure S1 · Context", "S1_context.py")]:
    md(f"## {title}"); code(rd(f))
code("print(sorted(os.listdir(OUT)))")
nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}
p = os.path.join(PROJ, "paper2_figures_notebook.ipynb"); nbf.write(nb, p); print("written", p, len(C), "cells")
