# Free energy benchmark figures

`SAMPL5_results.ipynb` reads `final_paper_LJ.xlsx` and the two files in `../../datasets/SAMPL5/`, and writes `logP_signed_errors_SAMPL5.pdf`. The model standard errors are the propagated solvation free energy standard errors multiplied by 1/(RT ln 10). The experimental LogD uncertainties are already in log units. `sampl5_uncertainty_values.csv` contains the point estimates and the unrounded uncertainties of the SAMPL5 table in the Supporting Information.

`plot_fe_scatters.ipynb` writes `overall_benchmark.pdf` and `logP_benchmark.pdf`. It combines the two experimental phase uncertainties of 0.20 kcal/mol in quadrature, which gives a log P uncertainty of 0.207. The model bars use the Student-t confidence interval convention.

The bootstrap confidence intervals printed in these figures are not seeded, so a new run can change them in the second decimal place.
