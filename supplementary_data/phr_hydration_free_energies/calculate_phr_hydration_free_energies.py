"""Calculate the EMLE/XDM-PHR hydration free energies of phr_hydration_free_energies.csv.

For each solute, the MM -> ML/MM free energy in water is estimated with MBAR from the six
ML/MM windows of a single replicate, after dropping the first 100 of the 1100 samples per
window. It is combined with the mean MM hydration and MM -> ML vacuum legs of the three
replicates in final_paper_LJ.xlsx (TRAIN-DS-MM-VACUUM-WAT), as for the other models.
No end-point (PME -> lambda = 0) correction is applied.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pymbar import MBAR

KT = 0.0019872043 * 298.15  # kcal/mol
DISCARD = 100
N_WINDOWS = 6


def ml_mm_correction(run):
    """MBAR free energy (kcal/mol) from the first to the last ML/MM window."""
    energies = []
    for i in range(N_WINDOWS):
        u_kn = np.load(run / f"OUTPUT_{i}" / f"ml_mm_elec_{i}.npy")
        if u_kn.shape != (N_WINDOWS, 1100):
            raise ValueError(f"Incomplete window {i} in {run}: {u_kn.shape}")
        energies.append(u_kn[:, DISCARD:])
    samples = energies[0].shape[1]
    mbar = MBAR(np.concatenate(energies, axis=1), [samples] * N_WINDOWS, solver_protocol="robust")
    return mbar.compute_free_energy_differences()["Delta_f"][N_WINDOWS - 1, 0] * KT, samples


def main():
    here = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Directory with <solute>/ml_mm_elec for the PHR runs in water")
    parser.add_argument("--workbook", type=Path, default=here / "../../figures/free_energy/final_paper_LJ.xlsx")
    parser.add_argument("--output", type=Path, default=here / "phr_hydration_free_energies.csv")
    args = parser.parse_args()

    legs = pd.read_excel(args.workbook, sheet_name="TRAIN-DS-MM-VACUUM-WAT", header=1, index_col="Molecule")
    legs = legs[legs.index.notna()]
    rows = []
    for solute in legs.index:
        run = args.runs / solute / "ml_mm_elec"
        if not run.is_dir():
            raise FileNotFoundError(run)
        correction, samples = ml_mm_correction(run)
        mm = legs.loc[solute, [f"MM-Rep{i}" for i in (1, 2, 3)]].mean()
        vacuum = legs.loc[solute, [f"Vacuum-Rep{i}" for i in (1, 2, 3)]].mean()
        rows.append((solute, f"{mm + correction - vacuum:.9f}", samples))
    pd.DataFrame(rows, columns=["solute", "redistributed", "retained_samples_per_window"]).to_csv(
        args.output, index=False
    )


if __name__ == "__main__":
    main()
