"""Raw isotropic molecular C6 coefficients of water, methanol and benzene (SI Table S5).

All values use B3LYP/cc-pVTZ wavefunctions at the same geometry:

- postg: conventional XDM, Hirshfeld moments and Hirshfeld volume-scaled polarizabilities.
- MBIS volume-scaled: MBIS moments and free-atom polarizabilities scaled by MBIS volumes.
- EMLE screened: MBIS moments and EMLE screened (Thole) polarizabilities.
"""
import csv
from pathlib import Path

import h5py
import numpy as np
import torch
from emle.models import EMLE

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "emle_models/ligand_patched_static_only.mat"
ANGSTROM_PER_BOHR = 0.52917720859

# Dipole oscillator strength distribution reference values (a.u.), as cited in SI Table S5.
MOLECULES = {"water": 45.4, "methanol": 222.0, "benzene": 1765.0}

# postg free-atom polarizabilities (param.f90, frepol), in angstrom^3.
FREE_ALPHA = {"H": 0.6668, "C": 1.7600, "O": 0.8020}


def molecular_c6(alpha, moments):
    """Sum of the XDM pair coefficients over all atoms of two identical monomers."""
    products = np.outer(alpha, moments)
    return np.sum(products * products.T / (products + products.T))


def postg_c6(path, n_atoms):
    """Molecular C6 from the postg pair coefficients (each i != j pair counted twice)."""
    lines = path.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("coefficients and distances")) + 2
    pairs = np.array([float(line.split()[3]) for line in lines[start:start + n_atoms * (n_atoms + 1) // 2]])
    i, j = np.triu_indices(n_atoms)
    return np.sum(pairs * np.where(i == j, 1, 2))


def free_atom_volume(element):
    with h5py.File(HERE / "free-atom-cc-pVTZ" / element / "pyxdm_mbis_volume.h5") as atom:
        return atom["results/mbis/radial_moments/<r^3>"][0]


def main():
    base = EMLE(model=str(MODEL), alpha_mode="reference", dtype=torch.float64,
                device=torch.device("cpu"))._emle_base
    free_volume = {element: free_atom_volume(element) for element in FREE_ALPHA}

    with (HERE / "molecular_c6.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["molecule", "postg_c6_au", "mbis_volume_scaled_c6_au", "emle_screened_c6_au",
                         "reference_c6_au"])
        for molecule, reference in MOLECULES.items():
            run = HERE / "cc-pVTZ" / molecule
            with h5py.File(run / "pyxdm_mbis_volume.h5") as data:
                numbers = data["molecule/atomic_numbers"][:]
                symbols = [symbol.decode() for symbol in data["molecule/atomic_symbols"][:]]
                coordinates = data["molecule/coordinates"][:] * ANGSTROM_PER_BOHR
                moments = data["results/mbis/multipole_moments/<M1^2>"][:]
                volumes = data["results/mbis/radial_moments/<r^3>"][:]

            free_alpha = np.array([FREE_ALPHA[s] for s in symbols]) / ANGSTROM_PER_BOHR**3
            alpha_mbis = free_alpha * volumes / np.array([free_volume[s] for s in symbols])
            with torch.no_grad():
                _, _, _, thole, *_ = base(torch.as_tensor(numbers)[None], torch.as_tensor(coordinates)[None],
                                          torch.zeros(1, dtype=torch.float64))
                alpha_emle = base.get_isotropic_polarizabilities_thole(thole)[0].numpy()

            values = (postg_c6(run / "postg.out", len(numbers)), molecular_c6(alpha_mbis, moments),
                      molecular_c6(alpha_emle, moments))
            writer.writerow([molecule, *(f"{value:.1f}" for value in values), reference])


if __name__ == "__main__":
    main()
