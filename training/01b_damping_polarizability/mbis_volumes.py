"""MBIS volume-scaled free-atom polarizabilities matched to the DES370K monomers."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MOMENT_COLUMNS = ["m1_sq", "m2_sq", "m3_sq"]


def mbis_volume_polarizabilities(z, moments):
    """
    Polarizabilities alpha_free * V_MBIS / V_free for each atom of each monomer.

    Monomers are matched to data/mbis_monomers.csv by their atomic numbers and XDM moments,
    so the atom order is that of the DES370K arrays.

    Parameters
    ----------
    z : np.ndarray
        Atomic numbers, shape (N, max_atoms), zero-padded.
    moments : np.ndarray
        <M1^2>, <M2^2>, <M3^2>, shape (N, max_atoms, 3).

    Returns
    -------
    np.ndarray
        Polarizabilities in bohr^3, shape (N, max_atoms), zero for padding.
    """
    atoms = pd.read_csv(HERE / "data/mbis_monomers.csv", float_precision="round_trip")
    free = pd.read_csv(HERE / "data/free_atoms.csv").set_index("atomic_number")
    scale = free["alpha_bohr3"] / free["volume_bohr3"]

    def key(numbers, m):
        return numbers.astype(np.int32).tobytes(), m.tobytes()

    refs = {}
    for smiles, molecule in atoms.groupby("smiles"):
        numbers = molecule["atomic_number"].to_numpy()
        m = molecule[MOMENT_COLUMNS].to_numpy()
        alpha = molecule["volume_bohr3"].to_numpy() * scale.loc[numbers].to_numpy()
        signature = key(numbers, m)
        if signature in refs and not np.allclose(alpha, refs[signature], rtol=1e-12):
            raise ValueError(f"Ambiguous MBIS volumes for {smiles}")
        refs[signature] = alpha

    alpha = np.zeros(z.shape)
    for i, (numbers, m) in enumerate(zip(z, moments, strict=True)):
        count = np.count_nonzero(numbers)
        signature = key(numbers[:count], m[:count])
        if signature not in refs:
            raise ValueError(f"Cannot match MBIS volumes for monomer at DES row {i}")
        alpha[i, :count] = refs[signature]
    return alpha
