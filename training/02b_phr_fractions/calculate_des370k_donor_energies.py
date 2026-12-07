"""Generate the DES370K donor energies used to choose the redistribution fractions."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from emle.models import EMLE


ANGSTROM_TO_BOHR = 1.8897261
HARTREE_TO_KCAL_MOL = 627.5095
KCAL_TO_KJ = 4.184
BATCH_SIZE = 128


def select_donors(data, sulfur=False):
    """Select one assignment per geometry, with the ML solute as donor and TIP3P water as acceptor."""
    solute_elements = data["atomic_numbers"]
    solvent_elements = data["atomic_numbers_mm"]
    water = (
        (np.sum(solvent_elements == 1, axis=1) == 2)
        & (np.sum(solvent_elements == 8, axis=1) == 1)
        & (np.count_nonzero(solvent_elements, axis=1) == 3)
    )
    donor_elements = (16,) if sulfur else (7, 8)
    acceptor_elements = (7, 8, 16) if sulfur else (7, 8)
    bond_cutoff = 1.60 if sulfur else 1.25
    contact_cutoff = 2.90 if sulfur else 2.60
    candidates = np.flatnonzero(water & np.isin(solute_elements, donor_elements).any(axis=1))

    records, donor_masks, heavy_partners = [], [], []
    for row in candidates:
        z = solute_elements[row]
        z_mm = solvent_elements[row]
        xyz = data["xyz_qm"][row]
        xyz_mm = data["xyz_mm"][row]

        heavy_atom_distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=-1)
        heavy_atom_distances[:, z <= 1] = np.inf
        partner = heavy_atom_distances.argmin(axis=1)
        donor = (z == 1) & (heavy_atom_distances.min(axis=1) < bond_cutoff)
        donor &= np.isin(z[partner], donor_elements)
        if not donor.any():
            continue

        pair_distances = np.linalg.norm(xyz[:, None] - xyz_mm[None, :], axis=-1)
        donor_distance = pair_distances[donor][:, z_mm == 8].min()
        reverse_distance = pair_distances[np.isin(z, acceptor_elements)][:, z_mm == 1].min()
        if not (donor_distance < contact_cutoff and donor_distance < reverse_distance - 0.20):
            continue

        if sulfur:
            group = "S-H"
        elif np.count_nonzero(z) == 3:
            group = "water"
        elif np.all(z[partner[donor]] == 7):
            group = "N-H"
        else:
            # The archived O-H scan includes solutes with both O-H and N-H donors.
            group = "O-H"
        records.append((row, group, donor_distance, reverse_distance))
        donor_masks.append(donor)
        heavy_partners.append(partner)

    geometry = pd.DataFrame(records, columns=["des_filtered_row", "donor", "donor_H_O_A", "reverse_H_X_A"])
    return geometry, np.array(donor_masks), np.array(heavy_partners)


def interaction_energies(model, data, rows, donor_mask, partner):
    """Return EMLE electrostatics and the LJ energies at F=0 and F=1 in kcal/mol."""
    z = data["atomic_numbers"][rows]
    z_mm = data["atomic_numbers_mm"][rows]
    xyz = data["xyz_qm"][rows]
    xyz_mm = data["xyz_mm"][rows]
    solute_atoms = z > 0
    water_atoms = z_mm > 0
    elements = torch.as_tensor(z, dtype=torch.long)
    positions = torch.as_tensor(xyz, dtype=torch.float64)
    water_charges = torch.as_tensor(data["charges_mm"][rows], dtype=torch.float64)
    # Keep zero-charge padding away from the solute during EMLE evaluation.
    water_positions = torch.as_tensor(np.where(water_atoms[..., None], xyz_mm, 1e3), dtype=torch.float64)

    with torch.no_grad():
        static, induction, *_ = model(elements, water_charges, positions, water_positions, qm_charge=0)
        electrostatics = (static + induction).numpy() * HARTREE_TO_KCAL_MOL
        base = model._emle_base
        _, _, _, thole, moments, _, sigma_scale = base(
            elements, positions, torch.zeros(len(rows), dtype=torch.float64), calc_A_thole=True, calc_c6=True
        )
        alpha = torch.nan_to_num(base.get_isotropic_polarizabilities_thole(thole)).numpy()

    # Solute LJ sizes stay fixed while the square-root coefficient is redistributed.
    r_min = 2 * 2.54 * alpha ** (1 / 7) * sigma_scale.numpy()
    r_min = np.where(solute_atoms, r_min, 1.0)
    sqrt_c6 = np.sqrt(np.clip(0.5 * alpha * moments.numpy(), 0, None))
    sqrt_c6 = np.where(solute_atoms, sqrt_c6, 0.0)
    redistributed = np.where(donor_mask, 0.0, sqrt_c6)
    frame, hydrogen = np.nonzero(donor_mask)
    np.add.at(redistributed, (frame, partner[frame, hydrogen]), sqrt_c6[frame, hydrogen])

    sigma = r_min / (2 ** (1 / 6) * ANGSTROM_TO_BOHR)
    sigma_mm = data["sigma_mm"][rows] / ANGSTROM_TO_BOHR
    epsilon_mm = data["epsilon_mm"][rows] / KCAL_TO_KJ
    pair_sigma = 0.5 * (sigma[:, :, None] + sigma_mm[:, None, :])
    pair_distances = np.linalg.norm(xyz[:, :, None] - xyz_mm[:, None, :], axis=-1)
    pair_distances[~(solute_atoms[:, :, None] & water_atoms[:, None, :])] = np.inf
    sigma_over_r_to_6 = (pair_sigma / pair_distances) ** 6

    # With Lorentz-Berthelot mixing, each pair energy is linear in solute sqrt(C6).
    pair_weights = 4 * np.sqrt(epsilon_mm[:, None, :]) * (sigma_over_r_to_6**2 - sigma_over_r_to_6)
    weights = pair_weights.sum(axis=2) * np.sqrt(HARTREE_TO_KCAL_MOL / (2 * r_min**6))
    lj_full_transfer = (weights * redistributed).sum(axis=1)
    lj_original = (weights * sqrt_c6).sum(axis=1)
    return np.column_stack((electrostatics, lj_full_transfer, lj_original))


def main():
    here = Path(__file__).resolve().parent
    training = here.parents[1] / "training"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=training / "01_fit_rvdw_params/des_filtered.h5")
    parser.add_argument(
        "--model",
        type=Path,
        default=training / "02_fit_xdm_moments_reference/ligand_patched_static_only_xdm.mat",
    )
    parser.add_argument("--output", type=Path, default=here / "data/des370k_water_donor_energies.csv")
    args = parser.parse_args()

    keys = (
        "atomic_numbers", "atomic_numbers_mm", "xyz_qm", "xyz_mm", "charges_mm",
        "sigma_mm", "epsilon_mm", "cc_ccsd_t_all",
    )
    with h5py.File(args.dataset, "r") as handle:
        data = {key: handle[key][:] for key in keys}
    model = EMLE(
        model=str(args.model),
        method="electrostatic",
        alpha_mode="reference",
        dtype=torch.float64,
        device=torch.device("cpu"),
    )

    tables = []
    energy_columns = ["emle_electrostatics_kcal_mol", "lj_f0_kcal_mol", "lj_f1_kcal_mol"]
    for sulfur in (False, True):
        geometry, donor, partner = select_donors(data, sulfur)
        rows = geometry["des_filtered_row"].to_numpy()
        geometry["ccsdt_finite_basis_kcal_mol"] = data["cc_ccsd_t_all"][rows] / KCAL_TO_KJ
        energies = np.empty((len(rows), len(energy_columns)))
        for start in range(0, len(rows), BATCH_SIZE):
            batch = slice(start, start + BATCH_SIZE)
            energies[batch] = interaction_energies(model, data, rows[batch], donor[batch], partner[batch])
        geometry[energy_columns] = energies
        tables.append(geometry)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
