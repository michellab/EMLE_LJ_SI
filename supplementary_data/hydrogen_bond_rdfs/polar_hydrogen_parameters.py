"""Polar-hydrogen LJ parameters of the donor solutes (SI Table S6).

Both checkpoints are evaluated at the same geometry: the first residue (the ML solute) of the
PDB that starts each archived EMLE/XDM aqueous trajectory. Donor hydrogens are H atoms bonded
to N, O or S according to the PDB CONECT records. The LJ parameters follow the EMLE dispersion
module (Dispersion._get_lj_parameters):

    C6_eff = alpha * <M1^2> / 2,   r_min = 2 * 2.54 * alpha^(1/7) * s,
    sigma = r_min / 2^(1/6),       epsilon = C6_eff / (2 r_min^6),

with alpha the screened (Thole) polarizability, <M1^2> the predicted XDM moment and s the
predicted sigma scale (1 for the EMLE/XDM checkpoint, which has no sigma-scale references).
"""

import argparse
import csv
from pathlib import Path

from emle.models import EMLE
import numpy as np
import torch


HERE = Path(__file__).resolve().parent
TRAINING = HERE.parents[1] / "training"
CHECKPOINTS = {
    "EMLE/XDM": TRAINING / "02_fit_xdm_moments_reference/ligand_patched_static_only_xdm.mat",
    "EMLE/XDM-EXP": TRAINING
    / "03_fit_exp_fine_tuning/ligand_patched_species_iter2_c6_updated_sigma_scale.mat",
}
SOLUTES = {
    "water": "water",
    "methanol": "methanol",
    "aceticacid": "acetic acid",
    "aniline": "aniline",
    "benzamide": "benzamide",
    "o-cresol": "o-cresol",
    "m-hydroxybenzaldehyde": "m-hydroxybenzaldehyde",
    "1-propanethiol": "1-propanethiol",
}
ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8, "S": 16}
ANGSTROM_TO_BOHR = 1.8897261258369282
HARTREE_TO_KCAL_MOL = 627.509474


def read_solute(pdb):
    """Atom names, atomic numbers, coordinates and donor (H, heavy atom) pairs of residue 1."""
    lines = pdb.read_text().splitlines()
    atoms = []
    for line in lines:
        if line.startswith("TER"):
            break
        if line.startswith(("ATOM", "HETATM")):
            atoms.append(line)
    serials = {int(line[6:11]): index for index, line in enumerate(atoms)}
    names = [line[12:16].strip() for line in atoms]
    numbers = np.array([ATOMIC_NUMBERS[line[76:78].strip().capitalize()] for line in atoms])
    xyz = np.array([[float(line[i:i + 8]) for i in (30, 38, 46)] for line in atoms])

    bonds = set()
    for line in lines:
        if not line.startswith("CONECT"):
            continue
        fields = [int(line[i:i + 5]) for i in range(6, len(line.rstrip()), 5) if line[i:i + 5].strip()]
        if int(line[6:11]) in serials:
            bonds.update(frozenset((serials[int(line[6:11])], serials[j]))
                         for j in fields[1:] if j in serials)
    donors = sorted((h, x) for h, x in (sorted(bond, key=lambda i: numbers[i]) for bond in bonds)
                    if numbers[h] == 1 and numbers[x] in (7, 8, 16))
    if not donors:
        raise ValueError(f"No donor hydrogens in residue 1 of {pdb}")
    return names, numbers, xyz, donors


@torch.no_grad()
def lj_parameters(model, numbers, xyz):
    """Per-atom sigma (angstrom), epsilon (kcal/mol) and C6_eff (a.u.) as used in the simulations."""
    base = model._emle_base
    z = torch.as_tensor(numbers)[None]
    coordinates = torch.as_tensor(xyz, dtype=torch.float64)[None]
    _, _, _, thole, moments, _, sigma_scale = base(
        z, coordinates, torch.zeros(1, dtype=torch.float64), calc_A_thole=True, calc_c6=True,
    )
    alpha = base.get_isotropic_polarizabilities_thole(thole)
    c6 = 0.5 * moments * alpha
    # EMLE.forward folds polar-H dispersion into the heavy atom when the checkpoint defines it.
    if getattr(model, "_polar_h_fold", None) is not None:
        c6 = model.fold_polar_h_c6(c6, z, coordinates)
    alpha, c6, sigma_scale = (t[0].numpy() for t in (alpha, c6, sigma_scale))
    r_min = 2 * 2.54 * alpha ** (1 / 7) * sigma_scale
    sigma = r_min / (2 ** (1 / 6) * ANGSTROM_TO_BOHR)
    epsilon = c6 / (2 * r_min**6) * HARTREE_TO_KCAL_MOL
    return sigma, epsilon, c6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("xdm_dir", type=Path, help="trajs_WAT directory with the original simulations")
    parser.add_argument("--output", type=Path,
                        default=HERE / "data" / "polar_hydrogen_parameters.csv")
    args = parser.parse_args()

    models = {
        label: EMLE(model=str(path), method="electrostatic", alpha_mode="reference",
                    device=torch.device("cpu"), dtype=torch.float64)
        for label, path in CHECKPOINTS.items()
    }

    rows = []
    for name, solute in SOLUTES.items():
        names, numbers, xyz, donors = read_solute(args.xdm_dir / f"{name}.pdb")
        parameters = {label: lj_parameters(model, numbers, xyz) for label, model in models.items()}
        for h, x in donors:
            values = [parameters[label][k][h] for k in range(3) for label in CHECKPOINTS]
            rows.append((solute, names[h], names[x], *values))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("solute", "h_atom", "bonded_atom",
                         "sigma_A_xdm", "sigma_A_xdm_exp",
                         "epsilon_kcal_mol_xdm", "epsilon_kcal_mol_xdm_exp",
                         "c6_eff_au_xdm", "c6_eff_au_xdm_exp"))
        for row in rows:
            writer.writerow((*row[:3], *(f"{value:.8g}" for value in row[3:])))

    # Table S6 layout: EMLE/XDM -> EMLE/XDM-EXP at the printed precision.
    for solute, h_atom, heavy_atom, s0, s1, e0, e1, c0, c1 in rows:
        print(f"{solute:22s} {h_atom} ({heavy_atom})  {s0:.3f} -> {s1:.3f}  "
              f"{e0:.5f} -> {e1:.5f}  {c0:.3f} -> {c1:.3f}")


if __name__ == "__main__":
    main()
