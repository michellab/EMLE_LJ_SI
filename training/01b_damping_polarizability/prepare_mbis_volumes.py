"""Export MBIS volumes and matching XDM moments from the archived PyXDM results."""
import argparse
import csv
from pathlib import Path

import h5py

# postg neutral free-atom polarizabilities, converted from Å³ to bohr³.
FREE_ALPHA = {1: ("H", 0.6668), 6: ("C", 1.7600), 7: ("N", 1.1000),
              8: ("O", 0.8020), 16: ("S", 2.9000)}
ANGSTROM_PER_BOHR = 0.52917720859


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("monomer_archive", type=Path)
    parser.add_argument("free_atom_archive", type=Path)
    args = parser.parse_args()

    data = Path(__file__).resolve().parent / "data"
    with (data / "free_atoms.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["atomic_number", "element", "alpha_bohr3", "volume_bohr3"])
        for z, (symbol, alpha) in FREE_ALPHA.items():
            path = args.free_atom_archive / symbol / "pyxdm_mbis_volume.h5"
            with h5py.File(path) as atom:
                if list(atom["molecule/atomic_numbers"][:]) != [z]:
                    raise ValueError(f"Unexpected atomic number in {path}")
                volume = atom["results/mbis/radial_moments/<r^3>"][0]
            writer.writerow([z, symbol, alpha / ANGSTROM_PER_BOHR**3, volume])

    with (data / "mbis_monomers.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["smiles", "atom_index", "atomic_number", "m1_sq", "m2_sq", "m3_sq", "volume_bohr3"])
        for path in sorted(args.monomer_archive.glob("*/orca.molden.input.h5")):
            with h5py.File(path) as monomer:
                numbers = monomer["molecule/atomic_numbers"][:]
                if not all(z in FREE_ALPHA for z in numbers):
                    continue
                xdm = monomer["mbis/xdm/mbis/xdm_results"]
                moments = [xdm[f"<M{order}^2>"][:] for order in (1, 2, 3)]
                volume = monomer["mbis/horton/radial_moments"][:, 3]
                for i, values in enumerate(zip(numbers, *moments, volume, strict=True)):
                    writer.writerow([path.parent.name, i, *values])


if __name__ == "__main__":
    main()
