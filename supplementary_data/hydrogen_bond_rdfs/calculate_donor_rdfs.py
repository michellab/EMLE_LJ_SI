"""Calculate donor H(ML)-O(MM) RDFs from PDB and DCD files."""

import argparse
import csv
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from MDAnalysis.lib.formats.libdcd import DCDFile


SOLUTES = (
    "water",
    "methanol",
    "aceticacid",
    "aniline",
    "benzamide",
    "o-cresol",
    "m-hydroxybenzaldehyde",
    "1-propanethiol",
)
BIN_EDGES = np.linspace(1.0, 5.0, 41)  # angstroms
BIN_CENTERS = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2
SHELL_VOLUMES = (4 * np.pi / 3) * np.diff(BIN_EDGES**3)


def donor_rdf(topology, trajectory):
    """Average the donor RDF after discarding the first 10% of frames."""
    system = mda.Universe(str(topology), to_guess=())
    donors = system.select_atoms(
        "resindex 0 and element H and bonded (resindex 0 and element N O S)"
    ).indices
    water_oxygens = system.select_atoms("not resindex 0 and element O").indices
    if not donors.size or not water_oxygens.size:
        raise ValueError(f"Missing donor hydrogens or solvent oxygens in {topology}")

    with DCDFile(str(trajectory)) as dcd:
        n_frames = len(dcd)
        if not n_frames or dcd.header["natoms"] != len(system.atoms):
            raise ValueError(f"Empty trajectory or atom count mismatch for {trajectory}")

        first_frame = n_frames // 10
        dcd.seek(first_frame)
        rdf_sum = np.zeros_like(BIN_CENTERS)
        for index in range(first_frame, n_frames):
            frame = dcd.read()
            box = frame.unitcell[[0, 2, 5]]
            angles = frame.unitcell[[1, 3, 4]]
            orthogonal = np.allclose(angles, 0) or np.allclose(angles, 90)
            if np.any(box <= 0) or not orthogonal:
                raise ValueError(f"Expected an orthorhombic box in {trajectory}, frame {index}")

            donor_positions = frame.xyz[donors].astype(float)
            displacements = donor_positions[:, None] - frame.xyz[water_oxygens]
            displacements -= box * np.rint(displacements / box)
            counts, _ = np.histogram(np.linalg.norm(displacements, axis=-1), bins=BIN_EDGES)

            # Normalize each frame by its instantaneous water oxygen density.
            oxygen_density = len(water_oxygens) / np.prod(box)
            expected_counts = len(donors) * oxygen_density * SHELL_VOLUMES
            rdf_sum += counts / expected_counts

    sampled_frames = n_frames - first_frame
    return rdf_sum / sampled_frames, sampled_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xdm_dir", type=Path, help="trajs_WAT directory with the original simulations")
    parser.add_argument("exp_dir", type=Path, help="Replicate directory with direct EMLE/XDM-EXP simulations")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("data") / "donor_rdfs.csv")
    args = parser.parse_args()

    rows = []
    for name in SOLUTES:
        solute = "acetic acid" if name == "aceticacid" else name
        exp_run = args.exp_dir / name / "ml_mm_elec" / "OUTPUT_0"
        inputs = (
            ("EMLE/XDM", args.xdm_dir / f"{name}.pdb", args.xdm_dir / f"{name}_traj_0.dcd"),
            ("EMLE/XDM-EXP", exp_run / "tmp_fes_ml_openmm/topology.pdb", exp_run / "trajectory_0.dcd"),
        )
        for model, topology, trajectory in inputs:
            rdf, frames = donor_rdf(topology, trajectory)
            rows.extend((solute, model, frames, radius, value) for radius, value in zip(BIN_CENTERS, rdf))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("solute", "model", "frames", "r_A", "g"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
