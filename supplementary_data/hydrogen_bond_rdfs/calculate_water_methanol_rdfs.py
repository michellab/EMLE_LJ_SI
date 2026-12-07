"""Calculate the water and methanol RDFs from PDB and DCD files.

The O(solute)-O(water), O(solute)-H(water) and H(solute)-O(water) RDFs replace the
EMLE/XDM, EMLE/XDM-EXP and OpenFF-2.0.0/TIP3P rows of data/water_methanol_rdfs.csv;
the EMLE/XDM-PHR and experimental rows are kept. The EMLE trajectories are the same
as in calculate_donor_rdfs.py. The OpenFF-2.0.0/TIP3P reference uses the fully coupled
window (OUTPUT_0) of the MM leg of the free energy calculations, in which the water
solute is itself TIP3P.
"""

import argparse
from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pandas as pd
from MDAnalysis.lib.formats.libdcd import DCDFile


SOLUTES = ("water", "methanol")
MODELS = ("EMLE/XDM", "EMLE/XDM-EXP", "OpenFF-2.0.0/TIP3P")
SUPERSEDED = ("TIP3P",)  # earlier reference: bulk waters of the PHR trajectories
BIN_EDGES = np.linspace(1.0, 5.0, 41)  # angstroms
BIN_CENTERS = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2
SHELL_VOLUMES = (4 * np.pi / 3) * np.diff(BIN_EDGES**3)
SELECTIONS = {
    "solute_o": "resindex 0 and element O",
    "solute_h": "resindex 0 and element H and bonded (resindex 0 and element N O S)",
    "water_o": "not resindex 0 and element O",
    "water_h": "not resindex 0 and element H",
}
CONTACTS = {
    "O-O": ("solute_o", "water_o"),
    "O-H": ("solute_o", "water_h"),
    "H-O": ("solute_h", "water_o"),
}


def contact_rdfs(topology, trajectory):
    """Average the RDFs after discarding the first 10% of frames."""
    system = mda.Universe(str(topology), to_guess=())
    atoms = {key: system.select_atoms(selection).indices for key, selection in SELECTIONS.items()}
    if not all(indices.size for indices in atoms.values()):
        raise ValueError(f"Missing solute or solvent atoms in {topology}")

    rdf_sum = {contact: np.zeros_like(BIN_CENTERS) for contact in CONTACTS}
    with DCDFile(str(trajectory)) as dcd:
        n_frames = len(dcd)
        if not n_frames or dcd.header["natoms"] != len(system.atoms):
            raise ValueError(f"Empty trajectory or atom count mismatch for {trajectory}")

        first_frame = n_frames // 10
        dcd.seek(first_frame)
        for index in range(first_frame, n_frames):
            frame = dcd.read()
            box = frame.unitcell[[0, 2, 5]]
            angles = frame.unitcell[[1, 3, 4]]
            orthogonal = np.allclose(angles, 0) or np.allclose(angles, 90)
            if np.any(box <= 0) or not orthogonal:
                raise ValueError(f"Expected an orthorhombic box in {trajectory}, frame {index}")

            for contact, (solute, solvent) in CONTACTS.items():
                a, b = atoms[solute], atoms[solvent]
                displacements = frame.xyz[a][:, None].astype(float) - frame.xyz[b]
                displacements -= box * np.rint(displacements / box)
                counts, _ = np.histogram(np.linalg.norm(displacements, axis=-1), bins=BIN_EDGES)

                # Normalize each frame by its instantaneous solvent density.
                expected_counts = len(a) * len(b) / np.prod(box) * SHELL_VOLUMES
                rdf_sum[contact] += counts / expected_counts

    sampled_frames = n_frames - first_frame
    return {contact: values / sampled_frames for contact, values in rdf_sum.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xdm_dir", type=Path, help="trajs_WAT directory with the original simulations")
    parser.add_argument("exp_dir", type=Path, help="Replicate directory with direct EMLE/XDM-EXP simulations")
    parser.add_argument("mm_dir", type=Path, help="Replicate directory with the MM legs in water (<solute>/mm_sol)")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("data") / "water_methanol_rdfs.csv")
    args = parser.parse_args()

    existing = pd.read_csv(args.output, dtype={"r_A": str, "g": str})
    calculated = {}
    for name in SOLUTES:
        exp_run = args.exp_dir / name / "ml_mm_elec" / "OUTPUT_0"
        mm_run = args.mm_dir / name / "mm_sol" / "OUTPUT_0"
        inputs = (
            ("EMLE/XDM", args.xdm_dir / f"{name}.pdb", args.xdm_dir / f"{name}_traj_0.dcd"),
            ("EMLE/XDM-EXP", exp_run / "tmp_fes_ml_openmm/topology.pdb", exp_run / "trajectory_0.dcd"),
            ("OpenFF-2.0.0/TIP3P", mm_run / "tmp_fes_ml_openmm/topology.pdb", mm_run / "trajectory_0.dcd"),
        )
        for model, topology, trajectory in inputs:
            for contact, values in contact_rdfs(topology, trajectory).items():
                calculated[name, contact, model] = pd.DataFrame(
                    {"solute": name, "contact": contact, "model": model, "r_A": BIN_CENTERS, "g": values}
                )

    # Keep the existing row order: simulated curves per solute and contact, then the experiment.
    simulated = existing[existing["model"] != "Experiment"]
    frames = []
    for name in SOLUTES:
        for contact in CONTACTS:
            kept = simulated[(simulated["solute"] == name) & (simulated["contact"] == contact)]
            frames.append(kept[~kept["model"].isin(MODELS + SUPERSEDED)])
            for model in MODELS:
                new = calculated[name, contact, model]
                old = kept[kept["model"] == model]
                # Leave curves that are already up to date byte-for-byte.
                same = len(old) == len(new) and np.allclose(
                    old["g"].astype(float).to_numpy(), new["g"].to_numpy(), rtol=0, atol=1e-9
                )
                frames.append(old if same else new)
    frames.append(existing[existing["model"] == "Experiment"])

    pd.concat(frames, ignore_index=True).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
